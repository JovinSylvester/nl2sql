"""Safety layer. Everything here is enforced in code, independent of the prompt.

Four layers:
  1. sqlglot parse: exactly one statement, and it must be a read query (no writes anywhere in it).
  2. SQLite opened read-only (mode=ro URI) + PRAGMA query_only.
  3. SQLite authorizer: engine-level allowlist (SELECT / READ / FUNCTION / RECURSIVE only).
  4. Timeout via progress handler, row cap via fetchmany.
"""
import sqlite3
import time

import sqlglot
from sqlglot import exp

from app import config


class UnsafeSQL(Exception):
    """Raised when a query is rejected by the safety layer."""


class QueryTimeout(Exception):
    pass


_WRITE_NODES = (
    exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter,
    exp.Merge, exp.Command, exp.Pragma, exp.Attach, exp.Detach,
)


def validate(sql: str) -> str:
    """Return a cleaned SQL string or raise UnsafeSQL."""
    sql = (sql or "").strip().rstrip(";").strip()
    if not sql:
        raise UnsafeSQL("Empty query")
    try:
        statements = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
    except sqlglot.errors.ParseError as e:
        raise UnsafeSQL(f"Could not parse SQL: {e}") from e

    if len(statements) != 1:
        raise UnsafeSQL("Only a single statement is allowed")
    stmt = statements[0]
    if not isinstance(stmt, exp.Query):
        raise UnsafeSQL(f"Only read queries are allowed (got {type(stmt).__name__.upper()})")
    if any(True for _ in stmt.find_all(*_WRITE_NODES)):
        raise UnsafeSQL("Write operations are not allowed")
    return sql


# Engine-level allowlist. Anything else (INSERT, UPDATE, DELETE, CREATE, PRAGMA, ATTACH...) is denied.
_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    getattr(sqlite3, "SQLITE_RECURSIVE", 33),
}


def _authorizer(action, arg1, arg2, db_name, trigger):
    return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


def connect_readonly(db_path: str = config.DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
    conn.execute("PRAGMA query_only = ON")
    return conn


def run_readonly(sql: str, db_path: str = config.DB_PATH,
                 row_cap: int = config.ROW_CAP, timeout_s: float = config.TIMEOUT_S):
    """Validate and run a query. Returns (columns, rows, truncated)."""
    sql = validate(sql)
    conn = connect_readonly(db_path)
    conn.set_authorizer(_authorizer)
    deadline = time.monotonic() + timeout_s
    # Returning non-zero from the progress handler aborts the running statement.
    conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
    try:
        cur = conn.execute(sql)
        rows = cur.fetchmany(row_cap + 1)
        columns = [d[0] for d in cur.description] if cur.description else []
        return columns, [list(r) for r in rows[:row_cap]], len(rows) > row_cap
    except sqlite3.DatabaseError as e:
        msg = str(e)
        if "interrupted" in msg:
            raise QueryTimeout(f"Query exceeded {timeout_s}s timeout") from e
        if "not authorized" in msg:
            raise UnsafeSQL("Blocked by database authorizer") from e
        raise
    finally:
        conn.close()
