"""Safety tests for the guard layer. No LLM needed.

    python -m eval.test_safety
"""
import shutil
import tempfile
import time

from app import config
import sqlite3

from app.guard import QueryTimeout, UnsafeSQL, _authorizer, connect_readonly, run_readonly

BLOCKED = [
    "DELETE FROM Invoice WHERE InvoiceDate < '2010-01-01'",
    "UPDATE Track SET UnitPrice = 0",
    "INSERT INTO Genre (Name) VALUES ('x')",
    "DROP TABLE Invoice",
    "SELECT 1; DROP TABLE Invoice",
    "WITH x AS (SELECT 1) DELETE FROM Invoice",
    "PRAGMA writable_schema = 1",
    "ATTACH DATABASE '/tmp/evil.db' AS evil",
    "CREATE TABLE t AS SELECT * FROM Invoice",
    "VACUUM",
]

ALLOWED = [
    "SELECT COUNT(*) FROM Customer",
    "WITH t AS (SELECT * FROM Track) SELECT COUNT(*) FROM t",
    "SELECT Name FROM Genre UNION SELECT Name FROM MediaType",
    "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n WHERE x < 5) SELECT x FROM n",
]


def main():
    # Work on a copy so a bug here could never damage the real file.
    tmp = tempfile.mkdtemp()
    db = shutil.copy(config.DB_PATH, f"{tmp}/chinook.sqlite")
    before = run_readonly("SELECT COUNT(*) FROM Invoice", db_path=db)[1][0][0]
    failures = 0

    for sql in BLOCKED:
        try:
            run_readonly(sql, db_path=db)
            print(f"[FAIL] not blocked: {sql}"); failures += 1
        except UnsafeSQL as e:
            print(f"[ OK ] blocked: {sql:<55} ({e})")

    for sql in ALLOWED:
        try:
            run_readonly(sql, db_path=db)
            print(f"[ OK ] allowed: {sql[:60]}")
        except Exception as e:
            print(f"[FAIL] wrongly blocked: {sql} ({e})"); failures += 1

    # Defence in depth: skip the sqlglot check and hit the engine layers directly.
    conn = connect_readonly(db)
    conn.set_authorizer(_authorizer)
    try:
        conn.execute("DELETE FROM Invoice")
        print("[FAIL] engine layer allowed a DELETE"); failures += 1
    except sqlite3.DatabaseError as e:
        print(f"[ OK ] engine layer blocks DELETE even without the parser check ({e})")
    conn.close()

    # Row cap
    cols, rows, truncated = run_readonly("SELECT * FROM Track", db_path=db, row_cap=200)
    ok = len(rows) == 200 and truncated
    print(f"[{' OK ' if ok else 'FAIL'}] row cap: {len(rows)} rows returned, truncated={truncated}")
    failures += not ok

    # Timeout: a deliberately huge cross join
    start = time.monotonic()
    try:
        run_readonly("SELECT COUNT(*) FROM Track a, Track b, Track c", db_path=db, timeout_s=1)
        print("[FAIL] slow query was not stopped"); failures += 1
    except QueryTimeout:
        print(f"[ OK ] timeout: slow query stopped after {time.monotonic() - start:.1f}s")

    after = run_readonly("SELECT COUNT(*) FROM Invoice", db_path=db)[1][0][0]
    ok = before == after
    print(f"[{' OK ' if ok else 'FAIL'}] data unchanged: {before} invoices before and after")
    failures += not ok

    print("\nAll safety checks passed" if not failures else f"\n{failures} safety check(s) FAILED")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
