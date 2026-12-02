"""question -> tables -> LLM -> guard -> execute (with one self-correction retry)."""
import sqlite3

from app import config, llm
from app.guard import QueryTimeout, UnsafeSQL, run_readonly
from app.schema import SchemaCatalog

_catalog = None


def catalog() -> SchemaCatalog:
    global _catalog
    if _catalog is None:
        _catalog = SchemaCatalog()
    return _catalog


def answer(question: str) -> dict:
    tables = catalog().retrieve(question)
    schema_text = catalog().render(tables)
    result = {"question": question, "sql": None, "columns": [], "rows": [], "row_count": 0,
              "truncated": False, "assumption": None, "refused": False, "error": None,
              "tables_used": tables}

    gen = llm.generate_sql(question, schema_text)
    result["assumption"] = gen["assumption"]

    for attempt in range(config.MAX_RETRIES + 1):
        if gen["refused"] or not gen["sql"]:
            result.update(refused=True, assumption=gen["assumption"] or "Request refused: read-only service")
            return result
        result["sql"] = gen["sql"]
        try:
            cols, rows, truncated = run_readonly(gen["sql"])
            result.update(columns=cols, rows=rows, row_count=len(rows), truncated=truncated, error=None)
            return result
        except UnsafeSQL as e:
            # Never retry a write attempt: refuse outright. Nothing was run.
            result.update(sql=None, blocked_sql=gen["sql"], refused=True, error=str(e),
                          assumption="Request refused: this service only runs read queries")
            return result
        except QueryTimeout as e:
            result["error"] = str(e)
            return result
        except sqlite3.Error as e:
            result["error"] = f"SQL error: {e}"
            if attempt < config.MAX_RETRIES:
                gen = llm.generate_sql(question, schema_text, previous_sql=gen["sql"], error=str(e))
                if gen["assumption"]:
                    result["assumption"] = gen["assumption"]
    return result
