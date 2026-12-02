# Chinook question-to-SQL

FastAPI service that answers plain-English questions about the Chinook SQLite database by writing and running read-only SQL.

## Run it

Three commands start the service:

```bash
pip install -r requirements.txt
copy .env.example .env          # Windows (use cp on Mac/Linux); put your Groq/OpenAI/Gemini key in .env
python -m uvicorn app.main:app --port 8000 # to run the code
uvicorn app.main:app --reload   # UI at http://localhost:8000, API: POST /ask {"question": "..."}
```

Optional checks:

```bash
python -m eval.run_eval --sleep 2   # prints the score (needs the key)
python -m eval.test_safety          # safety tests (no LLM needed)
```

Response: `{"sql", "columns", "rows", "assumption", "refused", "truncated", "tables_used"}`.
`data/chinook.sqlite` is `Chinook_Sqlite.sqlite` from github.com/lerocha/chinook-database. Tunables (row cap, timeout, top-k, model) are in `app/config.py`.

## Design

`question → pick tables → LLM returns {sql, assumption} → check SQL → run read-only → response` (one retry on SQL error).

- **Schema (`app/schema.py`)**, built as if there were 300 tables: a catalog from `sqlite_master` / PRAGMAs (columns, foreign keys, row counts, one-line table descriptions in `data/table_descriptions.yaml`, distinct values of small text columns). Tables are picked by TF-IDF similarity to the question (top 4), then the foreign-key join path between them is added. Only those tables go to the model.
- **Safety (`app/guard.py`)**, all in code: `sqlglot` allows one read statement only; DB opened `mode=ro` + `query_only`; a SQLite authorizer allows only SELECT/READ/FUNCTION; 5 s timeout; 200-row cap with a `truncated` flag.
- **Vague questions:** the model picks one reading and states it in `assumption` (Q10: "best customers = highest total spend").
- **Evaluation (`eval/`):** 18 questions (the 11 given + 7 of mine) with hand-written gold SQL. Results are compared, not SQL text: values normalised, column names/order ignored, order checked only for top-N / "highest first".

## Score

**18/18** with `openai/gpt-oss-120b` on Groq, from one run (full output in `eval/results.json`). LLM output varies between runs, so a rerun may differ. No question failed, but the checks are lenient in places:

- **Q2, Q12:** both have ties (Q2: 5th place; Q12: two playlists named "Music" with 3290 tracks). Any tied answer counts as correct.
- **Q10 (best customers):** no single right answer. It passes if a query runs and an assumption is stated; the rows are not checked.
- **Q11, Q18 (refusals):** in this run the model itself refused. The code-level block is tested separately in `eval/test_safety.py`, not by the eval.
- **"Which X…" questions** expect one row; a ranked list would be marked wrong even though useful.
- **Retrieval** is keyword-based, so a question using words found in no table description could miss a table.

## For a 300-table SQL Server database with millions of rows

- **Retrieval:** embeddings (or BM25 + embeddings) over reviewed table and column descriptions; pick tables, then columns; learn from logged questions.
- **Safety:** read-only login (`db_datareader`) on a replica; lock/query timeouts; `TOP`/`OFFSET FETCH` added in code; reject expensive plans via `SHOWPLAN_XML`.
- **Performance and quality:** views/semantic layer for common metrics, required date filters on big fact tables, answer caching; a larger eval set from real questions run in CI; ask a clarifying question when unsure.

## Tools used

Claude Code (code scaffolding and README) and Groq's `openai/gpt-oss-120b` as the runtime LLM. I reviewed and tested the code myself.
