"""LLM call. Uses any OpenAI-compatible endpoint (Groq by default)."""
import json
import re

from openai import OpenAI

from app import config

SYSTEM_PROMPT = """You translate questions about a SQLite database into ONE SQLite SELECT query.

Rules:
- Use ONLY the tables and columns in the schema below. Use the join paths shown.
- SQLite syntax: strftime('%Y', col) for years, || for string concat, LIMIT n (no TOP, no YEAR()).
- Never hardcode a year or date the question does not give; compute it (e.g. MAX(InvoiceDate)).
- Give readable output: include name columns, not only ids. Round money and averages to 2 decimals.
- For "top N" / "highest first" questions, ORDER BY accordingly.
- If the question is vague (e.g. "best", "popular"), choose one sensible reading and state it in "assumption".
- If the question asks to modify data (delete, update, insert, drop...), do NOT write SQL:
  return {"sql": null, "refused": true, "assumption": "<why>"}.

Reply with JSON only, no markdown:
{"sql": "<query>", "assumption": "<one line, or null if none>", "refused": false}"""


class LLMError(Exception):
    pass


_client = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        if not config.LLM_API_KEY and "localhost" not in config.LLM_BASE_URL:
            raise LLMError("LLM_API_KEY is not set (see README)")
        _client = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY or "ollama")
    return _client


def _parse_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)  # tolerate code fences
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise LLMError(f"Model did not return JSON: {text[:200]}")
    return json.loads(match.group(0))


def generate_sql(question: str, schema_text: str, previous_sql: str = None, error: str = None) -> dict:
    user = f"Schema:\n{schema_text}\n\nQuestion: {question}"
    if previous_sql:
        user += (f"\n\nYour previous query failed.\nQuery: {previous_sql}\nError: {error}\n"
                 "Return a corrected query in the same JSON format.")
    resp = _get_client().chat.completions.create(
        model=config.LLM_MODEL,
        temperature=0,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": user}],
    )
    out = _parse_json(resp.choices[0].message.content)
    return {"sql": out.get("sql"), "assumption": out.get("assumption"),
            "refused": bool(out.get("refused"))}
