"""All tunable knobs in one place (handy for live changes)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Minimal .env loader (avoids an extra dependency). Real env vars win.
_env = ROOT / ".env"
if _env.exists():
    for line in _env.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

DB_PATH = os.getenv("DB_PATH", str(ROOT / "data" / "chinook.sqlite"))

# Safety
ROW_CAP = int(os.getenv("ROW_CAP", "200"))
TIMEOUT_S = float(os.getenv("TIMEOUT_S", "5"))

# Schema retrieval
TOP_K_TABLES = int(os.getenv("TOP_K_TABLES", "4"))
MIN_RELATIVE_SCORE = 0.25  # drop tables scoring below 25% of the best match
MAX_SAMPLE_VALUES = 30       # distinct values shown for small text columns
SAMPLE_VALUE_MAX_DISTINCT = 30  # only columns with <= this many distinct values

# LLM: any OpenAI-compatible endpoint (Groq, OpenAI, Ollama, Gemini's OpenAI endpoint)
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
MAX_RETRIES = 1  # one self-correction retry when SQL fails
