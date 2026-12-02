from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app import pipeline
from app.llm import LLMError


@asynccontextmanager
async def lifespan(_app):
    pipeline.catalog()  # build schema catalog + retrieval index once at startup
    yield


app = FastAPI(title="Chinook question-to-SQL", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/ask")
def ask(req: AskRequest):
    try:
        return pipeline.answer(req.question)
    except LLMError as e:
        raise HTTPException(status_code=502, detail=str(e))
