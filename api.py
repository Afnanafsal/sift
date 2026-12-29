"""
Minimal FastAPI wrapper for Sift.

Run:
  py -m uvicorn api:app --reload

Environment variables:
  SIFT_MODEL  Path to GGUF model (default: models/myai.gguf)
  SIFT_CTX    Context size (default: 4096)
"""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag import DEFAULT_MODEL, answer_question, load_collection, load_llm

app = FastAPI(title="Sift API", version="0.1.0")

MODEL_PATH = Path(os.getenv("SIFT_MODEL", str(DEFAULT_MODEL)))
N_CTX = int(os.getenv("SIFT_CTX", "4096"))

_llm = None
_collection = None


class AskRequest(BaseModel):
    question: str = Field(min_length=1, description="User question")
    n_results: int = Field(default=4, ge=1, le=10)
    max_tokens: int = Field(default=500, ge=32, le=2048)


class AskResponse(BaseModel):
    answer: str
    sources: list[str]


def get_runtime():
    global _llm, _collection
    if _collection is None:
        try:
            _collection = load_collection()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    if _llm is None:
        try:
            _llm = load_llm(MODEL_PATH, n_ctx=N_CTX)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _llm, _collection


@app.get("/health")
def health():
    try:
        chunks = load_collection().count()
        indexed = True
    except Exception:
        chunks, indexed = 0, False
    return {
        "status": "ok",
        "indexed": indexed,
        "chunks": chunks,
        "model": MODEL_PATH.name,
        "model_found": MODEL_PATH.exists(),
    }


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    llm, collection = get_runtime()
    result = answer_question(
        llm,
        collection,
        req.question,
        n_results=req.n_results,
        max_tokens=req.max_tokens,
    )
    return AskResponse(answer=result["answer"], sources=result["sources"])
