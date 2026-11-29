"""FastAPI service: POST /ingest, POST /ask, GET /health.

    uvicorn ragkit.server:app --port 8000
Set RAG_DOCS to a folder of .md files to index at startup (default: data/docs).
Set RAG_LLM_MODEL (+ RAG_LLM_BASE_URL, OPENAI_API_KEY) to use a real LLM instead of the
offline extractive answerer.
"""

from __future__ import annotations

import os
from dataclasses import asdict

from fastapi import FastAPI
from pydantic import BaseModel

from .generation import OpenAICompatibleLLM
from .pipeline import RAGPipeline


def build_pipeline() -> RAGPipeline:
    llm = None
    if model := os.getenv("RAG_LLM_MODEL"):
        llm = OpenAICompatibleLLM(model, os.getenv("RAG_LLM_BASE_URL", "https://api.openai.com/v1"))
    pipe = RAGPipeline(llm=llm)
    docs = os.getenv("RAG_DOCS", "data/docs")
    if os.path.isdir(docs):
        pipe.ingest_dir(docs)
    return pipe


app = FastAPI(title="Production RAG Kit", version="0.1.0")
pipeline = build_pipeline()


class IngestRequest(BaseModel):
    source: str
    text: str


class AskRequest(BaseModel):
    question: str
    mode: str | None = None  # bm25 | vector | hybrid


@app.post("/ingest")
def ingest(req: IngestRequest) -> dict:
    chunks = pipeline.ingest_text(req.text, req.source)
    return {"source": req.source, "chunks": len(chunks)}


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    return asdict(pipeline.ask(req.question, req.mode))


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "chunks": len(pipeline.retriever.chunks)}
