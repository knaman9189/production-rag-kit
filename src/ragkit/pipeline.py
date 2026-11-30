"""End-to-end RAG pipeline: ingest -> retrieve -> grounding check -> generate -> validate."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from .chunking import Chunk, chunk_document
from .generation import LLM, REFUSAL, ExtractiveLLM, validate_citations
from .retrieval import Embedder, HybridRetriever, Mode


@dataclass
class Citation:
    n: int
    source: str
    section: str
    chunk_id: str
    snippet: str


@dataclass
class Answer:
    question: str
    text: str
    refused: bool
    citations: list[Citation] = field(default_factory=list)
    retrieved: list[str] = field(default_factory=list)  # chunk ids, in rank order
    latency_ms: float = 0.0
    reason: str = ""


class RAGPipeline:
    def __init__(self, llm: LLM | None = None, embedder: Embedder | None = None,
                 k: int = 4, mode: Mode = "hybrid",
                 min_coverage: float = 0.45, max_chars: int = 700):
        self.retriever = HybridRetriever(embedder)
        self.llm = llm or ExtractiveLLM()
        if isinstance(self.llm, ExtractiveLLM) and self.llm.idf is None:
            self.llm.idf = self.retriever.bm25.idf
        self.k, self.mode = k, mode
        self.min_coverage = min_coverage
        self.max_chars = max_chars

    # ---- ingestion -------------------------------------------------------
    def ingest_text(self, text: str, source: str) -> list[Chunk]:
        """Idempotent: re-ingesting the same document adds no duplicate chunks.
        (Before this, re-running ingestion doubled every chunk and skewed BM25 scores.)"""
        known = {c.id for c in self.retriever.chunks}
        chunks = [c for c in chunk_document(text, source, self.max_chars) if c.id not in known]
        if chunks:
            self.retriever.add(chunks)
        return chunks

    def ingest_dir(self, path: str | Path, pattern: str = "*.md") -> int:
        n = 0
        for f in sorted(Path(path).glob(pattern)):
            n += len(self.ingest_text(f.read_text(encoding="utf-8"), f.name))
        return n

    # ---- query -----------------------------------------------------------
    def grounded(self, question: str, hits: list) -> tuple[bool, str]:
        """Refuse early when no retrieved chunk covers the important words of the question,
        instead of letting the LLM improvise from loosely related text. Cheap, and the
        biggest single hallucination fix in most RAG systems."""
        cov = self.retriever.best_coverage(question, hits)
        if cov < self.min_coverage:
            return False, f"context doesn't cover the question (coverage={cov:.2f})"
        return True, ""

    def ask(self, question: str, mode: Mode | None = None) -> Answer:
        t0 = time.perf_counter()
        hits = self.retriever.search(question, self.k, mode or self.mode)
        retrieved = [h.chunk.id for h in hits]

        ok, reason = self.grounded(question, hits)
        if not ok or not hits:
            return Answer(question, REFUSAL, True, [], retrieved,
                          (time.perf_counter() - t0) * 1000, reason or "no hits")

        raw = self.llm.generate(question, hits)
        text, nums = validate_citations(raw, len(hits))
        if REFUSAL.lower() in text.lower() or not nums:
            return Answer(question, REFUSAL, True, [], retrieved,
                          (time.perf_counter() - t0) * 1000,
                          "model declined" if REFUSAL.lower() in text.lower() else "no valid citations")

        cites = [Citation(n, hits[n - 1].chunk.source, hits[n - 1].chunk.section,
                          hits[n - 1].chunk.id, hits[n - 1].chunk.text[:160]) for n in nums]
        return Answer(question, text, False, cites, retrieved, (time.perf_counter() - t0) * 1000)
