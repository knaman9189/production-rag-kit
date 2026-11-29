"""Hybrid retrieval: BM25 (keywords, IDs, exact terms) + dense vectors (meaning),
fused with Reciprocal Rank Fusion. Each retriever covers the other's blind spots:
vectors miss exact product codes and error IDs; BM25 misses paraphrases."""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

import httpx
import numpy as np

from .chunking import Chunk

TOKEN = re.compile(r"[a-z0-9][a-z0-9_\-]*")
STOP = set("a an the and or of to in on for is are was were be by with as at it this that from "
           "how what when where which who do does did can i my we our you your".split())


def _stem(t: str) -> str:
    """Tiny suffix stripper: enough to match refund/refunds, delete/deleted, sign/signed."""
    for suf in ("ing", "ed"):
        if t.endswith(suf) and len(t) > len(suf) + 3:
            return t[: -len(suf)].rstrip("e") if suf == "ed" else t[: -len(suf)]
    if t.endswith("es") and len(t) > 4 and t[-3] in "sxz":
        return t[:-2]
    if t.endswith("s") and not t.endswith("ss") and len(t) > 3:
        t = t[:-1]
    return t.rstrip("e") if len(t) > 4 else t


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in TOKEN.findall(text.lower()) if t not in STOP]


@dataclass
class Hit:
    chunk: Chunk
    score: float
    ranks: dict[str, int]


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75, oov_weight: float = 0.5):
        self.k1, self.b = k1, b
        self.oov_weight = oov_weight
        self.docs: list[Counter] = []
        self.lens: list[int] = []
        self.df: Counter = Counter()

    def add(self, texts: Sequence[str]) -> None:
        for t in texts:
            toks = tokenize(t)
            tf = Counter(toks)
            self.docs.append(tf)
            self.lens.append(len(toks))
            self.df.update(tf.keys())

    def idf(self, term: str) -> float:
        n = len(self.docs)
        return math.log(1 + (n - self.df[term] + 0.5) / (self.df[term] + 0.5))

    def coverage(self, query: str, doc_index: int) -> float:
        """IDF-weighted share of the query's terms that appear in one document.
        Terms that are everywhere (e.g. the product name) count for little; terms that
        appear nowhere (e.g. 'iphone' in a corpus that never mentions it) count most."""
        q = set(tokenize(query))
        if not q:
            return 0.0

        def w(t: str) -> float:  # out-of-vocabulary words count, but less than known rare terms
            return self.idf(t) if self.df[t] else self.oov_weight * self.idf(t)

        total = sum(w(t) for t in q)
        found = sum(w(t) for t in q if t in self.docs[doc_index])
        return found / total if total else 0.0

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        n = len(self.docs)
        if not n:
            return []
        avg = sum(self.lens) / n
        q = tokenize(query)
        scores = []
        for i, tf in enumerate(self.docs):
            s = 0.0
            for term in q:
                if term not in tf:
                    continue
                idf = self.idf(term)
                f = tf[term]
                s += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.lens[i] / avg))
            if s > 0:
                scores.append((i, s))
        return sorted(scores, key=lambda x: -x[1])[:k]


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Offline, dependency-free embedder (hashed unigrams + bigrams + char trigrams).
    Lets the whole kit run with no API key. Swap for a real model in production."""

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        toks = tokenize(text)
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        for t in toks:
            padded = f"#{t}#"
            feats += [padded[i:i + 3] for i in range(len(padded) - 2)]
        return feats

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for f in self._features(text):
                h = int(hashlib.md5(f.encode()).hexdigest(), 16)
                out[row, h % self.dim] += 1.0 if (h >> 1) & 1 else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


class OpenAIEmbedder:
    """Any OpenAI-compatible embeddings endpoint (OpenAI, Gemini, Ollama, vLLM, ...)."""

    def __init__(self, model: str, base_url: str = "https://api.openai.com/v1",
                 api_key_env: str = "OPENAI_API_KEY", batch: int = 64):
        self.model, self.base_url, self.batch = model, base_url.rstrip("/"), batch
        self.key = os.getenv(api_key_env, "")

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vecs: list[list[float]] = []
        with httpx.Client(timeout=60) as c:
            for i in range(0, len(texts), self.batch):
                r = c.post(f"{self.base_url}/embeddings",
                           headers={"Authorization": f"Bearer {self.key}"},
                           json={"model": self.model, "input": list(texts[i:i + self.batch])})
                r.raise_for_status()
                vecs += [d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"])]
        arr = np.array(vecs, dtype=np.float32)
        return arr / np.linalg.norm(arr, axis=1, keepdims=True)


class VectorIndex:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.matrix: np.ndarray | None = None

    def add(self, texts: Sequence[str]) -> None:
        new = self.embedder.embed(texts)
        self.matrix = new if self.matrix is None else np.vstack([self.matrix, new])

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        if self.matrix is None:
            return []
        sims = self.matrix @ self.embedder.embed([query])[0]
        top = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in top]


Mode = str  # "bm25" | "vector" | "hybrid"


class HybridRetriever:
    def __init__(self, embedder: Embedder | None = None, rrf_k: int = 60):
        self.chunks: list[Chunk] = []
        self.bm25 = BM25()
        self.vectors = VectorIndex(embedder or HashingEmbedder())
        self.rrf_k = rrf_k

    def add(self, chunks: Sequence[Chunk]) -> None:
        texts = [f"{c.section}\n{c.text}" for c in chunks]
        self.chunks.extend(chunks)
        self.bm25.add(texts)
        self.vectors.add(texts)

    def search(self, query: str, k: int = 5, mode: Mode = "hybrid", pool: int = 20) -> list[Hit]:
        lists: dict[str, list[tuple[int, float]]] = {}
        if mode in ("bm25", "hybrid"):
            lists["bm25"] = self.bm25.search(query, pool)
        if mode in ("vector", "hybrid"):
            lists["vector"] = self.vectors.search(query, pool)
        fused: dict[int, float] = {}
        ranks: dict[int, dict[str, int]] = {}
        for name, results in lists.items():
            for rank, (idx, _score) in enumerate(results):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (self.rrf_k + rank + 1)
                ranks.setdefault(idx, {})[name] = rank + 1
        order = sorted(fused, key=lambda i: -fused[i])[:k]
        return [Hit(self.chunks[i], fused[i], ranks[i]) for i in order]

    def top_similarity(self, query: str) -> float:
        """Best raw cosine similarity - used by the grounding check."""
        res = self.vectors.search(query, 1)
        return res[0][1] if res else 0.0

    def best_coverage(self, query: str, hits: list[Hit]) -> float:
        index = {c.id: i for i, c in enumerate(self.chunks)}
        return max((self.bm25.coverage(query, index[h.chunk.id]) for h in hits), default=0.0)


Reranker = Callable[[str, list[Hit]], list[Hit]]
