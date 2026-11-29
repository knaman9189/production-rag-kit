"""Answer generation with enforced citations and validation.

The LLM sees numbered sources and must cite them as [n]. After generation every
citation is checked: citations to sources that don't exist are dropped, and an answer
with no valid citation is treated as ungrounded and replaced by a refusal.
"""

from __future__ import annotations

import os
import re
from typing import Protocol

import httpx

from .retrieval import Hit, tokenize

REFUSAL = "I couldn't find this in the provided documents."

SYSTEM_PROMPT = """Answer the question using ONLY the numbered sources below.
Rules:
- Cite every claim with the source number in square brackets, e.g. [1] or [2][3].
- If the sources do not contain the answer, reply exactly: "{refusal}"
- Be concise. Do not use outside knowledge."""


def build_prompt(question: str, hits: list[Hit]) -> list[dict]:
    sources = "\n\n".join(f"[{i}] ({h.chunk.cite()})\n{h.chunk.text}" for i, h in enumerate(hits, 1))
    return [
        {"role": "system", "content": SYSTEM_PROMPT.format(refusal=REFUSAL)},
        {"role": "user", "content": f"Sources:\n{sources}\n\nQuestion: {question}"},
    ]


class LLM(Protocol):
    def generate(self, question: str, hits: list[Hit]) -> str: ...


class OpenAICompatibleLLM:
    """OpenAI, Gemini (OpenAI endpoint), Groq, Ollama, vLLM, ..."""

    def __init__(self, model: str, base_url: str = "https://api.openai.com/v1",
                 api_key_env: str = "OPENAI_API_KEY", temperature: float = 0.0):
        self.model, self.base_url, self.temperature = model, base_url.rstrip("/"), temperature
        self.key = os.getenv(api_key_env, "")

    def generate(self, question: str, hits: list[Hit]) -> str:
        r = httpx.post(f"{self.base_url}/chat/completions", timeout=60,
                       headers={"Authorization": f"Bearer {self.key}"},
                       json={"model": self.model, "temperature": self.temperature,
                             "messages": build_prompt(question, hits)})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"] or ""


class ExtractiveLLM:
    """Offline answerer: picks the source sentences that best match the question and
    cites them. Deterministic, free, and good enough to demo + test the pipeline."""

    def __init__(self, max_sentences: int = 2, idf=None):
        self.max_sentences = max_sentences
        self.idf = idf  # term -> weight; the pipeline wires in the BM25 index's IDF

    def generate(self, question: str, hits: list[Hit]) -> str:
        q = set(tokenize(question))
        weight = self.idf or (lambda _t: 1.0)
        scored = []
        for n, h in enumerate(hits, 1):
            for s in re.split(r"(?<=[.!?])\s+|\n+", h.chunk.text):
                s = s.strip(" -*")
                score = sum(weight(t) for t in q & set(tokenize(s)))
                if score and len(s) > 20:
                    scored.append((score - 0.01 * n, s, n))
        if not scored:
            return REFUSAL
        scored.sort(key=lambda x: -x[0])
        best = scored[0][0]
        picked = [x for x in scored[: self.max_sentences] if x[0] >= 0.6 * best]
        return " ".join(f"{s} [{n}]" for _, s, n in picked)


CITATION = re.compile(r"\[(\d+)\]")


def validate_citations(answer: str, n_sources: int) -> tuple[str, list[int]]:
    """Drop citations to non-existent sources; return cleaned answer + valid source numbers."""
    valid: list[int] = []

    def keep(m: re.Match) -> str:
        n = int(m.group(1))
        if 1 <= n <= n_sources:
            if n not in valid:
                valid.append(n)
            return m.group(0)
        return ""

    return CITATION.sub(keep, answer).strip(), valid
