"""Evaluation harness - the part most RAG demos skip.

Metrics (per retrieval mode):
- hit@k            the expected source document is among the retrieved chunks
- MRR              how high the first correct chunk ranks
- answer accuracy  answerable questions: answered, cites the right doc, contains the key fact
- refusal accuracy unanswerable questions: correctly refused instead of hallucinating
- false refusals   answerable questions the system wrongly refused
- p50 latency

Run:  python -m ragkit.evals --docs data/docs --dataset evals/dataset.jsonl
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import dataclass
from pathlib import Path

from .pipeline import RAGPipeline


@dataclass
class EvalCase:
    q: str
    source: str | None
    expect: list[str]


def load_dataset(path: str | Path) -> list[EvalCase]:
    return [EvalCase(**json.loads(line)) for line in Path(path).read_text().splitlines() if line.strip()]


def evaluate(pipe: RAGPipeline, cases: list[EvalCase], mode: str) -> dict:
    by_id = {c.id: c for c in pipe.retriever.chunks}
    hits, rr, correct, refusal_ok, false_refusals, lat = 0, 0.0, 0, 0, 0, []
    answerable = [c for c in cases if c.source]
    unanswerable = [c for c in cases if not c.source]
    failures: list[dict] = []

    for case in cases:
        ans = pipe.ask(case.q, mode=mode)
        lat.append(ans.latency_ms)
        if case.source is None:
            if ans.refused:
                refusal_ok += 1
            else:
                failures.append({"q": case.q, "problem": "answered an unanswerable question",
                                 "answer": ans.text[:160]})
            continue
        sources = [by_id[cid].source for cid in ans.retrieved]
        if case.source in sources:
            hits += 1
            rr += 1.0 / (sources.index(case.source) + 1)
        if ans.refused:
            false_refusals += 1
            failures.append({"q": case.q, "problem": f"refused ({ans.reason})"})
            continue
        cited_right = any(c.source == case.source for c in ans.citations)
        has_fact = all(e.lower() in ans.text.lower() for e in case.expect)
        if cited_right and has_fact:
            correct += 1
        else:
            failures.append({"q": case.q, "problem": "wrong citation" if not cited_right else
                             "missing key fact", "answer": ans.text[:160]})

    n_a = len(answerable) or 1
    return {
        "mode": mode,
        "hit@k": round(hits / n_a, 3),
        "mrr": round(rr / n_a, 3),
        "answer_accuracy": round(correct / n_a, 3),
        "refusal_accuracy": round(refusal_ok / (len(unanswerable) or 1), 3),
        "false_refusals": false_refusals,
        "p50_latency_ms": round(statistics.median(lat), 2) if lat else 0.0,
        "failures": failures,
    }


def report(results: list[dict]) -> str:
    cols = ["mode", "hit@k", "mrr", "answer_accuracy", "refusal_accuracy", "false_refusals", "p50_latency_ms"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in results:
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate the RAG pipeline")
    ap.add_argument("--docs", default="data/docs")
    ap.add_argument("--dataset", default="evals/dataset.jsonl")
    ap.add_argument("--modes", default="bm25,vector,hybrid")
    ap.add_argument("--show-failures", action="store_true")
    args = ap.parse_args()

    cases = load_dataset(args.dataset)
    pipe = RAGPipeline()
    n = pipe.ingest_dir(args.docs)
    print(f"Indexed {n} chunks, {len(cases)} eval questions "
          f"({sum(1 for c in cases if not c.source)} unanswerable)\n")
    results = [evaluate(pipe, cases, m) for m in args.modes.split(",")]
    print(report(results))
    if args.show_failures:
        for r in results:
            for f in r["failures"]:
                print(f"[{r['mode']}] {f}")


if __name__ == "__main__":
    main()
