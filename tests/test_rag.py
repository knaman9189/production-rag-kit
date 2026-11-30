from pathlib import Path

from ragkit.chunking import chunk_document
from ragkit.evals import evaluate, load_dataset
from ragkit.generation import REFUSAL, validate_citations
from ragkit.pipeline import RAGPipeline
from ragkit.retrieval import tokenize

ROOT = Path(__file__).resolve().parents[1]


def pipe() -> RAGPipeline:
    p = RAGPipeline()
    p.ingest_dir(ROOT / "data/docs")
    return p


def test_chunks_keep_source_section_and_offsets():
    text = (ROOT / "data/docs/billing.md").read_text()
    chunks = chunk_document(text, "billing.md", max_chars=300)
    assert len(chunks) > 3
    assert all(c.source == "billing.md" for c in chunks)
    plans = [c for c in chunks if c.section == "Plans"]
    assert plans and "$99" in "".join(c.text for c in plans)
    assert all(text[c.start:c.start + 20] == c.text[:20] for c in chunks)


def test_stemming_matches_word_forms():
    assert tokenize("Refunds deleted webhooks") == tokenize("refund delete webhook")


def test_answer_has_valid_citation_to_right_doc():
    a = pipe().ask("How much does the Team plan cost per month?")
    assert not a.refused
    assert "$99" in a.text
    assert any(c.source == "billing.md" for c in a.citations)


def test_exact_error_code_lookup():
    a = pipe().ask("What does error NW-4031 mean?")
    assert not a.refused and "permission" in a.text


def test_unanswerable_question_is_refused():
    a = pipe().ask("Does Northwind offer a mobile app for iPhone?")
    assert a.refused and a.text == REFUSAL and not a.citations


def test_invalid_citations_are_dropped():
    text, valid = validate_citations("Fact one [1]. Made up [7]. Fact two [2][1].", n_sources=3)
    assert valid == [1, 2] and "[7]" not in text


def test_answer_without_citations_becomes_refusal():
    class NoCiteLLM:
        def generate(self, q, hits):
            return "The Team plan is great and costs whatever you like."

    p = RAGPipeline(llm=NoCiteLLM())
    p.ingest_dir(ROOT / "data/docs")
    a = p.ask("How much does the Team plan cost per month?")
    assert a.refused and a.reason == "no valid citations"


def test_eval_harness_quality_floor():
    r = evaluate(pipe(), load_dataset(ROOT / "evals/dataset.jsonl"), "hybrid")
    assert r["hit@k"] >= 0.95
    assert r["answer_accuracy"] >= 0.75
    assert r["refusal_accuracy"] >= 0.8


def test_api():
    from fastapi.testclient import TestClient
    import os
    os.environ["RAG_DOCS"] = str(ROOT / "data/docs")
    import importlib
    import ragkit.server as server
    importlib.reload(server)
    c = TestClient(server.app)
    assert c.get("/health").json()["chunks"] > 0
    body = c.post("/ask", json={"question": "How often are backups taken?"}).json()
    assert "6 hours" in body["text"] and body["citations"]


def test_reingesting_is_idempotent():
    p = pipe()
    before = len(p.retriever.chunks)
    added = p.ingest_dir(ROOT / "data/docs")
    assert added == 0 and len(p.retriever.chunks) == before
