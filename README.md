# Production RAG Kit

**RAG that cites its sources, says "I don't know" when it doesn't, and proves both with an eval harness.**

Most RAG demos stop at "embed the docs, stuff the top chunks into a prompt". That's the version that hallucinates in front of your customers. This kit adds the parts production systems need:

| Problem in typical RAG | What this kit does |
|---|---|
| Misses exact terms (error codes, SKUs, plan names) | **Hybrid retrieval**: BM25 + vector search fused with Reciprocal Rank Fusion |
| Loses context at chunk boundaries | **Structure-aware chunking**: splits on headings and paragraphs, with overlap, and keeps the section title and character offsets |
| Answers from loosely related text | **Grounding check** before generation: refuses when the retrieved context doesn't cover the question |
| Unverifiable answers | **Enforced citations** `[n]`: invalid citations are stripped, and an answer with none is replaced by a refusal |
| "It feels better" | **Eval harness**: hit@k, MRR, answer accuracy, refusal accuracy, false refusals and latency, per retrieval mode |

Runs **fully offline** out of the box (no API key), so you can clone it and see it work in 30 seconds. You can plug in OpenAI, Gemini, Claude (through an OpenAI-compatible gateway), Ollama or vLLM for embeddings and generation.

## Quick start

```bash
pip install -e ".[dev]"
pytest                                  # 9 tests
python -m ragkit.evals --show-failures  # run the eval suite
uvicorn ragkit.server:app --port 8000   # API over the sample docs
```

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "How long do I have to get a full refund on an annual plan?"}' | jq '{text, refused, citations}'
```

```json
{
  "text": "Annual plans can be refunded in full within 30 days of the purchase date. [1] After 30 days, annual plans are refunded pro-rata for the unused full months, minus a 10% processing fee. [1]",
  "refused": false,
  "citations": [{ "n": 1, "source": "refunds.md", "section": "Annual plans", "chunk_id": "…", "snippet": "…" }]
}
```

Ask something the docs don't cover, and it refuses instead of improvising:

```json
{ "text": "I couldn't find this in the provided documents.", "refused": true, "reason": "context doesn't cover the question (coverage=0.24)" }
```

## Eval results (offline baseline)

Sample corpus: 6 help-centre docs for a fictional SaaS, "Northwind Cloud". 28 questions, 5 of them deliberately unanswerable.

| mode | hit@k | MRR | answer accuracy | refusal accuracy | false refusals |
|---|---|---|---|---|---|
| bm25 | 1.00 | 0.98 | 0.78 | 0.80 | 2 |
| vector | 1.00 | 0.98 | 0.83 | 0.80 | 2 |
| hybrid | 1.00 | 0.98 | 0.78 | 0.80 | 2 |

**Reading this honestly:**
- **Retrieval is solved on this corpus:** the right document is always in the top 4.
- **The remaining misses come from the offline extractive answerer**, a deliberately simple stand-in for an LLM, and from the coverage threshold. `--show-failures` lists each one. A real LLM closes most of the answer-accuracy gap, and the harness tells you by how much.
- **"Vector" here is an offline hashing embedder.** It's lexical, so hybrid shows no gain over BM25 in this run. On real corpora with a real embedding model, hybrid usually beats either retriever alone. Run the same eval to check on your data.
- **The thresholds were tuned on this same small set.** For your corpus, keep a held-out question set.

That's the point of the kit: you get numbers, failure lists and a regression test (`test_eval_harness_quality_floor`) instead of vibes.

## Use real models

```python
from ragkit.pipeline import RAGPipeline
from ragkit.retrieval import OpenAIEmbedder
from ragkit.generation import OpenAICompatibleLLM

pipe = RAGPipeline(
    embedder=OpenAIEmbedder("<embedding-model>"),
    llm=OpenAICompatibleLLM("<chat-model>"),   # any OpenAI-compatible endpoint
)
pipe.ingest_dir("my_docs/")
answer = pipe.ask("What is our refund window?")
```

For the API server, set `RAG_LLM_MODEL`, `RAG_LLM_BASE_URL`, `OPENAI_API_KEY` and `RAG_DOCS`.

## How it works

```mermaid
flowchart TD
    D[Documents] --> C[Chunk by heading, paragraph, sentence<br/>with overlap + source/section/offsets]
    C --> I[(BM25 index + vector index)]
    Q[Question] --> B[BM25 top-20]
    Q --> V[Vector top-20]
    I -.-> B
    I -.-> V
    B --> F[Reciprocal Rank Fusion -> top-k]
    V --> F
    F --> G{Grounding check<br/>does the context cover the question?}
    G -- no --> X[Refuse: I don't know]
    G -- yes --> L[LLM with numbered sources<br/>must cite n]
    L --> K{Citations valid?}
    K -- no --> X
    K -- yes --> A[Answer + citations<br/>source, section, snippet]
```

## Production checklist (what I'd add for a real deployment)

- **Store:** vector store in pgvector, Qdrant or OpenSearch. BM25 via Postgres full-text search or OpenSearch.
- **Ranking:** a cross-encoder or LLM reranker on the fused top-20.
- **Ingestion:** incremental re-indexing on document change, plus per-tenant and per-permission filtering at retrieval time.
- **Evals:** an LLM-as-judge faithfulness score in the harness, with evals run in CI on every prompt or model change.
- **Observability:** tracing (query, chunks, prompt, answer, latency, cost) and a feedback loop from thumbs-down to new eval cases.

## Need this for your product?

I'm Naman Kaushik, a backend and applied-AI engineer with 15 years of experience. I've built production RAG and semantic search over large, messy datasets, LLM-as-judge dedup pipelines and multi-provider LLM systems. If your AI feature hallucinates, misses obvious answers, or you can't tell whether a change made it better, I can help.

**→ [namankaushik.me](https://namankaushik.me)**

## License

MIT
