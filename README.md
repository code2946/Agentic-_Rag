# Agentic RAG over arXiv

A production-grade Retrieval-Augmented Generation system that ingests arXiv papers,
indexes them for **hybrid search** (BM25 + dense vectors), and answers research
questions through a **LangGraph agentic workflow** with grading, query rewriting,
and inline citations.

Built as a focused, runnable distillation of the patterns used by real RAG
systems: typed config, async I/O, healthchecked containers, deterministic ranking
fusion, a guarded agent loop, and a cache in front of the LLM.

```
                 ┌──────────────┐    ┌──────────────┐
   Gradio  ─────▶│   FastAPI    │◀──▶│    Redis     │
                 │   /api/v1    │    │  (24h cache) │
                 └──────┬───────┘    └──────────────┘
                        │
         ┌──────────────┼─────────────────┐
         ▼              ▼                 ▼
  ┌────────────┐  ┌────────────┐   ┌──────────────┐
  │ Postgres   │  │ OpenSearch │   │   Groq API   │
  │ metadata   │  │ BM25 + kNN │   │ Llama-3.1-8B │
  └────────────┘  └─────▲──────┘   └──────────────┘
                        │
                ┌───────┴───────┐
                │  Ingestor     │  arXiv → chunks → embeddings → index
                └───────────────┘
```

## What it does

1. **Ingest** the most recent arXiv papers in a category (`cs.AI`, `cs.CL`, …),
   download the PDFs, extract and chunk the text (800 chars / 100 overlap).
2. **Index** chunks into OpenSearch with both an analysed `content` field and a
   384-dim `knn_vector` (HNSW, cosine) produced by `sentence-transformers/all-MiniLM-L6-v2`.
3. **Hybrid retrieve** with **Reciprocal Rank Fusion** of BM25 and kNN rank lists
   (k=60). Score-scale-invariant — the production default.
4. **Agentic answer** via a LangGraph state machine:
   `analyze → retrieve → grade → (rewrite | generate)`. The grader can trigger up
   to two query rewrites before generating a final answer with citations.
5. **Cache** identical `/ask` requests in Redis (`X-Cache: HIT|MISS` header).
6. **Serve** through FastAPI (`/api/v1/...` + auto OpenAPI docs) and a Gradio chat.

## Quickstart

Prereqs: Docker Desktop, ~6 GB free RAM. A free Groq API key from
<https://console.groq.com>.

```bash
git clone https://github.com/saxena-aryan-dev/agentic-rag.git
cd agentic-rag
cp .env.example .env
# Edit .env and put your GROQ_API_KEY in
docker compose up -d --build
```

Wait until `docker compose ps` shows every service `(healthy)`. Then seed:

```bash
make seed                 # ingests 30 recent cs.AI papers
# or: docker compose exec app python -m agentic_rag.ingest --category cs.CL --max 50
```

Try it:

```bash
# REST
curl -s -X POST localhost:8000/api/v1/ask \
  -H "Content-Type: application/json" \
  -d '{"q": "What is RLHF and how is it evaluated?"}' | jq

# Hybrid search (raw retrieval, no LLM)
curl -s -X POST localhost:8000/api/v1/search \
  -H "Content-Type: application/json" \
  -d '{"q": "diffusion model sampling", "k": 5}' | jq

# OpenAPI docs
open http://localhost:8000/docs

# Gradio chat
open http://localhost:7860
```

## API

| Method | Path                       | Purpose                                                            |
| ------ | -------------------------- | ------------------------------------------------------------------ |
| GET    | `/api/v1/health`           | Liveness + version                                                 |
| GET    | `/api/v1/papers`           | List ingested papers (most recent first)                           |
| GET    | `/api/v1/papers/{arxiv_id}`| Single paper by arXiv id                                           |
| POST   | `/api/v1/search`           | Raw hybrid retrieval, returns ranked chunks with fusion provenance |
| POST   | `/api/v1/ask`              | Full agentic answer with citations (Redis-cached, 24h TTL)         |

`/ask` response shape:

```json
{
  "question": "What is RLHF?",
  "answer": "RLHF stands for ... [2401.00001].",
  "citations": [
    {"arxiv_id": "2401.00001", "title": "...", "excerpt": "...", "score": 0.041,
     "sources": ["bm25", "vector"]}
  ],
  "refused": false,
  "rewrites": 0
}
```

## Tech stack

| Layer            | Choice                                   | Why                                                                 |
| ---------------- | ---------------------------------------- | ------------------------------------------------------------------- |
| API              | FastAPI + Uvicorn                        | Async I/O, automatic OpenAPI, fast iteration                        |
| Storage          | PostgreSQL 16                            | Authoritative paper + chunk metadata                                |
| Search           | OpenSearch 2.19 (BM25 + `knn_vector`)    | Single engine for both lexical and dense — easier ops than two      |
| Embeddings       | `sentence-transformers/all-MiniLM-L6-v2` | 384-dim, CPU-friendly, normalised, well-suited to cosine HNSW       |
| LLM              | Groq (`llama-3.1-8b-instant`)            | Free tier, sub-second time-to-first-token                           |
| Agent runtime    | LangGraph                                | Explicit state, conditional edges, bounded retry loop               |
| Cache            | Redis 7                                  | Cheap dedup of repeat `/ask` calls                                  |
| UI               | Gradio                                   | Self-hosted chat without writing a frontend                         |
| Orchestration    | Docker Compose                           | One command, healthcheck-gated startup                              |

## Project layout

```
src/agentic_rag/
  api/        FastAPI routes (health, papers, search, ask)
  db/         SQLAlchemy models + init
  ingest/     arXiv client, PDF parser, chunker, pipeline CLI
  search/     OpenSearch client, mapping, embedder, hybrid RRF
  agent/      LangGraph nodes + graph + prompts + Groq wrapper
  cache/      Redis cache
  ui/         Gradio chat
tests/        Unit tests (no containers required)
docker/       Dockerfile + entrypoint
scripts/      Wait-for-services, seed
.github/      CI workflow (ruff + pytest)
```

## Design notes

- **Why RRF instead of weighted-sum?** Different retrievers produce scores on
  incompatible scales. Rank fusion is parameter-light (`k=60`) and consistently
  beats hand-tuned weights across query types.
- **Why a graded rewrite loop?** Single-shot RAG fails when the query uses
  different vocabulary than the corpus. Grading lets the agent detect retrieval
  failures and try a more specific reformulation, capped at 2 to bound latency.
- **Why bake the embedding model into the image?** First-run downloads stall the
  ingestion pipeline. A `RUN python -c "SentenceTransformer(...)"` step in the
  Dockerfile caches it at build time.
- **Why no auth / multi-tenancy?** Out of scope for a demo. The cleanest hook is
  a middleware that resolves a tenant id, then namespaces both the OpenSearch
  index and the Redis prefix.

## Testing

```bash
pip install -e ".[dev]"
pytest
ruff check src tests
```

Unit tests mock external services — they pass on a laptop without Docker. The CI
workflow (`.github/workflows/ci.yml`) runs ruff + pytest on every push.

## Future work

- Langfuse tracing for end-to-end latency / token cost dashboards
- Airflow DAG for daily incremental ingestion
- Telegram bot for mobile access
- Eval harness (NDCG@k on a held-out query set)
- Multi-tenant isolation

## License

MIT — see `LICENSE`.
