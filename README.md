# Confluence Agentic RAG (Pydantic, CQL polling)

Turn your Confluence notes (YouTube/book/course summaries) into a fast, cited assistant. It uses Postgres FTS + pgvector for hybrid search, a cross-encoder reranker, and a single-pass, typed pipeline. Sync runs via Confluence CQL polling, so it works on Confluence Free without webhooks or always-on services.

## Why

- You already have rich Confluence pages with Page Properties (summary, tags, topics)
- Start with a minimal prototype (manual/cron sync, Streamlit UI) with a path to a polished Next.js app and smarter sync later

## Features

- Hybrid retrieval: pgvector similarity + Postgres FTS (GIN), fused via RRF
- Strong reranking: cross-encoder trims to the most relevant ~10 passages
- Header-aware chunks: preserves section hierarchy and deep-links to exact headings
- Typed agent tools: deterministic retrieve → rerank → compress → answer pipeline
- CQL polling: on-demand or scheduled “fetch pages changed since <last_sync_at>”
- Citations you can click: `Page Title #Heading` deep links to Confluence

## Architecture

### Ingest & Sync (CQL polling)

- Backfill: REST + CQL search → fetch page IDs/versions → fetch bodies (HTML/Storage) → convert to markdown → header-aware chunking → embed
- Delta sync: `sync:since` queries `lastmodified > <last_sync_at>` (optionally scoped by spaces/labels) and only re-embeds changed sections
- State: `sync_state.last_sync_at` in Postgres

Example CQL:

```text
-- Last week in two spaces
type=page AND space in ("NOTES","BOOKS") AND lastmodified > startOfDay("-7d") ORDER BY lastmodified desc

-- Labeled notes since a timestamp
label in ("youtube-notes","book-notes") AND lastmodified > "2025-08-01 00:00" ORDER BY lastmodified desc
```

### Storage (Postgres)

- Extensions: `pgvector`, `uuid-ossp` (optional)
- Tables
  - `pages(page_id, space, title, url, version, last_modified, labels jsonb, tags jsonb, topics jsonb, properties jsonb)`
  - `sections(id uuid pk, page_id, anchor, h_level, title, html, text, tsv tsvector, embedding vector)`
- Indexes
  - `GIN` on `sections.tsv`
  - `HNSW` (or `IVFFlat`) on `sections.embedding`
  - btree on `(page_id, anchor)` and `(last_modified)`
- Trigger keeps `tsv` in sync: `to_tsvector('simple', title || ' ' || text)`
- Metadata: ingest existing Page Properties (summary, tags, topics, length) into JSONB columns

### Retrieval pipeline (single pass)

1. Dual retrieve (K≈50 each): vector search + FTS
2. RRF fuse (reciprocal rank) into one candidate list
3. Cross-encoder rerank → keep top 10–20
4. Parent expansion to the full section
5. Contextual compression (span extraction) to fit the prompt window
6. Answer generation with strict, per-sentence citations

### Agent (typed tools)

- Tools
  - `search_hybrid(query, filters?) -> List[Candidate]`
  - `rerank(candidates) -> List[Candidate]`
  - `expand_parent(section_id) -> Section`
  - `compress(section, query) -> Snippet`
- Output models

```python
class Citation(BaseModel):
    page_id: str; title: str; anchor: str; url: HttpUrl

class Answer(BaseModel):
    answer: str
    citations: List[Citation]
```

Note: PydanticAI will be integrated to orchestrate these typed tools. For now, the controller is a simple, single-pass function calling tools in sequence. PRs welcome.

### Models (configurable)

- Embeddings (default): `BAAI/bge-m3` (multilingual)
- Reranker (default): `BAAI/bge-reranker-v2-m3`
- Generator: any chat model (OpenAI, Claude, local via vLLM) — optional

### UI

- Prototype: Streamlit (query, filters, expandable citations)

### Evals & Observability

- Add a small `datasets/` (25–50 handcrafted Q/A pairs)
- Evaluate retrieval/answer (faithfulness, relevance, recall)
- Basic tracing logs per step (tool inputs/outputs, timings)

## Data model (quick view)

```
pages
├─ page_id (text) ─ space ─ title ─ url ─ version ─ last_modified (timestamptz)
├─ labels jsonb ─ tags jsonb ─ topics jsonb ─ properties jsonb

sections
├─ id (uuid) pk ─ page_id fk ─ anchor ─ h_level ─ title
├─ html ─ text (markdown) ─ tsv tsvector ─ embedding vector
```

Note: HTML is converted to Markdown (`sections.text`) before embedding and FTS. We keep original HTML for deep-link reconstruction.

---

## Setup

### Prereqs

- Python 3.11+
- Postgres 15+ with `pgvector`
- Confluence Cloud personal access token (or basic auth), site base URL

### Environment

Copy `.env.example` to `.env` and fill values:

```text
CONFLUENCE_BASE_URL=https://<yours>.atlassian.net/wiki
CONFLUENCE_AUTH=<email:api_token_or_pat>
CONFLUENCE_SPACES=NOTES,BOOKS
CONFLUENCE_LABELS=

DB_URL=postgresql://user:pass@localhost:5432/confluence_rag

EMBEDDING_MODEL=BAAI/bge-m3
RERANK_MODEL=BAAI/bge-reranker-v2-m3
GENERATION_MODEL=gpt-4o-mini
OPENAI_API_KEY=

# Device control: auto/cpu/cuda
MODEL_DEVICE=auto
EMBEDDING_DEVICE=auto
RERANK_DEVICE=auto

# Hugging Face cache (optional; prevents re-downloads)
HF_HOME=D:\projects\mmlab\cache\huggingface\hub
```

### Install

CPU-only:

```bash
pip install -r requirements.txt
```

CUDA (if you have a working CUDA install):

```bash
pip install -r requirements-cuda.txt
```

### Database

Create tables and indexes:

```bash
python -m confluence_rag.cli db:migrate
```

### Sync & Run

Backfill everything:

```bash
python -m confluence_rag.cli sync:all
```

Run the UI:

```bash
python -m confluence_rag.cli serve:ui
```

CLI query (JSON output):

```bash
python -m confluence_rag.cli query "What are my notes on vector search?"
```

### Cleaning

Reset data and sync state:

```bash
python -m confluence_rag.cli db:clean --confirm
```

---

## Troubleshooting

- Only 50 pages synced: pagination follows `_links.next`; double-check `CONFLUENCE_SPACES`/`CONFLUENCE_LABELS` (comma-separated, no spaces) and rerun `sync:all`.
- CUDA/meta tensor errors: set `EMBEDDING_DEVICE=cpu` or `RERANK_DEVICE=cpu` selectively in `.env`.
- Re-downloading models: set `HF_HOME` (or `TRANSFORMERS_CACHE`) to a stable, writable path.
- `vector <-> double precision[]` error: ensure pgvector is installed and `sections.embedding` is `vector(1024)`.

## Roadmap

- Integrate PydanticAI to orchestrate the typed tools with a stricter controller (planned)
- Add filters in UI (spaces, labels, tags)
- Add eval scripts and simple tracing
- Optional Next.js UI with streaming step indicators

## License

MIT

## Acknowledgements

- PostgreSQL, pgvector
- SentenceTransformers, Hugging Face
- Streamlit
- Pydantic / PydanticAI

