# Confluence Agentic RAG (Pydantic-only, CQL polling)

A prototype RAG that turns your Confluence notes (YouTube/book/course summaries) into a fast, cited assistant. It uses **Postgres FTS + pgvector** for hybrid search, a **cross-encoder reranker**, and a **single-pass PydanticAI agent** with strictly typed tools. Sync is done via **CQL polling** (works on Confluence Free) — no webhooks or always-on services required.

## Why this exists

* You already have rich Confluence pages with **Page Properties** (summary, tags, topics).
* You want a **simple prototype first** (manual/cron sync, Streamlit UI), with a future path to a polished Next.js app and smarter sync.

---

## Features

* **Hybrid retrieval**: pgvector similarity + Postgres FTS (GIN) fused via RRF.
* **Strong reranking**: cross-encoder trims to the most relevant \~10 passages.
* **Header-aware chunks**: preserves section structure and links back to exact headings.
* **Typed agent tools (PydanticAI only)**: deterministic “retrieve → rerank → compress → answer” pipeline.
* **CQL polling**: on-demand or scheduled “fetch pages changed since `<last_sync_at>`”.
* **Citations you can click**: `Page Title #Heading` deep links to Confluence.
* **Portfolio-friendly**: small, understandable codebase; swappable models.

---

## Architecture

### Ingest & Sync (CQL polling)

* **Backfill:** REST + CQL search → fetch page IDs/versions → fetch bodies (HTML/Storage) → convert to markdown → header-aware + semantic chunking.
* **Delta sync:** run `sync:since` which:

  1. queries CQL `lastmodified > <last_sync_at>` (optionally scoped by spaces/labels),
  2. fetches page body + version,
  3. re-chunks, diffs section hashes, and **re-embeds only changed sections**.
* **State:** keep `last_sync_at` in a small `sync_state` table (or a JSON file during prototyping).

**Example CQL snippets**

```text
-- last week in two spaces
type=page AND space in ("NOTES","BOOKS") AND lastmodified > startOfDay("-7d") ORDER BY lastmodified desc

-- labeled notes since a timestamp
label in ("youtube-notes","book-notes") AND lastmodified > "2025-08-01 00:00"
```

### Storage (Postgres)

* Extensions: `pgvector`, `uuid-ossp` (optional).
* **Tables**

  * `pages(page_id, space, title, url, version, last_modified, labels jsonb, tags jsonb, topics jsonb, properties jsonb)`
  * `sections(id uuid pk, page_id, anchor, h_level, title, html, text, tsv tsvector, embedding vector)`
* **Indexes**

  * `GIN` on `sections.tsv`
  * `HNSW` (or IVFFlat) on `sections.embedding`
  * btree on `(page_id, anchor)` and `(last_modified)`
* **Triggers**

  * maintain `tsv` via `to_tsvector('simple', title || ' ' || text)`
* **Metadata**

  * ingest existing **Page Properties** (summary, tags, topics, length) into the JSONB columns for filtering.

### Retrieval pipeline (single pass)

1. **Dual retrieve** (K≈50 each): vector search + FTS.
2. **RRF fuse** (reciprocal rank) into a single candidate list.
3. **Cross-encoder rerank** → keep top 10–20.
4. **Parent expansion** to the full section.
5. **Contextual compression** (span extraction) to fit the prompt window.
6. **Answer generation** with **strict, per-sentence citations**: `[{pageId, title, anchor, url}]`.

### The Agent (PydanticAI only)

* **Why Pydantic only?** Minimal moving parts; great type safety; easy to reason about.
* **Tools**

  * `search_hybrid(query, filters?) -> List[Candidate]`
  * `rerank(candidates) -> List[Candidate]`
  * `expand_parent(section_id) -> Section`
  * `compress(section, query) -> Snippet`
* **Output model**

  ```python
  class Citation(BaseModel):
      page_id: str; title: str; anchor: str; url: HttpUrl

  class Answer(BaseModel):
      answer: str
      citations: List[Citation]
  ```
* **Controller**: a single function calls tools in sequence (no loops/graphs).

### Models (configurable)

* **Embeddings (default)**: `BGE-M3` (open) — multilingual and solid.
  *Alternative*: a managed embedding (e.g., Voyage) if you want hosted speed.
* **Reranker (default)**: `bge-reranker-v2-m3` (open).
  *Alternative*: a managed reranker (Cohere/Voyage) via env switch.
* **Generator**: any chat model you prefer (OpenAI, Claude, local via vLLM) — the agent is model-agnostic.

### UI

* **Prototype**: Streamlit search page (query, filters for spaces/labels/tags, expandable citations).
* **Later**: Next.js (shadcn/ui) with streaming step indicators (“Retrieving… Reranking… Answering…”).

### Evals & Observability

* Add a tiny `datasets/` with 25–50 handcrafted Q/A pairs.
* Run retrieval/answer evals (faithfulness, answer relevance, retrieval recall).
* Basic tracing logs per step (tool inputs/outputs, timings).

---

## Setup (minimal)

**Prereqs**

* Python 3.11+, Postgres 15+ with `pgvector`.
* Confluence Cloud personal access token (or basic auth), site base URL.

**Env**

```
CONFLUENCE_BASE_URL=https://<yours>.atlassian.net/wiki
CONFLUENCE_AUTH=<token or user:pass>
CONFLUENCE_SPACES=NOTES,BOOKS
DB_URL=postgresql://user:pass@localhost:5432/confluence_rag
EMBEDDING_MODEL=bge-m3
RERANK_MODEL=bge-reranker-v2-m3
GENERATION_MODEL=gpt-4o-mini
```

**Commands**

* `sync:all` — full backfill (CQL → fetch bodies → chunk → embed → index).
* `sync:since` — delta since `last_sync_at` (updates sections & embeddings).
* `serve:ui` — run Streamlit prototype.
* `query "<your question>"` — CLI search with JSON output (for testing/pipes).

**Postgres quickstart**

```sql
CREATE EXTENSION IF NOT EXISTS vector;
-- create tables + indexes (provided in /db/migrations)
```

---

## Data model (quick view)

```
pages
├─ page_id (text) ─ space ─ title ─ url ─ version ─ last_modified (timestamptz)
├─ labels jsonb ─ tags jsonb ─ topics jsonb ─ properties jsonb

sections
├─ id (uuid) pk ─ page_id fk ─ anchor ─ h_level ─ title
├─ html ─ text ─ tsv tsvector ─ embedding vector
```

---
