from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from pydantic import BaseModel, HttpUrl

from .config import get_settings
from .embedding import embed_texts
from .retrieval import Candidate, load_candidates, rrf_fuse, search_fts, search_vector
from .reranker import rerank_pairs
from sqlalchemy import text
from .db import session_scope


class Citation(BaseModel):
    page_id: str
    title: str
    anchor: str
    url: HttpUrl


class Answer(BaseModel):
    answer: str
    citations: List[Citation]


def build_confluence_url(page_id: str) -> str:
    # We stored full url in pages; look it up
    with session_scope() as s:
        row = s.execute(
            text("SELECT url FROM pages WHERE page_id = :pid"),
            {"pid": page_id},
        ).first()
    if row:
        return row[0]
    base = get_settings().confluence_base_url
    return f"{base}/pages/{page_id}"


def search_hybrid(query: str, k_each: int = 50) -> List[Candidate]:
    query_vec = embed_texts([query])[0]
    vec = search_vector(query_vec, k=k_each)
    fts = search_fts(query, k=k_each)
    fused = rrf_fuse(vec, fts)
    section_ids = [sid for sid, _ in fused]
    return load_candidates(section_ids)


def rerank(candidates: List[Candidate], query: str, top_k: int = 15) -> List[Candidate]:
    if not candidates:
        return []
    ranking = rerank_pairs(query, [c.text for c in candidates])
    ordered = [candidates[i] for i, _ in ranking[:top_k]]
    return ordered


def expand_parent(section_id: str) -> Optional[Candidate]:
    # Already section-level; for now return the same with full text
    for c in load_candidates([section_id]):
        return c
    return None


def compress(section: Candidate, query: str, max_chars: int = 1200) -> str:
    # Simple heuristic compression: keep sentences containing any query term
    text = section.text or ""
    tokens = [t for t in query.lower().split() if len(t) > 2]
    sentences = [s.strip() for s in text.split(". ")]
    selected: List[str] = []
    for s in sentences:
        low = s.lower()
        if any(t in low for t in tokens):
            selected.append(s)
        if sum(len(x) for x in selected) > max_chars:
            break
    if not selected:
        return text[:max_chars]
    return ". ".join(selected)[:max_chars]


def answer_query(query: str) -> Answer:
    settings = get_settings()
    # Retrieve
    candidates = search_hybrid(query)
    reranked = rerank(candidates, query)
    # Expand and compress
    snippets: List[Tuple[Candidate, str]] = []
    for c in reranked[:10]:
        sec = expand_parent(c.section_id)
        if sec:
            snippets.append((sec, compress(sec, query)))

    # Try generation with OpenAI if configured; otherwise extractive answer
    answer_text = None
    if settings.openai_api_key:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=settings.openai_api_key)
            system = "Answer the user question using the provided context snippets. Cite with [#] markers."
            context = "\n\n".join([f"[{i+1}] {snip}" for i, (_, snip) in enumerate(snippets)])
            prompt = f"Question: {query}\n\nContext:\n{context}\n\nAnswer:"
            resp = client.chat.completions.create(
                model=settings.generation_model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
            )
            answer_text = resp.choices[0].message.content
        except Exception:
            answer_text = None
    if not answer_text:
        # Simple extractive concatenation
        answer_text = "\n\n".join([snip for _, snip in snippets])

    citations: List[Citation] = []
    for i, (sec, _) in enumerate(snippets):
        url = build_confluence_url(sec.page_id)
        anchor_url = f"{url}#{sec.anchor}" if sec.anchor else url
        citations.append(
            Citation(page_id=sec.page_id, title=sec.title, anchor=sec.anchor, url=anchor_url)  # type: ignore[arg-type]
        )

    return Answer(answer=answer_text, citations=citations)

