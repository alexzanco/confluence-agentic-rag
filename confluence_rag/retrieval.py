from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

from sqlalchemy import func, select, text

from .db import session_scope
from .models import Page, Section


@dataclass
class Candidate:
    section_id: str
    page_id: str
    title: str
    anchor: str
    h_level: int
    text: str
    vector_score: Optional[float]
    fts_rank: Optional[float]


def _vector_literal(vec: List[float]) -> str:
    # pgvector expects a string like '[1,2,3]'
    return "[" + ", ".join(str(float(x)) for x in vec) + "]"


def search_vector(query_vector: List[float], k: int = 50) -> List[Tuple[str, float]]:
    # Returns list of (section_id, distance) where lower is better
    qv = _vector_literal(query_vector)
    with session_scope() as s:
        q = s.execute(
            text(
                """
                SELECT id::text, (embedding <-> CAST(:qv AS vector(1024))) AS distance
                FROM sections
                WHERE embedding IS NOT NULL
                ORDER BY embedding <-> CAST(:qv AS vector(1024))
                LIMIT :k
                """
            ).bindparams(qv=qv, k=k)
        )
        return [(row[0], float(row[1])) for row in q.all()]


def search_fts(query: str, k: int = 50) -> List[Tuple[str, float]]:
    # Returns list of (section_id, rank) where higher is better
    with session_scope() as s:
        q = s.execute(
            text(
                """
                SELECT id::text, ts_rank_cd(tsv, plainto_tsquery('simple', :q)) AS rank
                FROM sections
                WHERE tsv @@ plainto_tsquery('simple', :q)
                ORDER BY rank DESC
                LIMIT :k
                """
            ).bindparams(q=query, k=k)
        )
        return [(row[0], float(row[1])) for row in q.all()]


def rrf_fuse(vec: List[Tuple[str, float]], fts: List[Tuple[str, float]], k: float = 60.0) -> List[Tuple[str, float]]:
    # Reciprocal rank fusion: combine ranks. For vector search, lower distance is better; convert to ranks
    id_to_rrf = {}
    for rank, (sid, _) in enumerate(vec, start=1):
        id_to_rrf[sid] = id_to_rrf.get(sid, 0.0) + 1.0 / (k + rank)
    for rank, (sid, _) in enumerate(fts, start=1):
        id_to_rrf[sid] = id_to_rrf.get(sid, 0.0) + 1.0 / (k + rank)
    fused = sorted(id_to_rrf.items(), key=lambda x: x[1], reverse=True)
    return fused


def load_candidates(section_ids: Iterable[str]) -> List[Candidate]:
    ids = list(section_ids)
    if not ids:
        return []
    with session_scope() as s:
        rows = (
            s.execute(
                text(
                    """
                    SELECT s.id::text, s.page_id, s.title, s.anchor, s.h_level, s.text
                    FROM sections s
                    WHERE s.id::text = ANY(:ids)
                    """
                ).bindparams(ids=ids)
            )
            .mappings()
            .all()
        )
    id_to_row = {r["id"]: r for r in rows}
    candidates = []
    for sid in ids:
        r = id_to_row.get(sid)
        if r:
            candidates.append(
                Candidate(
                    section_id=r["id"],
                    page_id=r["page_id"],
                    title=r["title"],
                    anchor=r["anchor"],
                    h_level=int(r["h_level"]),
                    text=r["text"] or "",
                    vector_score=None,
                    fts_rank=None,
                )
            )
    return candidates

