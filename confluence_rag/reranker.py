from __future__ import annotations

from functools import lru_cache
from typing import Iterable, List, Tuple

from sentence_transformers import CrossEncoder
import torch

from .config import get_settings


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    settings = get_settings()
    model_name = settings.rerank_model
    device = settings.rerank_device
    # Auto-detect device by default; if user provides RERANK_DEVICE, honor it
    if device == "auto":
        model = CrossEncoder(model_name, cache_folder=settings.hf_cache_dir)
    else:
        model = CrossEncoder(model_name, cache_folder=settings.hf_cache_dir, device=device)
    return model


def rerank_pairs(query: str, candidates: Iterable[str]) -> List[Tuple[int, float]]:
    model = get_reranker()
    pairs = [[query, c] for c in candidates]
    scores = model.predict(pairs).tolist()
    ranked = sorted(list(enumerate(scores)), key=lambda x: x[1], reverse=True)
    return ranked

