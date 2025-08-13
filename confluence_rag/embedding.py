from __future__ import annotations

from functools import lru_cache
from typing import Iterable, List

import numpy as np
from sentence_transformers import SentenceTransformer
import torch

from .config import get_settings


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    settings = get_settings()
    model_name = settings.embedding_model
    device = settings.embedding_device
    # Device 'auto' lets the library choose CUDA if available; avoids meta tensor edge cases
    kw = {"cache_folder": settings.hf_cache_dir}
    if device != "auto":
        kw["device"] = device
    model = SentenceTransformer(model_name, **kw)
    return model


def embed_texts(texts: Iterable[str]) -> List[List[float]]:
    model = get_embedding_model()
    embeddings = model.encode(list(texts), normalize_embeddings=True, batch_size=32, convert_to_numpy=True)
    if isinstance(embeddings, np.ndarray):
        return embeddings.astype(np.float32).tolist()
    return [list(map(float, row)) for row in embeddings]

