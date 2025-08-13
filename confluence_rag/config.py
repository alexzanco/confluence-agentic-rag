from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional

from dotenv import load_dotenv


@dataclass
class Settings:
    confluence_base_url: str
    confluence_auth: str
    confluence_spaces: List[str]
    confluence_labels: List[str]
    db_url: str
    embedding_model: str
    rerank_model: str
    generation_model: str
    openai_api_key: Optional[str]
    model_device: str
    hf_cache_dir: str
    embedding_device: str
    rerank_device: str


def get_settings() -> Settings:
    # Load .env once per process
    load_dotenv()
    base_url = os.getenv("CONFLUENCE_BASE_URL", "").rstrip("/")
    auth = os.getenv("CONFLUENCE_AUTH", "")
    spaces = [s.strip() for s in os.getenv("CONFLUENCE_SPACES", "").split(",") if s.strip()]
    labels = [l.strip() for l in os.getenv("CONFLUENCE_LABELS", "").split(",") if l.strip()]
    db_url = os.getenv("DB_URL", "postgresql+psycopg://postgres:postgres@localhost:5432/confluence_rag")
    # normalize to psycopg3 driver if not specified
    if db_url.startswith("postgresql://"):
        db_url = db_url.replace("postgresql://", "postgresql+psycopg://", 1)
    embedding_model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    rerank_model = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
    generation_model = os.getenv("GENERATION_MODEL", "gpt-4o-mini")
    openai_api_key = os.getenv("OPENAI_API_KEY")
    model_device = os.getenv("MODEL_DEVICE", "auto")
    embedding_device = os.getenv("EMBEDDING_DEVICE") or model_device or "auto"
    rerank_device = os.getenv("RERANK_DEVICE") or model_device or "auto"

    # Hugging Face cache config (to avoid repeated downloads)
    # Priority: HF_HOME or TRANSFORMERS_CACHE or default under LOCALAPPDATA / ~/.cache
    default_base = os.getenv("LOCALAPPDATA", os.path.expanduser("~/.cache"))
    default_hf = os.path.join(default_base, "huggingface", "hub")
    hf_cache_dir = os.getenv("HF_HOME") or os.getenv("TRANSFORMERS_CACHE") or default_hf

    # Export envs for downstream libraries if not set
    os.environ.setdefault("HF_HOME", hf_cache_dir)
    os.environ.setdefault("TRANSFORMERS_CACHE", hf_cache_dir)
    os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", hf_cache_dir)
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    if not base_url:
        raise RuntimeError("CONFLUENCE_BASE_URL must be set")
    if not auth:
        raise RuntimeError("CONFLUENCE_AUTH must be set (email:token or PAT)")

    return Settings(
        confluence_base_url=base_url,
        confluence_auth=auth,
        confluence_spaces=spaces,
        confluence_labels=labels,
        db_url=db_url,
        embedding_model=embedding_model,
        rerank_model=rerank_model,
        generation_model=generation_model,
        openai_api_key=openai_api_key,
        model_device=model_device,
        hf_cache_dir=hf_cache_dir,
        embedding_device=embedding_device,
        rerank_device=rerank_device,
    )

