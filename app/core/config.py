"""Backend settings, read once from environment variables (never from source code)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

# Model files downloaded at build time (see Dockerfile).
MODEL_FILE = "onnx/model_quint8_avx2.onnx"
SENTENCEPIECE_FILE = "sentencepiece.bpe.model"

# sentence_bert_config.json -> max_seq_length. Includes the two special tokens.
MAX_MODEL_TOKENS = 128
EMBEDDING_DIMENSIONS = 384

# SPEC RF-07.
MAX_PAGES = 100

# One text per run. With the int8 model, padding in a batch changes the vectors slightly
# (cosine 0.995 against the text alone), and on 0.1 CPU one at a time was also faster
# (11 chunks: 8.1 s against 12.5 s in batches of 16; measured 2026-11-07).
EMBED_BATCH_SIZE = 1
STORAGE_BUCKET = "documents"
JWT_AUDIENCE = "authenticated"


@dataclass(frozen=True)
class Settings:
    supabase_url: str
    supabase_secret_key: str
    model_dir: Path
    # Chat (feature rag-chat). The Groq key is optional so PDF processing never depends on it.
    groq_api_key: str | None = None
    # llama-3.3-70b-versatile was withdrawn by Groq (404 model_not_found, rag-chat T-13, 2026-12-22).
    groq_model: str = "openai/gpt-oss-120b"
    # For reasoning models; "off" in the environment sends no reasoning fields.
    groq_reasoning_effort: str | None = "low"
    groq_base_url: str = "https://api.groq.com/openai/v1"
    rag_top_k: int = 6
    # Calibrated 2026-12-21 (rag-chat T-12): unrelated questions <= 0.43, in-scope >= 0.64 on the BOE notebook.
    rag_min_similarity: float = 0.5
    chat_max_question_chars: int = 1000
    chat_rate_limit_per_minute: int = 10
    groq_max_retry_wait_seconds: float = 5.0


def _required(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing environment variable {name}")
    return value


def _optional(name: str, default: str) -> str:
    return os.environ.get(name, "").strip() or default


def _reasoning_effort(value: str) -> str | None:
    return None if value.lower() == "off" else value


@lru_cache
def get_settings() -> Settings:
    return Settings(
        supabase_url=_required("SUPABASE_URL").rstrip("/"),
        supabase_secret_key=_required("SUPABASE_SECRET_KEY"),
        model_dir=Path(os.environ.get("MODEL_DIR", "/app/model")),
        groq_api_key=os.environ.get("GROQ_API_KEY", "").strip() or None,
        groq_model=_optional("GROQ_MODEL", "openai/gpt-oss-120b"),
        groq_reasoning_effort=_reasoning_effort(_optional("GROQ_REASONING_EFFORT", "low")),
        groq_base_url=_optional("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/"),
        rag_top_k=int(_optional("RAG_TOP_K", "6")),
        rag_min_similarity=float(_optional("RAG_MIN_SIMILARITY", "0.5")),
        chat_max_question_chars=int(_optional("CHAT_MAX_QUESTION_CHARS", "1000")),
        chat_rate_limit_per_minute=int(_optional("CHAT_RATE_LIMIT_PER_MINUTE", "10")),
        groq_max_retry_wait_seconds=float(_optional("GROQ_MAX_RETRY_WAIT_SECONDS", "5")),
    )
