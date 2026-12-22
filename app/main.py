"""DocuMind backend: processes uploaded PDFs into chunks with embeddings (feature pdf-processing)."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routers import chat, processing
from app.core.config import get_settings
from app.repositories.supabase_repository import SupabaseRepository
from app.services.chat_service import ChatService
from app.services.document_processor import DocumentProcessor
from app.services.embedder import Embedder
from app.services.llm import GroqClient
from app.services.processing_worker import ProcessingWorker
from app.services.rate_limiter import RateLimiter

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
# httpx logs every URL at INFO; keep it quiet so storage paths do not fill the logs.
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("documind")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    repository = SupabaseRepository(settings.supabase_url, settings.supabase_secret_key)
    # The model is in the image (downloaded at build time), never fetched at startup.
    # One copy of the model, shared by the worker and the chat questions.
    embedder = Embedder(settings.model_dir)
    worker = ProcessingWorker(repository, DocumentProcessor(embedder))
    if not settings.groq_api_key:
        logger.warning("GROQ_API_KEY is not set: chat answers will fail with llm_error")
    llm = GroqClient(
        settings.groq_api_key,
        settings.groq_model,
        settings.groq_base_url,
        settings.groq_max_retry_wait_seconds,
        reasoning_effort=settings.groq_reasoning_effort,
    )
    try:
        reset = repository.reset_interrupted_processing()
        logger.info("Sources put back to pending after a restart: %s", reset)
    except Exception:
        logger.exception("Could not reset interrupted processing")
    app.state.repository = repository
    app.state.worker = worker
    app.state.embedder = embedder
    app.state.chat = ChatService(
        repository,
        embedder,
        llm,
        RateLimiter(settings.chat_rate_limit_per_minute),
        settings.rag_top_k,
        settings.rag_min_similarity,
    )
    worker.start()
    try:
        yield
    finally:
        worker.stop(timeout=5)
        repository.close()


# No interactive docs or OpenAPI description: the app does not need them and they would
# publish the API surface (SPEC RF-08, CA-15).
app = FastAPI(title="DocuMind backend", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.include_router(processing.router)
app.include_router(chat.router)
