"""Answers a question about a notebook from its own documents (SPEC RF-03..RF-13)."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from app.repositories.supabase_repository import ChatRepository, StoredExchange, _vector_literal
from app.services.citations import Citation, resolve_citations
from app.services.llm import LlmClient
from app.services.prompt import NOT_FOUND_TOKEN, build_messages
from app.services.rate_limiter import RateLimiter

logger = logging.getLogger("documind")


class NotebookNotFound(Exception):
    """Missing or another user's notebook: both look the same (SPEC CA-05)."""


class UserRateLimited(Exception):
    def __init__(self, retry_after: float) -> None:
        super().__init__("user_rate_limited")
        self.retry_after = retry_after


class QuestionEmbedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...


@dataclass(frozen=True)
class ChatResult:
    request_id: str
    kind: str  # answer | not_found | no_ready_sources
    answer: str | None = None
    citations: list[Citation] = field(default_factory=list)
    skipped_sources: int = 0
    in_progress: int | None = None
    failed: int | None = None


def _from_stored(request_id: str, stored: StoredExchange) -> ChatResult:
    citations = [
        Citation(c["number"], c["document_id"], c["file_name"], c["page"], c["excerpt"]) for c in stored.citations
    ]
    return ChatResult(request_id, stored.kind, stored.answer, citations, stored.skipped_sources)


class ChatService:
    def __init__(
        self,
        repository: ChatRepository,
        embedder: QuestionEmbedder,
        llm: LlmClient,
        rate_limiter: RateLimiter,
        top_k: int,
        min_similarity: float,
    ) -> None:
        self._repository = repository
        self._embedder = embedder
        self._llm = llm
        self._limiter = rate_limiter
        self._top_k = top_k
        self._min_similarity = min_similarity
        self._locks: dict[str, tuple[threading.Lock, int]] = {}
        self._locks_guard = threading.Lock()

    def ask(self, user_id: str, notebook_id: str, request_id: str, question: str) -> ChatResult:
        # Two requests with the same id wait for the first and receive its stored result.
        lock = self._acquire_lock(request_id)
        try:
            with lock:
                return self._ask(user_id, notebook_id, request_id, question)
        finally:
            self._release_lock(request_id)

    def _ask(self, user_id: str, notebook_id: str, request_id: str, question: str) -> ChatResult:
        started = time.monotonic()
        stored = self._repository.find_exchange(request_id, user_id)
        if stored is not None:
            self._log(request_id, notebook_id, "replayed", 0, started, None)
            return _from_stored(request_id, stored)

        wait = self._limiter.acquire(user_id)
        if wait > 0:
            self._log(request_id, notebook_id, "user_rate_limited", 0, started, None)
            raise UserRateLimited(wait)

        status = self._repository.get_chat_notebook_status(user_id, notebook_id)
        if status is None:
            self._log(request_id, notebook_id, "notebook_not_found", 0, started, None)
            raise NotebookNotFound()
        if status.ready == 0:
            self._log(request_id, notebook_id, "no_ready_sources", 0, started, None)
            return ChatResult(request_id, "no_ready_sources", in_progress=status.in_progress, failed=status.failed)
        skipped = status.in_progress + status.failed

        vector = self._embedder.embed([question])[0]
        chunks = self._repository.match_chunks(user_id, notebook_id, vector, self._top_k)
        best = max((c.similarity for c in chunks), default=None)

        if best is None or best < self._min_similarity:
            return self._save_not_found(request_id, user_id, notebook_id, question, skipped, len(chunks), started, best)

        reply = self._llm.complete(build_messages(question, chunks))
        if reply.strip() == NOT_FOUND_TOKEN:
            return self._save_not_found(request_id, user_id, notebook_id, question, skipped, len(chunks), started, best)

        text, citations = resolve_citations(reply, chunks)
        stored = self._repository.record_exchange(
            request_id,
            user_id,
            notebook_id,
            question,
            "answer",
            text,
            [
                {"number": c.number, "document_id": c.document_id, "file_name": c.file_name, "page": c.page,
                 "excerpt": c.excerpt}
                for c in citations
            ],
            skipped,
        )
        if stored is None:
            raise NotebookNotFound()
        self._log(request_id, notebook_id, "answer", len(chunks), started, best)
        return _from_stored(request_id, stored)

    def _save_not_found(
        self, request_id, user_id, notebook_id, question, skipped, chunk_count, started, best
    ) -> ChatResult:
        stored = self._repository.record_exchange(
            request_id, user_id, notebook_id, question, "not_found", None, [], skipped
        )
        if stored is None:
            raise NotebookNotFound()
        self._log(request_id, notebook_id, "not_found", chunk_count, started, best)
        return _from_stored(request_id, stored)

    @staticmethod
    def _log(request_id, notebook_id, outcome, chunk_count, started, best) -> None:
        # Never the question, the fragments, the answer or any key (SPEC RF-17).
        logger.info(
            "chat request_id=%s notebook_id=%s result=%s chunks=%s max_similarity=%s duration_ms=%d",
            request_id, notebook_id, outcome, chunk_count,
            "-" if best is None else f"{best:.3f}", (time.monotonic() - started) * 1000,
        )

    def _acquire_lock(self, request_id: str) -> threading.Lock:
        with self._locks_guard:
            lock, users = self._locks.get(request_id, (threading.Lock(), 0))
            self._locks[request_id] = (lock, users + 1)
            return lock

    def _release_lock(self, request_id: str) -> None:
        with self._locks_guard:
            lock, users = self._locks[request_id]
            if users <= 1:
                del self._locks[request_id]
            else:
                self._locks[request_id] = (lock, users - 1)
