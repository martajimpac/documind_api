"""Access to Supabase (PostgREST and Storage) with the secret key.

The secret key bypasses RLS, so every user-facing check happens before calling this
repository (see dependencies/auth.py) or inside the SQL functions it calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import BinaryIO, Protocol, Sequence

import httpx

from app.core.config import STORAGE_BUCKET

TIMEOUT = httpx.Timeout(30.0, read=120.0)


class SourceFileMissingError(Exception):
    """The source's PDF is no longer in Storage: retrying would fail again (SPEC RF-06)."""


def _is_missing_object(response: httpx.Response) -> bool:
    # Storage answers a missing object with 404, or with 400 and the real status in the body.
    if response.status_code == 404:
        return True
    if response.status_code != 400:
        return False
    try:
        body = response.json()
    except ValueError:
        return False
    return isinstance(body, dict) and (str(body.get("statusCode")) == "404" or body.get("error") == "not_found")


@dataclass(frozen=True)
class ClaimedDocument:
    id: str
    user_id: str
    storage_path: str
    attempt: str


@dataclass(frozen=True)
class StoredChunk:
    index: int
    page_number: int
    content: str
    embedding: Sequence[float]


@dataclass(frozen=True)
class NotebookStatus:
    ready: int
    in_progress: int
    failed: int


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: int
    document_id: str
    file_name: str
    page_number: int
    content: str
    similarity: float


@dataclass(frozen=True)
class StoredExchange:
    id: str
    kind: str
    answer: str | None
    citations: list[dict]
    skipped_sources: int


class ChatRepository(Protocol):
    def find_exchange(self, request_id: str, user_id: str) -> StoredExchange | None: ...
    def get_chat_notebook_status(self, user_id: str, notebook_id: str) -> NotebookStatus | None: ...
    def match_chunks(
        self, user_id: str, notebook_id: str, embedding: Sequence[float], limit: int
    ) -> list[RetrievedChunk]: ...
    def record_exchange(
        self,
        request_id: str,
        user_id: str,
        notebook_id: str,
        question: str,
        kind: str,
        answer: str | None,
        citations: list[dict],
        skipped_sources: int,
    ) -> StoredExchange | None: ...


def _exchange(row: dict) -> StoredExchange:
    return StoredExchange(
        id=row["id"],
        kind=row["kind"],
        answer=row["answer"],
        citations=row["citations"],
        skipped_sources=row["skipped_sources"],
    )


class ProcessingRepository(Protocol):
    def claim_next_document(self) -> ClaimedDocument | None: ...
    def download_pdf(self, storage_path: str, target: BinaryIO) -> None: ...
    def complete_document(self, document_id: str, attempt: str, chunks: list[StoredChunk]) -> bool: ...
    def fail_document(self, document_id: str, attempt: str, reason: str) -> bool: ...
    def reset_interrupted_processing(self) -> int: ...
    def request_retry(self, document_id: str, user_id: str) -> str: ...


def _vector_literal(values: Sequence[float]) -> str:
    return "[" + ",".join(f"{float(v):.7g}" for v in values) + "]"


class SupabaseRepository:
    def __init__(self, supabase_url: str, secret_key: str, client: httpx.Client | None = None) -> None:
        headers = {"apikey": secret_key}
        if secret_key.startswith("eyJ"):
            # Legacy service_role JWT. The new sb_secret_ keys must only go in the apikey header.
            headers["Authorization"] = f"Bearer {secret_key}"
        self._client = client or httpx.Client(base_url=supabase_url, headers=headers, timeout=TIMEOUT)

    def close(self) -> None:
        self._client.close()

    def _rpc(self, name: str, payload: dict | None = None):
        response = self._client.post(f"/rest/v1/rpc/{name}", json=payload or {})
        response.raise_for_status()
        return response.json()

    def claim_next_document(self) -> ClaimedDocument | None:
        rows = self._rpc("claim_next_document")
        if not rows:
            return None
        row = rows[0]
        return ClaimedDocument(
            id=row["id"], user_id=row["user_id"], storage_path=row["storage_path"], attempt=row["processing_attempt"]
        )

    def download_pdf(self, storage_path: str, target: BinaryIO) -> None:
        """Raises SourceFileMissingError when the object does not exist."""
        with self._client.stream("GET", f"/storage/v1/object/{STORAGE_BUCKET}/{storage_path}") as response:
            if response.status_code in (400, 404):
                response.read()
                if _is_missing_object(response):
                    raise SourceFileMissingError()
            response.raise_for_status()
            for block in response.iter_bytes(64 * 1024):
                target.write(block)

    def complete_document(self, document_id: str, attempt: str, chunks: list[StoredChunk]) -> bool:
        payload = [
            {
                "chunk_index": c.index,
                "page_number": c.page_number,
                "content": c.content,
                "embedding": _vector_literal(c.embedding),
            }
            for c in chunks
        ]
        return bool(
            self._rpc(
                "complete_document_processing",
                {"p_document_id": document_id, "p_attempt": attempt, "p_chunks": payload},
            )
        )

    def fail_document(self, document_id: str, attempt: str, reason: str) -> bool:
        return bool(
            self._rpc(
                "fail_document_processing",
                {"p_document_id": document_id, "p_attempt": attempt, "p_reason": reason},
            )
        )

    def reset_interrupted_processing(self) -> int:
        return int(self._rpc("reset_interrupted_processing"))

    def request_retry(self, document_id: str, user_id: str) -> str:
        return str(self._rpc("request_document_retry", {"p_document_id": document_id, "p_user_id": user_id}))

    # --- Chat (feature rag-chat). Every function checks the user id itself in SQL. ---

    def get_chat_notebook_status(self, user_id: str, notebook_id: str) -> NotebookStatus | None:
        rows = self._rpc("chat_notebook_status", {"p_user_id": user_id, "p_notebook_id": notebook_id})
        if not rows:
            return None
        row = rows[0]
        return NotebookStatus(ready=row["ready"], in_progress=row["in_progress"], failed=row["failed"])

    def match_chunks(
        self, user_id: str, notebook_id: str, embedding: Sequence[float], limit: int
    ) -> list[RetrievedChunk]:
        rows = self._rpc(
            "match_notebook_chunks",
            {
                "p_user_id": user_id,
                "p_notebook_id": notebook_id,
                "p_embedding": _vector_literal(embedding),
                "p_limit": limit,
            },
        )
        return [
            RetrievedChunk(
                chunk_id=r["chunk_id"],
                document_id=r["document_id"],
                file_name=r["file_name"],
                page_number=r["page_number"],
                content=r["content"],
                similarity=float(r["similarity"]),
            )
            for r in rows
        ]

    def record_exchange(
        self,
        request_id: str,
        user_id: str,
        notebook_id: str,
        question: str,
        kind: str,
        answer: str | None,
        citations: list[dict],
        skipped_sources: int,
    ) -> StoredExchange | None:
        rows = self._rpc(
            "record_chat_exchange",
            {
                "p_id": request_id,
                "p_user_id": user_id,
                "p_notebook_id": notebook_id,
                "p_question": question,
                "p_kind": kind,
                "p_answer": answer,
                "p_citations": citations,
                "p_skipped_sources": skipped_sources,
            },
        )
        return _exchange(rows[0]) if rows else None

    def find_exchange(self, request_id: str, user_id: str) -> StoredExchange | None:
        rows = self._rpc("find_chat_exchange", {"p_id": request_id, "p_user_id": user_id})
        return _exchange(rows[0]) if rows else None
