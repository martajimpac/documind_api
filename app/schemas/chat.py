from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, field_validator

from app.core.config import get_settings


class ChatRequest(BaseModel):
    request_id: UUID
    question: str

    @field_validator("question")
    @classmethod
    def _trimmed_and_bounded(cls, value: str) -> str:
        value = value.strip()
        if not 1 <= len(value) <= get_settings().chat_max_question_chars:
            raise ValueError("question length out of range")
        return value


class CitationOut(BaseModel):
    number: int
    document_id: str
    file_name: str
    page: int
    excerpt: str


class ChatResponse(BaseModel):
    request_id: str
    kind: str
    answer: str | None = None
    citations: list[CitationOut] = []
    skipped_sources: int = 0
    in_progress: int | None = None
    failed: int | None = None
