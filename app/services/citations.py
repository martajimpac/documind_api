"""Citations are built from the retrieved chunks, never from the model's text (SPEC RF-07)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from app.repositories.supabase_repository import RetrievedChunk

# Also 【n】, which gpt-oss models write instead of [n].
_MARKER = re.compile(r"[\[【](\d+)[\]】]")


@dataclass(frozen=True)
class Citation:
    number: int
    document_id: str
    file_name: str
    page: int
    excerpt: str


def resolve_citations(text: str, chunks: Sequence[RetrievedChunk]) -> tuple[str, list[Citation]]:
    """Drops markers of fragments that do not exist, merges chunks of the same file and page,
    and renumbers the citations from 1 in order of appearance (the text is rewritten)."""
    numbers: dict[tuple[str, int], int] = {}
    citations: list[Citation] = []

    def replace(match: re.Match[str]) -> str:
        index = int(match.group(1))
        if not 1 <= index <= len(chunks):
            return ""
        chunk = chunks[index - 1]
        key = (chunk.document_id, chunk.page_number)
        if key not in numbers:
            numbers[key] = len(citations) + 1
            citations.append(
                Citation(numbers[key], chunk.document_id, chunk.file_name, chunk.page_number, chunk.content)
            )
        return f"[{numbers[key]}]"

    resolved = _MARKER.sub(replace, text)
    resolved = re.sub(r"(\[\d+\])(?:\s*\1)+", r"\1", resolved)  # [1][1] -> [1]
    resolved = re.sub(r"[ \t]{2,}", " ", resolved)
    resolved = re.sub(r"[ \t]+([.,;:!?])", r"\1", resolved)
    return resolved.strip(), citations
