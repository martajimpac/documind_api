"""Chat endpoint (SPEC RF-02, RF-03, RF-12)."""

from __future__ import annotations

import math
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.dependencies.auth import current_user_id
from app.schemas.chat import ChatRequest, ChatResponse, CitationOut
from app.services.chat_service import ChatService, NotebookNotFound, UserRateLimited
from app.services.llm import LlmError, LlmRateLimited

router = APIRouter()


def get_chat_service(request: Request) -> ChatService:
    return request.app.state.chat


@router.post("/v1/notebooks/{notebook_id}/chat", response_model=ChatResponse)
def chat(
    notebook_id: UUID,
    body: ChatRequest,
    user_id: str = Depends(current_user_id),
    service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    try:
        result = service.ask(user_id, str(notebook_id), str(body.request_id), body.question)
    except NotebookNotFound:
        # Same answer for a missing notebook and another user's.
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="notebook_not_found") from None
    except UserRateLimited as e:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="user_rate_limited",
            headers={"Retry-After": str(max(1, math.ceil(e.retry_after)))},
        ) from None
    except LlmRateLimited:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="llm_rate_limited") from None
    except LlmError:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="llm_error") from None
    return ChatResponse(
        request_id=result.request_id,
        kind=result.kind,
        answer=result.answer,
        citations=[CitationOut(**vars(c)) for c in result.citations],
        skipped_sources=result.skipped_sources,
        in_progress=result.in_progress,
        failed=result.failed,
    )
