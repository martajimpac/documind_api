"""Storage download answers (SPEC RF-06, CA-13)."""

from __future__ import annotations

import io
import json

import httpx
import pytest

from app.repositories.supabase_repository import SourceFileMissingError, SupabaseRepository

STORAGE_PATH = "u1/n1/d1.pdf"


def repository_answering(status_code: int, **response) -> tuple[SupabaseRepository, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status_code, **response)

    client = httpx.Client(base_url="https://example.supabase.co", transport=httpx.MockTransport(handler))
    return SupabaseRepository("https://example.supabase.co", "secret", client=client), requests


def test_downloads_the_pdf_from_the_documents_bucket():
    repository, requests = repository_answering(200, content=b"%PDF-1.4 data")
    target = io.BytesIO()

    repository.download_pdf(STORAGE_PATH, target)

    assert target.getvalue() == b"%PDF-1.4 data"
    assert requests[0].url.path == f"/storage/v1/object/documents/{STORAGE_PATH}"


@pytest.mark.parametrize(
    ("status_code", "body"),
    [
        (404, {"statusCode": "404", "error": "not_found", "message": "Object not found"}),
        (400, {"statusCode": "404", "error": "not_found", "message": "Object not found"}),
        (400, {"statusCode": 404, "error": "Not found", "message": "Object not found"}),
        (400, {"error": "not_found", "message": "Object not found"}),
    ],
    ids=["404", "400-with-404-body", "400-numeric-status", "400-not-found-error"],
)
def test_a_missing_object_is_a_file_error(status_code, body):
    repository, _ = repository_answering(status_code, json=body)

    with pytest.raises(SourceFileMissingError):
        repository.download_pdf(STORAGE_PATH, io.BytesIO())


@pytest.mark.parametrize(
    ("status_code", "response"),
    [
        (400, {"json": {"statusCode": "400", "error": "InvalidRequest"}}),
        (400, {"content": b"not json"}),
        (403, {"json": {"statusCode": "403", "error": "Unauthorized"}}),
        (500, {"content": b"boom"}),
    ],
    ids=["400-other", "400-not-json", "403", "500"],
)
def test_other_storage_errors_stay_temporary(status_code, response):
    repository, _ = repository_answering(status_code, **response)

    with pytest.raises(httpx.HTTPStatusError):
        repository.download_pdf(STORAGE_PATH, io.BytesIO())


# --- Chat functions (SPEC RF-03, RF-04, RF-10, RF-13) ---

from app.repositories.supabase_repository import NotebookStatus, RetrievedChunk, StoredExchange  # noqa: E402


def test_chat_status_passes_the_verified_user_and_maps_counts():
    repository, requests = repository_answering(200, json=[{"ready": 2, "in_progress": 1, "failed": 0}])

    status = repository.get_chat_notebook_status("u1", "n1")

    assert status == NotebookStatus(ready=2, in_progress=1, failed=0)
    assert requests[0].url.path == "/rest/v1/rpc/chat_notebook_status"
    assert json.loads(requests[0].content) == {"p_user_id": "u1", "p_notebook_id": "n1"}


def test_chat_status_is_none_when_the_notebook_is_not_the_users():
    repository, _ = repository_answering(200, json=[])

    assert repository.get_chat_notebook_status("u1", "n1") is None


def test_match_chunks_sends_the_vector_as_text_and_maps_rows():
    rows = [
        {"chunk_id": 7, "document_id": "d1", "file_name": "a.pdf", "page_number": 3, "content": "txt", "similarity": 0.8}
    ]
    repository, requests = repository_answering(200, json=rows)

    chunks = repository.match_chunks("u1", "n1", [0.5, 0.25], 6)

    assert chunks == [RetrievedChunk(7, "d1", "a.pdf", 3, "txt", 0.8)]
    assert json.loads(requests[0].content) == {
        "p_user_id": "u1", "p_notebook_id": "n1", "p_embedding": "[0.5,0.25]", "p_limit": 6,
    }
    assert requests[0].url.path == "/rest/v1/rpc/match_notebook_chunks"


def test_record_exchange_is_idempotent_by_id_and_maps_the_stored_row():
    row = {"id": "r1", "question": "q", "kind": "answer", "answer": "a [1]", "citations": [{"number": 1}], "skipped_sources": 1}
    repository, requests = repository_answering(200, json=[row])

    stored = repository.record_exchange("r1", "u1", "n1", "q", "answer", "a [1]", [{"number": 1}], 1)

    assert stored == StoredExchange("r1", "answer", "a [1]", [{"number": 1}], 1)
    assert json.loads(requests[0].content) == {
        "p_id": "r1", "p_user_id": "u1", "p_notebook_id": "n1", "p_question": "q", "p_kind": "answer",
        "p_answer": "a [1]", "p_citations": [{"number": 1}], "p_skipped_sources": 1,
    }


def test_record_and_find_exchange_return_none_without_a_row():
    repository, _ = repository_answering(200, json=[])

    assert repository.record_exchange("r1", "u1", "n1", "q", "not_found", None, [], 0) is None
    assert repository.find_exchange("r1", "u1") is None
