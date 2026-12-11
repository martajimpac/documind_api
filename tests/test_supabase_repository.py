"""Storage download answers (SPEC RF-06, CA-13)."""

from __future__ import annotations

import io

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
