"""Chat endpoint: session, errors and logs (SPEC RF-02, RF-03, RF-12, RF-17, CA-04, 05, 24, 25, 27, 29, 34)."""

from __future__ import annotations

import logging
import uuid

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routers import chat
from app.core.config import get_settings
from app.dependencies.auth import get_jwks_client
from app.repositories.supabase_repository import NotebookStatus, RetrievedChunk, StoredExchange
from app.services.chat_service import ChatService
from app.services.llm import LlmError, LlmRateLimited
from app.services.rate_limiter import RateLimiter
from tests.test_api import OTHER_KEY, SUPABASE_URL, USER_ID, FakeJwksClient, token

NOTEBOOK = "33333333-3333-3333-3333-333333333333"
SECRET_QUESTION = "what is the secret-question-text"
SECRET_CONTENT = "secret-fragment-text"
SECRET_ANSWER = "secret-answer-text"


class Repo:
    def __init__(self, status=NotebookStatus(1, 0, 0)):
        self.status = status
        self.calls = []
        self.stored = {}

    def find_exchange(self, request_id, user_id):
        self.calls.append("find")
        return self.stored.get(request_id)

    def get_chat_notebook_status(self, user_id, notebook_id):
        self.calls.append("status")
        return self.status

    def match_chunks(self, *args):
        self.calls.append("match")
        return [RetrievedChunk(1, "d1", "a.pdf", 4, SECRET_CONTENT, 0.9)]

    def record_exchange(self, request_id, user_id, notebook_id, question, kind, answer, citations, skipped):
        self.calls.append("record")
        self.stored.setdefault(request_id, StoredExchange(request_id, kind, answer, citations, skipped))
        return self.stored[request_id]


class Embedder:
    def embed(self, texts):
        import numpy as np

        return np.ones((len(texts), 384), dtype=np.float32)


class Llm:
    def __init__(self, reply=f"{SECRET_ANSWER} [1]"):
        self.reply = reply
        self.calls = 0

    def complete(self, messages):
        self.calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


@pytest.fixture
def make_client(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", SUPABASE_URL)
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "test-secret")
    get_settings.cache_clear()

    def build(repo=None, llm=None, limit=100):
        repo = repo or Repo()
        llm = llm or Llm()
        app = FastAPI()
        app.include_router(chat.router)
        app.state.chat = ChatService(repo, Embedder(), llm, RateLimiter(limit), top_k=6, min_similarity=0.25)
        app.dependency_overrides[get_jwks_client] = FakeJwksClient
        return TestClient(app), repo, llm

    yield build
    get_settings.cache_clear()


def post(client, body=None, notebook=NOTEBOOK, headers=None):
    body = body if body is not None else {"request_id": str(uuid.uuid4()), "question": SECRET_QUESTION}
    headers = headers if headers is not None else {"Authorization": f"Bearer {token()}"}
    return client.post(f"/v1/notebooks/{notebook}/chat", json=body, headers=headers)


def test_answer(make_client):
    client, repo, _ = make_client()
    request_id = str(uuid.uuid4())

    response = post(client, {"request_id": request_id, "question": "  hi  "})

    assert response.status_code == 200
    body = response.json()
    assert body["request_id"] == request_id
    assert body["kind"] == "answer"
    assert body["answer"] == f"{SECRET_ANSWER} [1]"
    assert body["citations"] == [
        {"number": 1, "document_id": "d1", "file_name": "a.pdf", "page": 4, "excerpt": SECRET_CONTENT}
    ]
    assert body["skipped_sources"] == 0


@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": f"Bearer {token(exp=1)}"}, {"Authorization": f"Bearer {token(key=OTHER_KEY)}"}],
    ids=["no-header", "expired", "other-key"],
)
def test_without_a_valid_session_nothing_is_called(make_client, headers):
    client, repo, llm = make_client()

    response = post(client, headers=headers)

    assert response.status_code == 401
    assert response.json()["detail"] == "invalid_session"
    assert repo.calls == [] and llm.calls == 0


def test_foreign_and_missing_notebooks_look_the_same(make_client):
    client, repo, llm = make_client(repo=Repo(status=None))

    response = post(client)

    assert response.status_code == 404
    assert response.json() == {"detail": "notebook_not_found"}
    assert llm.calls == 0


@pytest.mark.parametrize("question", ["", "   ", "x" * 1001])
def test_invalid_question_is_422(make_client, question):
    client, repo, _ = make_client()

    response = post(client, {"request_id": str(uuid.uuid4()), "question": question})

    assert response.status_code == 422
    assert repo.calls == []


def test_exactly_1000_characters_after_trimming_is_accepted(make_client):
    client, _, _ = make_client()

    assert post(client, {"request_id": str(uuid.uuid4()), "question": " " + "x" * 1000 + " "}).status_code == 200


def test_bad_request_id_and_notebook_id_are_422(make_client):
    client, _, _ = make_client()

    assert post(client, {"request_id": "nope", "question": "q"}).status_code == 422
    assert post(client, notebook="not-a-uuid").status_code == 422


def test_user_rate_limit_is_429_with_retry_after(make_client):
    client, _, llm = make_client(limit=1)
    assert post(client).status_code == 200

    response = post(client)

    assert response.status_code == 429
    assert response.json()["detail"] == "user_rate_limited"
    assert int(response.headers["retry-after"]) >= 1
    assert llm.calls == 1


def test_groq_rate_limit_is_429_llm_rate_limited(make_client):
    client, _, _ = make_client(llm=Llm(LlmRateLimited(30)))

    response = post(client)

    assert response.status_code == 429
    assert response.json()["detail"] == "llm_rate_limited"


def test_model_failure_is_502_without_details_or_citations(make_client):
    client, repo, _ = make_client(llm=Llm(LlmError()))

    response = post(client)

    assert response.status_code == 502
    assert response.json() == {"detail": "llm_error"}
    assert "record" not in repo.calls


def test_same_request_id_twice_is_one_save_and_one_model_call(make_client):
    client, repo, llm = make_client()
    body = {"request_id": str(uuid.uuid4()), "question": "q"}

    first = post(client, body)
    second = post(client, body)

    assert first.json() == second.json()
    assert llm.calls == 1 and repo.calls.count("record") == 1


def test_logs_never_contain_question_fragments_or_answer(make_client, caplog):
    client, _, _ = make_client()
    caplog.set_level(logging.DEBUG)

    post(client)

    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "documind" in {r.name for r in caplog.records}
    for secret in (SECRET_QUESTION, SECRET_CONTENT, SECRET_ANSWER):
        assert secret not in text
