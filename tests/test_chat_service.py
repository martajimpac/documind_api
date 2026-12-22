"""Chat orchestration with test doubles (SPEC RF-03..RF-13, CA-05, CA-11, CA-13, CA-20, CA-22, CA-23)."""

from __future__ import annotations

import threading

import numpy as np
import pytest

from app.repositories.supabase_repository import NotebookStatus, RetrievedChunk, StoredExchange
from app.services.chat_service import ChatService, NotebookNotFound, UserRateLimited
from app.services.llm import LlmError
from app.services.rate_limiter import RateLimiter

USER = "u1"
NOTEBOOK = "n1"
REQUEST = "r1"


def chunk(n, similarity=0.8, document_id="d1", page=None):
    return RetrievedChunk(n, document_id, "a.pdf", page or n, f"content {n}", similarity)


class FakeRepository:
    def __init__(self, status=NotebookStatus(1, 0, 0), chunks=None, ownership=True):
        self.status = status
        self.chunks = chunks if chunks is not None else [chunk(1), chunk(2, page=1)]
        self.ownership = ownership
        self.stored: dict[str, StoredExchange] = {}
        self.match_calls = []
        self.record_calls = 0

    def find_exchange(self, request_id, user_id):
        return self.stored.get(request_id)

    def get_chat_notebook_status(self, user_id, notebook_id):
        return self.status

    def match_chunks(self, user_id, notebook_id, embedding, limit):
        self.match_calls.append((user_id, notebook_id, embedding, limit))
        return self.chunks

    def record_exchange(self, request_id, user_id, notebook_id, question, kind, answer, citations, skipped):
        self.record_calls += 1
        if not self.ownership:
            return None
        self.stored.setdefault(request_id, StoredExchange(request_id, kind, answer, citations, skipped))
        return self.stored[request_id]


class FakeEmbedder:
    def __init__(self):
        self.texts = []

    def embed(self, texts):
        self.texts.append(texts)
        return np.ones((len(texts), 384), dtype=np.float32)


class FakeLlm:
    def __init__(self, reply="Answer [1]"):
        self.reply = reply
        self.calls = []

    def complete(self, messages):
        self.calls.append(messages)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def service(repository=None, llm=None, limit=100, min_similarity=0.25):
    repository = repository or FakeRepository()
    llm = llm or FakeLlm()
    embedder = FakeEmbedder()
    chat = ChatService(repository, embedder, llm, RateLimiter(limit), top_k=6, min_similarity=min_similarity)
    return chat, repository, llm, embedder


def ask(chat, request_id=REQUEST, question="What?"):
    return chat.ask(USER, NOTEBOOK, request_id, question)


def test_answer_with_citations_is_resolved_and_stored():
    chat, repository, llm, embedder = service(llm=FakeLlm("It is X [1][2]. Also [9]."))

    result = ask(chat)

    assert result.kind == "answer"
    assert [c.number for c in result.citations] == [1]
    assert result.citations[0].page == 1  # chunks 1 and 2 share file and page 1
    assert repository.match_calls[0][3] == 6
    assert embedder.texts == [["What?"]]
    assert repository.stored[REQUEST].kind == "answer"


def test_only_retrieved_fragments_and_untrusted_rules_go_to_the_model():
    chat, _, llm, _ = service()

    ask(chat)

    sent = llm.calls[0]
    assert "content 1" in sent[1]["content"] and "content 2" in sent[1]["content"]
    assert "<question>What?</question>" in sent[1]["content"]


def test_no_chunks_or_below_threshold_is_not_found_without_the_model():
    for chunks in ([], [chunk(1, similarity=0.1)]):
        chat, repository, llm, _ = service(repository=FakeRepository(status=NotebookStatus(2, 1, 0), chunks=chunks))

        result = ask(chat)

        assert result.kind == "not_found" and result.answer is None and result.citations == []
        assert result.skipped_sources == 1
        assert llm.calls == []
        assert repository.stored[REQUEST].kind == "not_found"


def test_model_not_found_token_becomes_not_found_without_citations():
    chat, _, _, _ = service(llm=FakeLlm("NOT_FOUND"))

    result = ask(chat)

    assert result.kind == "not_found" and result.citations == []


def test_no_ready_sources_explains_the_state_without_search_or_model_and_is_not_stored():
    chat, repository, llm, embedder = service(repository=FakeRepository(status=NotebookStatus(0, 2, 1)))

    result = ask(chat)

    assert (result.kind, result.in_progress, result.failed) == ("no_ready_sources", 2, 1)
    assert llm.calls == [] and embedder.texts == [] and repository.match_calls == []
    assert repository.record_calls == 0


def test_skipped_sources_counts_processing_and_failed_ones():
    chat, _, _, _ = service(repository=FakeRepository(status=NotebookStatus(1, 1, 0)))

    assert ask(chat).skipped_sources == 1


def test_unknown_or_foreign_notebook_raises_not_found_without_the_model():
    chat, _, llm, embedder = service(repository=FakeRepository(status=None))

    with pytest.raises(NotebookNotFound):
        ask(chat)
    assert llm.calls == [] and embedder.texts == []


def test_a_repeated_request_id_returns_the_stored_answer_without_search_model_or_limit():
    chat, repository, llm, _ = service(limit=1)
    first = ask(chat)

    second = ask(chat)
    third = ask(chat)

    assert second.answer == first.answer and third.answer == first.answer
    assert len(llm.calls) == 1 and len(repository.match_calls) == 1 and repository.record_calls == 1


def test_a_different_request_over_the_limit_is_rejected_before_embedding_or_model():
    chat, repository, llm, embedder = service(limit=1)
    ask(chat, "r1")

    with pytest.raises(UserRateLimited) as error:
        ask(chat, "r2")
    assert error.value.retry_after > 0
    assert len(llm.calls) == 1 and len(embedder.texts) == 1


def test_model_errors_are_raised_and_nothing_is_stored():
    chat, repository, _, _ = service(llm=FakeLlm(LlmError()))

    with pytest.raises(LlmError):
        ask(chat)
    assert repository.record_calls == 0


def test_concurrent_requests_with_the_same_id_call_the_model_once():
    chat, repository, llm, _ = service()
    results = []
    threads = [threading.Thread(target=lambda: results.append(ask(chat))) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(llm.calls) == 1 and len(results) == 4
    assert {r.answer for r in results} == {results[0].answer}


def test_losing_ownership_between_steps_is_not_found():
    chat, _, _, _ = service(repository=FakeRepository(ownership=False))

    with pytest.raises(NotebookNotFound):
        ask(chat)
