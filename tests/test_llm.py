"""Groq client errors and the single short retry (SPEC RF-11, CA-24, CA-25)."""

import httpx
import pytest

from app.services.llm import GroqClient, LlmError, LlmRateLimited

MESSAGES = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]


def client_with(responses, api_key="key", reasoning_effort=None):
    requests: list[httpx.Request] = []
    sleeps: list[float] = []
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    http = httpx.Client(transport=httpx.MockTransport(handler))
    llm = GroqClient(api_key, "model-x", "https://api.example.com/openai/v1", 5.0, client=http, sleep=sleeps.append,
                     reasoning_effort=reasoning_effort)
    return llm, requests, sleeps


def ok(content="Hello [1]"):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_sends_the_model_messages_and_key_and_returns_the_text():
    llm, requests, _ = client_with([ok()])

    assert llm.complete(MESSAGES) == "Hello [1]"
    request = requests[0]
    assert request.url == "https://api.example.com/openai/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer key"
    body = request.read().decode()
    assert '"model":"model-x"' in body.replace(" ", "")
    assert '"temperature":0.1' in body.replace(" ", "")
    assert "reasoning_effort" not in body
    assert "include_reasoning" not in body


def test_reasoning_models_get_the_effort_and_hidden_reasoning():
    # Reasoning tokens count against max_tokens: with no limit on them the answer arrived empty (T-13).
    llm, requests, _ = client_with([ok()], reasoning_effort="low")

    llm.complete(MESSAGES)
    body = requests[0].read().decode().replace(" ", "")
    assert '"reasoning_effort":"low"' in body
    assert '"include_reasoning":false' in body
    assert '"max_tokens":1024' in body


def test_short_retry_after_waits_and_retries_once():
    llm, requests, sleeps = client_with([httpx.Response(429, headers={"retry-after": "2"}), ok()])

    assert llm.complete(MESSAGES) == "Hello [1]"
    assert sleeps == [2.0]
    assert len(requests) == 2


def test_a_second_429_is_reported_without_a_third_call():
    llm, requests, _ = client_with(
        [httpx.Response(429, headers={"retry-after": "1"}), httpx.Response(429, headers={"retry-after": "1"})]
    )

    with pytest.raises(LlmRateLimited):
        llm.complete(MESSAGES)
    assert len(requests) == 2


def test_long_or_missing_retry_after_is_not_retried():
    llm, requests, sleeps = client_with([httpx.Response(429, headers={"retry-after": "30"})])

    with pytest.raises(LlmRateLimited) as error:
        llm.complete(MESSAGES)
    assert error.value.retry_after == 30
    assert sleeps == [] and len(requests) == 1

    llm, requests, _ = client_with([httpx.Response(429)])
    with pytest.raises(LlmRateLimited):
        llm.complete(MESSAGES)
    assert len(requests) == 1


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500, text="boom"),
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(200, json={"choices": [{"message": {"content": "   "}}]}),
        httpx.Response(401, json={"error": "bad key"}),
        httpx.TimeoutException("slow"),
    ],
    ids=["500", "invalid-json", "no-choices", "empty", "401", "timeout"],
)
def test_other_failures_are_a_generic_llm_error(response):
    llm, _, _ = client_with([response])

    with pytest.raises(LlmError) as error:
        llm.complete(MESSAGES)
    assert "boom" not in str(error.value)


def test_missing_key_is_an_llm_error_without_a_request():
    llm, requests, _ = client_with([], api_key=None)

    with pytest.raises(LlmError):
        llm.complete(MESSAGES)
    assert requests == []
