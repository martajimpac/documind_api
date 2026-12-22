"""Groq chat client (OpenAI-compatible API) behind an interface (SPEC RF-05, RF-11)."""

from __future__ import annotations

import logging
import time
from typing import Callable, Protocol

import httpx

logger = logging.getLogger("documind")

TIMEOUT_SECONDS = 30.0
TEMPERATURE = 0.1
# Reasoning models count their reasoning tokens here too.
MAX_TOKENS = 1024


class LlmError(Exception):
    """The model failed or answered nothing usable. Carries no internal details."""


class LlmRateLimited(Exception):
    def __init__(self, retry_after: float | None = None) -> None:
        super().__init__("llm_rate_limited")
        self.retry_after = retry_after


class LlmClient(Protocol):
    def complete(self, messages: list[dict[str, str]]) -> str: ...


def _retry_after(response: httpx.Response) -> float | None:
    try:
        return float(response.headers["retry-after"])
    except (KeyError, ValueError):
        return None


class GroqClient:
    def __init__(
        self,
        api_key: str | None,
        model: str,
        base_url: str,
        max_retry_wait_seconds: float,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        reasoning_effort: str | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._max_wait = max_retry_wait_seconds
        self._client = client or httpx.Client(timeout=TIMEOUT_SECONDS)
        self._sleep = sleep
        self._reasoning_effort = reasoning_effort

    def complete(self, messages: list[dict[str, str]]) -> str:
        if not self._api_key:
            logger.error("GROQ_API_KEY is not set")
            raise LlmError()
        try:
            response = self._post(messages)
            if response.status_code == 429:
                wait = _retry_after(response)
                if wait is None or wait > self._max_wait:
                    raise LlmRateLimited(wait)
                self._sleep(wait)
                response = self._post(messages)
                if response.status_code == 429:
                    raise LlmRateLimited(_retry_after(response))
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
        except LlmRateLimited:
            raise
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as e:
            # Only the exception type is logged: messages can carry request data.
            logger.warning("Model call failed: %s", type(e).__name__)
            raise LlmError() from None
        if not isinstance(content, str) or not content.strip():
            raise LlmError()
        return content.strip()

    def _post(self, messages: list[dict[str, str]]) -> httpx.Response:
        body: dict[str, object] = {
            "model": self._model,
            "messages": messages,
            "temperature": TEMPERATURE,
            "max_tokens": MAX_TOKENS,
        }
        if self._reasoning_effort:
            # The reasoning stays out of the reply: only the answer is shown and stored.
            body["reasoning_effort"] = self._reasoning_effort
            body["include_reasoning"] = False
        return self._client.post(self._url, headers={"Authorization": f"Bearer {self._api_key}"}, json=body)
