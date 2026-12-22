"""Sliding-window limit of questions per user (SPEC DP-06c).

In memory: valid because Render Free runs one instance with one process. The counters are
lost on restart and would have to move to the database with several instances.
"""

from __future__ import annotations

import time
from collections import deque
from threading import Lock
from typing import Callable


class RateLimiter:
    def __init__(self, limit: int, window_seconds: float = 60.0, clock: Callable[[], float] = time.monotonic) -> None:
        self._limit = limit
        self._window = window_seconds
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = Lock()

    def acquire(self, user_id: str) -> float:
        """Returns 0.0 and counts the hit when allowed, else the seconds to wait (not counted)."""
        with self._lock:
            now = self._clock()
            hits = self._hits.setdefault(user_id, deque())
            while hits and now - hits[0] >= self._window:
                hits.popleft()
            if len(hits) < self._limit:
                hits.append(now)
                return 0.0
            return hits[0] + self._window - now
