"""Per-user question limit (SPEC DP-06c)."""

from app.services.rate_limiter import RateLimiter


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_allows_up_to_the_limit_then_reports_the_wait():
    clock = Clock()
    limiter = RateLimiter(limit=3, window_seconds=60, clock=clock)

    assert [limiter.acquire("u1") for _ in range(3)] == [0.0, 0.0, 0.0]
    clock.now += 20
    assert limiter.acquire("u1") == 40.0


def test_the_window_slides_and_users_are_independent():
    clock = Clock()
    limiter = RateLimiter(limit=1, window_seconds=60, clock=clock)

    assert limiter.acquire("u1") == 0.0
    assert limiter.acquire("u2") == 0.0
    assert limiter.acquire("u1") > 0
    clock.now += 61
    assert limiter.acquire("u1") == 0.0


def test_a_rejected_attempt_does_not_extend_the_wait():
    clock = Clock()
    limiter = RateLimiter(limit=1, window_seconds=60, clock=clock)
    limiter.acquire("u1")
    clock.now += 10
    limiter.acquire("u1")
    clock.now += 50

    assert limiter.acquire("u1") == 0.0
