"""One inference at a time on the shared embedder (PLAN decision 12, CA-38)."""

import threading
import time

import numpy as np

from app.services.embedder import Embedder


class FakeTokenizer:
    def to_model_ids(self, texts):
        return [[0, 5, 2] for _ in texts]


class OverlapDetectingSession:
    def __init__(self) -> None:
        self.active = 0
        self.max_active = 0
        self._guard = threading.Lock()

    def run(self, _outputs, feeds):
        with self._guard:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(0.02)
        with self._guard:
            self.active -= 1
        rows, width = feeds["input_ids"].shape
        return [np.ones((rows, width, 384), dtype=np.float32)]


def test_concurrent_embeds_never_overlap_and_keep_384_dimensions():
    embedder = Embedder.__new__(Embedder)  # no ONNX model needed
    embedder._trim = lambda: None
    embedder.tokenizer = FakeTokenizer()
    embedder._session = OverlapDetectingSession()
    embedder._needs_token_types = False
    import threading as t
    embedder._lock = t.Lock()
    results = []

    threads = [threading.Thread(target=lambda: results.append(embedder.embed(["a"]))) for _ in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert embedder._session.max_active == 1
    assert all(r.shape == (1, 384) for r in results) and len(results) == 5
