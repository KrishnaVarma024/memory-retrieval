"""Stand-ins for the models, shared by the service, MCP and deletion tests: fast, deterministic, no downloads."""

import hashlib
import threading
import time

import numpy as np

from memret.embed import ModelSpec

MODEL = ModelSpec("test/model", "1", 8)


def embed(texts, dim=MODEL.dim):
    rows = [np.random.default_rng(int(hashlib.sha256(t.encode()).hexdigest()[:8], 16)).standard_normal(dim)
            for t in texts]
    out = np.vstack(rows) if rows else np.empty((0, dim))
    return (out / np.linalg.norm(out, axis=1, keepdims=True)).astype(np.float32) if rows else out.astype(np.float32)


class FakeEncoder:
    """A reranker that scores a passage by how many query words it contains. Can be told to fail."""

    batch_size = 4

    def __init__(self, fail=False):
        self.fail, self.threads = fail, set()

    def tokenize(self, pairs):
        return {"input_ids": np.ones((len(pairs), 16), dtype=np.int64), "pairs": list(pairs)}

    def forward(self, encoded):
        self.threads.add(threading.current_thread().name)
        if self.fail:
            raise RuntimeError("out of memory")
        return np.array([float(sum(w in d.lower() for w in q.lower().split())) for q, d in encoded["pairs"]],
                        dtype=np.float32)


class FakeModels:
    """The service's Models: records which thread ran what, and can be slowed down, held back or broken."""

    def __init__(self, *, spec=MODEL, encoder=None, cost=None, gate: threading.Event | None = None,
                 delay: float = 0.0, fail: bool = False):
        self.spec, self.encoder, self.cost, self.gate = spec, encoder, cost, gate
        self.delay, self.fail = delay, fail
        self.threads: set[str] = set()
        self.calls = 0

    def load(self):
        self.threads.add(threading.current_thread().name)
        if self.gate is not None and not self.gate.wait(10):
            raise TimeoutError("the test never let the models load")

    def embed(self, texts):
        self.threads.add(threading.current_thread().name)
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        if self.fail:
            raise MemoryError("model not loaded")
        return embed(list(texts), self.spec.dim)

    def embed_query(self, query):
        return self.embed([query])[0]


def wait_ready(client, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get("/health")
        if r.status_code == 200:
            return r.json()
        time.sleep(0.02)
    raise AssertionError(f"not ready after {timeout}s: {r.json()}")
