"""The real models a service runs: Phase 2's embedder, Phase 4's reranker and its cost model.

Loaded offline. The weights must already be on disk (`python -m memret.serve
--download-models` fetches them once, the only time the service touches the
network unless a language model is switched on for extraction). With
HF_HUB_OFFLINE set before Hugging Face's libraries are imported, loading never
even checks the hub for a newer revision, so "nothing leaves the machine"
holds by construction, not by luck.

Loading warms each model with one call (the first call is always slow).
The reranker's cost model is what lets reranking stop in time for the latency
budget, and it is only true for the machine and the data it was fitted on, so
it is fitted at every start (calibrate), by the service, once the store is
open: on pairs made from the store's own chunks, with nothing else running.
The first load test fitted it while the store was opening on the other thread,
and the contended timings made every batch look too slow to fit the budget:
the service then reranked nothing.
"""

from __future__ import annotations

import os

import numpy as np

from .embed import BGE_SMALL, ModelSpec
from .rerank import MINILM_L6, SHIPPED as SHIPPED_RERANK, CostModel, RerankConfig, RerankerSpec, fit_cost_model

# Pairs shaped like a memory search's: a short question against chat turns and notes of varied length.
_WARM_QUERY = "what did we decide about the deployment and who is on call this week"
_WARM_DOCS = [" ".join(["the team agreed to move the release and keep the rollback plan ready"] * n) for n in
              (1, 2, 3, 4, 6, 8, 10, 12, 16, 20)]


class LocalModels:
    def __init__(self, spec: ModelSpec = BGE_SMALL, reranker: RerankerSpec | None = MINILM_L6,
                 rerank: RerankConfig = SHIPPED_RERANK, *, threads: int | None = None, offline: bool = True,
                 rerank_batch: int = 5):
        """rerank_batch: pairs per forward pass. The budget is checked before each batch, so with batches of
        5 out of 10 candidates a machine that can afford half reranks the top 5 instead of nothing."""
        self.spec, self.reranker_spec, self.rerank, self.threads, self.offline = spec, reranker, rerank, threads, offline
        self.rerank_batch = rerank_batch
        self.embedder = None
        self.encoder = None
        self.cost: CostModel | None = None

    def load(self) -> None:
        if self.offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            try:  # if the library was imported before this ran, its constant was already read
                import huggingface_hub.constants as hub
                hub.HF_HUB_OFFLINE = True
            except ImportError:
                pass
        from .embed import Embedder
        from .rerank import CrossEncoder
        self.embedder = Embedder(self.spec, threads=self.threads)
        self.embed(["warm up"])
        if self.reranker_spec is not None:
            self.encoder = CrossEncoder(self.reranker_spec, self.rerank.max_length, batch_size=self.rerank_batch)
            self.encoder.forward(self.encoder.tokenize([(_WARM_QUERY, d) for d in _WARM_DOCS[:self.rerank_batch]]))

    def calibrate(self, texts: list[str]) -> CostModel | None:
        """Fit the reranker's cost model on pairs of a typical question with these texts (the store's own chunks),
        timed on this machine. Call it with nothing else running. Fewer than two batches of texts: padded with
        built-in ones."""
        if self.encoder is None:
            return None
        texts = list(texts) + _WARM_DOCS[:max(0, 2 * self.rerank_batch - len(texts))]
        self.cost = fit_cost_model(self.encoder, [(_WARM_QUERY, t) for t in texts], margin_quantile=0.95)
        return self.cost

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.embedder.encode(list(texts))

    def embed_query(self, query: str) -> np.ndarray:
        return self.embedder.encode([self.embedder.query_text(query)])[0]


def download(spec: ModelSpec = BGE_SMALL, reranker: RerankerSpec | None = MINILM_L6) -> None:
    """Fetch the pinned revisions into the Hugging Face cache, once, so the service can load them offline.

    Only the files transformers loads: the model repositories also carry ONNX and OpenVINO exports, which
    took a full snapshot past 2 GB. These six come to about 220 MB for both models."""
    from huggingface_hub import snapshot_download
    snapshot_download(spec.name, revision=spec.revision, allow_patterns=MODEL_FILES)
    if reranker is not None:
        snapshot_download(reranker.name, revision=reranker.revision, allow_patterns=MODEL_FILES)


MODEL_FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
               "special_tokens_map.json", "vocab.txt"]
