"""Dense retrieval: Ollama embeddings and cosine similarity, cached per text.

The cache is in memory for one process (the profile store in Stage 3 persists fact
embeddings). Requirement texts are embedded with an instruction prefix, as the Qwen3
embedding model expects for queries; fact texts are embedded as they are.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol

from core.llm import LLMClient
from core.schemas import Fact

QUERY_INSTRUCTION = (
    "Instruct: Given a job requirement, find the CV line that shows the candidate has it\nQuery: "
)
EMBED_BATCH = 32


class VectorStore(Protocol):
    """Persistent vectors (the profile, Stage 3 item 8)."""

    def get_embeddings(self, model: str, texts: Sequence[str]) -> dict[str, list[float]]: ...

    def put_embeddings(self, model: str, vectors: dict[str, list[float]]) -> None: ...


class EmbeddingCache:
    """Text -> vector, filled through one LLM client in batches.

    With a `store`, vectors requested with `persist=True` (fact texts only, never job text,
    hard rule 6) are read from and written to it, keyed by embedding model and text hash.
    """

    def __init__(self, store: VectorStore | None = None, model: str = "") -> None:
        self._vectors: dict[str, list[float]] = {}
        self.requests = 0
        self.store = store
        self.model = model

    def __contains__(self, text: str) -> bool:
        return text in self._vectors

    async def get_many(
        self, llm: LLMClient, texts: Sequence[str], persist: bool = False
    ) -> list[list[float]]:
        model = self.model or getattr(llm, "embed_model", "")
        missing = list(dict.fromkeys(t for t in texts if t not in self._vectors))
        if persist and self.store is not None and missing:
            found = self.store.get_embeddings(model, missing)
            self._vectors.update(found)
            missing = [t for t in missing if t not in found]
        fresh: dict[str, list[float]] = {}
        for start in range(0, len(missing), EMBED_BATCH):
            batch = missing[start : start + EMBED_BATCH]
            vectors = await llm.embed(batch)
            self.requests += 1
            fresh.update(zip(batch, vectors, strict=True))
        self._vectors.update(fresh)
        if persist and self.store is not None and fresh:
            self.store.put_embeddings(model, fresh)
        return [self._vectors[t] for t in texts]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def query_text(requirement_text: str) -> str:
    return QUERY_INSTRUCTION + requirement_text


class DenseIndex:
    """Embeddings of a fixed set of facts; rank them against a requirement."""

    def __init__(self, facts: Sequence[Fact], cache: EmbeddingCache) -> None:
        self.facts = list(facts)
        self.cache = cache
        self._vectors: list[list[float]] = []

    async def build(self, llm: LLMClient) -> DenseIndex:
        self._vectors = await self.cache.get_many(llm, [f.text for f in self.facts], persist=True)
        return self

    async def scores(self, llm: LLMClient, requirement_text: str) -> dict[str, float]:
        (query,) = await self.cache.get_many(llm, [query_text(requirement_text)])
        return {f.id: cosine(query, v) for f, v in zip(self.facts, self._vectors, strict=True)}

    async def rank(self, llm: LLMClient, requirement_text: str) -> list[tuple[str, float]]:
        scores = await self.scores(llm, requirement_text)
        order = {f.id: i for i, f in enumerate(self.facts)}
        return sorted(scores.items(), key=lambda kv: (-kv[1], order[kv[0]]))
