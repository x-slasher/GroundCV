"""BM25 over fact text with synonyms expanded (PLAN 12.2), using rank-bm25.

Each fact's tokens include one extra token per known term it mentions, so "k8s" in the CV
and "Kubernetes" in the JD share a token. Exact rare terms ("Kafka") get a high weight.
"""

from __future__ import annotations

from collections.abc import Sequence

from rank_bm25 import BM25Okapi

from core.schemas import Fact
from core.synonyms import expand_tokens


def fact_tokens(fact: Fact) -> list[str]:
    return expand_tokens(fact.text, in_list=fact.kind == "skill")


class BM25Index:
    def __init__(self, facts: Sequence[Fact]) -> None:
        self.facts = list(facts)
        corpus = [fact_tokens(f) or ["~empty"] for f in self.facts]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def scores(self, query: str) -> dict[str, float]:
        if self._bm25 is None:
            return {}
        q = expand_tokens(query, in_list=True)
        values = self._bm25.get_scores(q) if q else [0.0] * len(self.facts)
        return {f.id: float(s) for f, s in zip(self.facts, values, strict=True)}

    def rank(self, query: str) -> list[tuple[str, float]]:
        """Facts by BM25 score, highest first; ties keep fact order. Zero scores are kept
        at the end so every fact has a rank."""
        scores = self.scores(query)
        order = {f.id: i for i, f in enumerate(self.facts)}
        return sorted(scores.items(), key=lambda kv: (-kv[1], order[kv[0]]))
