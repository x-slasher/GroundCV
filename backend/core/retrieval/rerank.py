"""Cross-encoder reranker on ONNX Runtime (PLAN 12.2).

Scores (requirement, fact) pairs on a 0 to 1 scale (sigmoid of the model's logit). Only the
top 10 fused candidates are scored. Models load offline from GROUNDCV_HOME/models through
core/models/loader.py; the chosen model is set in config (`reranker`).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from typing import Any, Literal, Protocol

from core import tracing

log = logging.getLogger(__name__)

TOP_N = 10
MAX_LENGTH = 512
BATCH = 16
Decision = Literal["matched", "missing", "judge"]


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """One 0..1 relevance score per text."""
        ...


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


class OnnxReranker:
    def __init__(self, session: Any, tokenizer: Any, name: str = "reranker") -> None:
        self.session = session
        self.tokenizer = tokenizer
        self.name = name
        self.input_names = {i.name for i in session.get_inputs()}
        tokenizer.enable_truncation(max_length=MAX_LENGTH)
        tokenizer.enable_padding()

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        import numpy as np

        out: list[float] = []
        for start in range(0, len(texts), BATCH):
            batch = list(texts[start : start + BATCH])
            encodings = self.tokenizer.encode_batch([(query, t) for t in batch])
            feeds = {
                "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
            }
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = np.array([e.type_ids for e in encodings], dtype=np.int64)
            (logits,) = self.session.run(["logits"], feeds)
            out += [sigmoid(float(row[0])) for row in logits]
        return out


def load_reranker(name: str) -> OnnxReranker:
    """Load a registered reranker offline. Raises ModelMissing if it is not installed."""
    from core.models.loader import load_onnx_session, load_tokenizer

    return OnnxReranker(load_onnx_session(name), load_tokenizer(name), name=name)


@tracing.traced("retrieval.rerank")
def rerank_top(
    reranker: Reranker,
    query: str,
    candidates: Sequence[tuple[str, str]],
    top_n: int = TOP_N,
) -> list[tuple[str, float]]:
    """Score only the first `top_n` (id, text) candidates; return them best first."""
    head = list(candidates[:top_n])
    if not head:
        return []
    scores = reranker.score(query, [text for _, text in head])
    order = {fid: i for i, (fid, _) in enumerate(head)}
    ranked = [(fid, s) for (fid, _), s in zip(head, scores, strict=True)]
    return sorted(ranked, key=lambda kv: (-kv[1], order[kv[0]]))


def decide(score: float, low: float, high: float) -> Decision:
    """Above `high` matched, below `low` missing, otherwise the model judges."""
    if score > high:
        return "matched"
    if score < low:
        return "missing"
    return "judge"
