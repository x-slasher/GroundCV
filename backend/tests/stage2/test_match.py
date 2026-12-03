"""S2-T07, S2-T08, S2-T09, S2-T17, S2-T18, S2-T19, S2-T21: matching and retrieval."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.config import Settings
from core.llm_fake import FakeLLM
from core.match import MatchConfig, match_requirements
from core.retrieval.bm25 import BM25Index
from core.retrieval.dense import DenseIndex, EmbeddingCache
from core.retrieval.fusion import rrf
from core.retrieval.rerank import OnnxReranker, decide, load_reranker, rerank_top
from tests.stage2.helpers import bank, fact, req


class ScriptedReranker:
    """Fake reranker: score per requirement text; records every call."""

    name = "scripted"

    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query, texts):
        self.calls.append((query, list(texts)))
        top = self.scores.get(query, 0.0)
        return [top] + [top / 2] * (len(texts) - 1)


def _all_missing(messages):
    content = messages[-1]["content"]
    ids = [
        line.split(" ", 1)[0]
        for line in content.split("<requirements>\n", 1)[1]
        .split("\n</requirements>", 1)[0]
        .splitlines()
    ]
    return {
        "results": [
            {"requirement_id": i, "status": "missing", "fact_ids": [], "note": ""} for i in ids
        ]
    }


async def test_s2_t07_synonym_match_without_judge() -> None:
    """S2-T07: "k8s" in the CV and "Kubernetes" in the JD match with zero judge calls."""
    facts = bank(
        fact("F001", "bullet", "Moved the billing service to k8s with zero downtime."),
        fact("F002", "skill", "Postgres"),
    )
    fake = FakeLLM()
    run = await match_requirements(
        [req("R1", "Kubernetes"), req("R2", "PostgreSQL")], facts, fake, MatchConfig(), Settings()
    )
    assert [m.status for m in run.matches] == ["matched", "matched"]
    assert run.matches[0].fact_ids == ["F001"] and run.matches[0].method == "synonym"
    assert run.matches[1].method == "exact"
    assert "k8s" in run.matches[0].evidence
    assert fake.calls_for("match_judge") == [] and run.judge_calls == 0


async def test_s2_t08_only_uncertain_band_is_judged_in_batches() -> None:
    """S2-T08: only requirements between rerank_low and rerank_high reach the judge, in
    batches of at most 8."""
    facts = bank(
        *[fact(f"F{i:03d}", "bullet", f"Worked on project number {i}.") for i in range(1, 13)]
    )
    reqs, scores = [], {}
    for i in range(1, 21):
        text = f"Quality number {i} for the role"
        reqs.append(req(f"R{i}", text, category="soft"))
        scores[text] = 0.9 if i <= 4 else (0.1 if i <= 8 else 0.5)  # 4 high, 4 low, 12 band
    fake = FakeLLM().respond("match_judge", _all_missing)
    reranker = ScriptedReranker(scores)
    config = MatchConfig(reranker=reranker, rerank_low=0.3, rerank_high=0.7)
    run = await match_requirements(reqs, facts, fake, config, Settings())
    assert run.judged_ids == [f"R{i}" for i in range(9, 21)]
    calls = fake.calls_for("match_judge")
    assert len(calls) == 2 and run.judge_calls == 2
    sent = []
    for call in calls:
        block = (
            call.messages[-1]["content"]
            .split("<requirements>\n", 1)[1]
            .split("\n</requirements>")[0]
        )
        ids = [line.split(" ", 1)[0] for line in block.splitlines()]
        assert len(ids) <= 8
        sent += ids
    assert sent == run.judged_ids
    assert [m.method for m in run.matches[:8]] == ["rerank"] * 8
    assert [m.status for m in run.matches[:8]] == ["matched"] * 4 + ["missing"] * 4


async def test_s2_t09_judge_without_valid_ids_becomes_missing() -> None:
    """S2-T09: a judge reply saying matched with no or invalid fact ids becomes missing."""
    facts = bank(
        fact("F001", "bullet", "Ran weekly planning with the team."),
        fact("F002", "bullet", "Presented results to the board."),
    )
    reqs = [
        req("R1", "Stakeholder updates", category="soft"),
        req("R2", "Team planning", category="soft"),
        req("R3", "Public speaking", category="soft"),
    ]
    fake = FakeLLM().queue(
        "match_judge",
        {
            "results": [
                {"requirement_id": "R1", "status": "matched", "fact_ids": [], "note": ""},
                {"requirement_id": "R2", "status": "partial", "fact_ids": ["F999"], "note": "x"},
                {"requirement_id": "R3", "status": "matched", "fact_ids": ["F002"], "note": ""},
            ]
        },
    )
    run = await match_requirements(reqs, facts, fake, MatchConfig(), Settings())
    assert [m.status for m in run.matches] == ["missing", "missing", "matched"]
    assert run.matches[0].fact_ids == [] and run.matches[1].fact_ids == []
    assert run.matches[2].fact_ids == ["F002"] and run.matches[2].evidence


async def test_s2_t17_bm25_ranks_rare_exact_term_first() -> None:
    """S2-T17: BM25 ranks the fact with the rare exact term ("Kafka") first even when its
    embedding similarity is low."""
    facts = [
        fact("F001", "bullet", "Built streaming services that process order events."),
        fact("F002", "bullet", "Published order events to Kafka for downstream billing."),
        fact("F003", "bullet", "Designed event driven services for order processing."),
    ]
    assert BM25Index(facts).rank("Kafka")[0][0] == "F002"

    fake = FakeLLM()
    # Embeddings put F002 last for the Kafka query.
    vectors = {"F001": [1.0, 0.0], "F002": [0.0, 1.0], "F003": [0.9, 0.1]}

    async def embed(texts):
        return [
            vectors[f.id] if (f := next((x for x in facts if x.text == t), None)) else [1.0, 0.0]
            for t in texts
        ]

    fake.embed = embed  # type: ignore[method-assign]
    dense = await DenseIndex(facts, EmbeddingCache()).build(fake)
    assert (await dense.rank(fake, "Kafka"))[-1][0] == "F002"


def test_s2_t18_rrf_fusion_order() -> None:
    """S2-T18: RRF with k = 60 gives the expected order for two known rankings."""
    fused = rrf([["A", "B", "C"], ["C", "A", "D"]], k=60)
    # A: 1/61 + 1/62; C: 1/63 + 1/61; B: 1/62; D: 1/63.
    assert [item for item, _ in fused] == ["A", "C", "B", "D"]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[1][1] == pytest.approx(1 / 63 + 1 / 61)


class FakeTokenizer:
    def enable_truncation(self, max_length):
        self.max_length = max_length

    def enable_padding(self):
        pass

    def encode_batch(self, pairs):
        return [
            SimpleNamespace(ids=[len(q), len(t)], attention_mask=[1, 1], type_ids=[0, 1])
            for q, t in pairs
        ]


class FakeSession:
    """Fake ONNX session: the logit is the document length minus 30 (longer = better)."""

    def __init__(self):
        self.batches: list[int] = []

    def get_inputs(self):
        return [SimpleNamespace(name="input_ids"), SimpleNamespace(name="attention_mask")]

    def run(self, outputs, feeds):
        assert outputs == ["logits"] and set(feeds) == {"input_ids", "attention_mask"}
        self.batches.append(len(feeds["input_ids"]))
        return [[[float(row[1] - 30)] for row in feeds["input_ids"]]]


async def test_s2_t19_reranker_top10_and_thresholds() -> None:
    """S2-T19: the reranker scores only the top 10 fused candidates; scores map to matched,
    missing or judge by the configured thresholds (fake ONNX session)."""
    session = FakeSession()
    reranker = OnnxReranker(session, FakeTokenizer(), name="fake")
    candidates = [(f"F{i:03d}", "x" * (20 + i)) for i in range(1, 16)]
    ranked = rerank_top(reranker, "query", candidates)
    assert len(ranked) == 10 and sum(session.batches) == 10
    assert ranked[0][0] == "F010"  # longest of the first ten
    assert 0.0 < ranked[-1][1] < ranked[0][1] < 1.0

    assert decide(0.71, 0.3, 0.7) == "matched"
    assert decide(0.29, 0.3, 0.7) == "missing"
    assert decide(0.5, 0.3, 0.7) == "judge"
    assert decide(0.7, 0.3, 0.7) == "judge" and decide(0.3, 0.3, 0.7) == "judge"

    facts = bank(
        *[fact(f"F{i:03d}", "bullet", f"Delivered piece of work number {i}.") for i in range(1, 16)]
    )
    scripted = ScriptedReranker({"Ownership": 0.5, "Calm under pressure": 0.95, "Patience": 0.05})
    fake = FakeLLM().respond("match_judge", _all_missing)
    reqs = [
        req("R1", "Ownership", category="soft"),
        req("R2", "Calm under pressure", category="soft"),
        req("R3", "Patience", category="soft"),
    ]
    run = await match_requirements(reqs, facts, fake, MatchConfig(reranker=scripted), Settings())
    assert all(len(texts) == 10 for _, texts in scripted.calls)
    assert [m.status for m in run.matches] == ["missing", "matched", "missing"]
    assert [m.method for m in run.matches] == ["judge", "rerank", "rerank"]
    assert run.judged_ids == ["R1"]


@pytest.mark.needs_models
@pytest.mark.parametrize("name", ["jina-reranker-v1-tiny-en", "bge-reranker-base"])
def test_s2_t21_real_reranker_offline(name, no_sockets) -> None:
    """S2-T21: the real reranker loads offline from GROUNDCV_HOME/models and scores a relevant
    pair above an unrelated pair."""
    reranker = load_reranker(name)
    relevant, unrelated = reranker.score(
        "Experience with Apache Kafka",
        ["Published order events to Kafka topics for billing.", "Baked bread for a local cafe."],
    )
    assert relevant > unrelated
    assert no_sockets.attempts == []
