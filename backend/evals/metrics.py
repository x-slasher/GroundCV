"""Eval metrics with direction and tolerance, and the baseline comparison (PLAN 12.4).

A metric name may carry a suffix after "/" (for example `label_agreement/cv_layout_table`);
it then uses the base metric's definition. Timing metrics are informational only and never
fail a comparison (R48).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Direction = Literal["higher", "lower"]
ROOT = Path(__file__).resolve().parent.parent
BASELINE_PATH = ROOT / "evals" / "baseline.json"
# The non-tech eval set reuses the tech metric names, so it keeps its own baseline file.
NONTECH_BASELINE_PATH = ROOT / "evals" / "baseline_nontech.json"
REPORTS_DIR = ROOT / "evals" / "reports"


@dataclass(frozen=True)
class Metric:
    name: str
    direction: Direction
    tolerance: float
    gate: bool = True
    description: str = ""


METRICS = {
    m.name: m
    for m in (
        Metric(
            "label_agreement",
            "higher",
            0.02,
            True,
            "labelled requirements with the expected status",
        ),
        Metric(
            "recall_at_5", "higher", 0.02, True, "labelled evidence fact in the top 5 candidates"
        ),
        Metric("schema_errors", "lower", 0.0, True, "model replies that never matched the schema"),
        Metric("answer_mapping", "higher", 0.05, True, "bulk answers mapped to the right items"),
        Metric(
            "routing_accuracy",
            "higher",
            0.03,
            True,
            "routing eval cases with exactly the expected intents (Stage 8)",
        ),
        Metric(
            "answer_mapping_v2",
            "higher",
            0.03,
            True,
            "answer eval messages with every item's status and level right (Stage 8)",
        ),
        Metric("judge_calls", "lower", 0.0, False, "model judge calls over the eval set"),
        Metric(
            "unsupported_line_recall", "higher", 0.0, True, "unsupported lines the verifier rejects"
        ),
        Metric("false_reject_rate", "lower", 0.03, True, "supported lines the verifier rejects"),
        Metric(
            "lines_failing_final_verifier",
            "lower",
            0.0,
            True,
            "written lines that fail the final check",
        ),
        Metric("tailored_pairs", "higher", 0.0, False, "eval tailorings that produced a file"),
        Metric(
            "change_request_success",
            "higher",
            0.05,
            True,
            "change-request eval cases whose outcome matches exactly (Stage 10)",
        ),
        Metric(
            "agent_rule_violations",
            "lower",
            0.0,
            True,
            "change-request cases with any rule violation (Stage 10; must stay 0)",
        ),
        Metric(
            "mean_model_calls_per_request",
            "lower",
            0.0,
            False,
            "model calls per change request (Stage 10, informational)",
        ),
        Metric(
            "median_seconds_per_request",
            "lower",
            0.0,
            False,
            "median seconds per change request (Stage 10, informational)",
        ),
        Metric("grounding_llm_calls", "lower", 0.0, False, "model checks in the grounding eval"),
        Metric("median_seconds_per_line", "lower", 0.0, False, "median verification time per line"),
        Metric("median_seconds_per_jd", "lower", 0.0, False, "median analysis time per job post"),
        Metric(
            "median_prompt_eval_seconds", "lower", 0.0, False, "median prompt reading time per call"
        ),
    )
}


def metric_for(name: str) -> Metric:
    base = name.split("/", 1)[0]
    if base not in METRICS:
        raise KeyError(f"Unknown metric: {name}")
    return METRICS[base]


@dataclass
class Regression:
    name: str
    baseline: float
    current: float | None
    tolerance: float

    def __str__(self) -> str:
        now = "missing" if self.current is None else f"{self.current:.4g}"
        return (
            f"{self.name}: baseline {self.baseline:.4g}, now {now} (tolerance {self.tolerance:g})"
        )


def compare(
    baseline: Mapping[str, float],
    current: Mapping[str, float],
    scope: set[str] | None = None,
) -> list[Regression]:
    """Gate metrics that moved the wrong way by more than their tolerance (or disappeared).
    `scope` limits the check to these base metric names (one eval run measures only some)."""
    out: list[Regression] = []
    for name, base in sorted(baseline.items()):
        metric = metric_for(name)
        if not metric.gate or (scope is not None and metric.name not in scope):
            continue
        now = current.get(name)
        if now is None:
            out.append(Regression(name, base, None, metric.tolerance))
            continue
        worse = (base - now) if metric.direction == "higher" else (now - base)
        if worse > metric.tolerance + 1e-9:
            out.append(Regression(name, base, now, metric.tolerance))
    return out


def load_baseline(path: Path = BASELINE_PATH) -> dict[str, float] | None:
    if not path.is_file():
        return None
    return dict(json.loads(path.read_text(encoding="utf-8")).get("metrics", {}))
