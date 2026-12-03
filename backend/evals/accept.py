"""Accept eval results as the new baseline (PLAN 12.4). A reason is required and logged.

Usage: uv run python -m evals.accept --reason "why" [--report evals/reports/latest.json]
Metrics in the report replace the same metrics in the baseline; others are kept. The reason
and the new values are added to evals/baseline.json (history) and to
docs/PROGRESS.md under "Eval baseline updates".
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from evals.metrics import BASELINE_PATH, REPORTS_DIR, ROOT, metric_for

PROGRESS_PATH = ROOT.parent / "docs" / "PROGRESS.md"
SECTION = "## Eval baseline updates"


def add_to_section(text: str, line: str) -> str:
    """Append `line` at the end of the baseline section, creating the section if needed."""
    if SECTION not in text:
        return text.rstrip("\n") + f"\n\n{SECTION}\n\n{line}\n"
    start = text.index(SECTION)
    end = text.find("\n## ", start + len(SECTION))
    end = len(text) if end == -1 else end
    body = text[start:end].rstrip("\n")
    return text[:start] + body + "\n" + line + "\n" + text[end:]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reason", default="", help="why the baseline changes (required)")
    parser.add_argument("--report", type=Path, default=REPORTS_DIR / "latest.json")
    parser.add_argument("--baseline", type=Path, default=BASELINE_PATH)
    parser.add_argument("--progress", type=Path, default=PROGRESS_PATH)
    args = parser.parse_args(argv)
    reason = " ".join(args.reason.split())
    if not reason:
        print("Refused: give a reason with --reason. The baseline was not changed.")
        return 2
    if not args.report.is_file():
        print(f"Refused: no eval report at {args.report}. Run the evals first.")
        return 2
    metrics = json.loads(args.report.read_text(encoding="utf-8"))["metrics"]
    for name in metrics:
        metric_for(name)  # unknown metric names are an error
    history: list[dict] = []
    if args.baseline.is_file():
        old = json.loads(args.baseline.read_text(encoding="utf-8"))
        history = old.get("history", [])
        metrics = old.get("metrics", {}) | metrics  # later stages add metrics, keep the rest
    today = date.today().isoformat()
    history.append({"date": today, "reason": reason, "report": args.report.name})
    args.baseline.write_text(
        json.dumps({"metrics": metrics, "history": history}, indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    summary = ", ".join(f"{k} {v:.3g}" for k, v in sorted(metrics.items()) if "/" not in k)
    line = f"- {today}: {reason} ({summary})"
    args.progress.write_text(
        add_to_section(
            args.progress.read_text(encoding="utf-8") if args.progress.is_file() else "", line
        ),
        encoding="utf-8",
    )
    print(f"Baseline updated ({len(metrics)} metrics).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
