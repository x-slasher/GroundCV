"""Run the Stage 2 evaluation and print agreement per job post and per CV, and timing.

    uv run python tests/eval/evaluate.py            # synthetic eval set (needs Ollama)
    uv run python tests/eval/evaluate.py --private  # the owner's own files (owner only)
    uv run python tests/eval/evaluate.py --nontech  # synthetic non-tech set (tests/eval/nontech)
    uv run python tests/eval/evaluate.py --described  # job posts that describe skills (Stage 13)

`--private` reads private/eval/: one CV (`cv.docx`), job posts in `jds/<name>.txt` and labels
in `labels/<name>__cv.yaml` (same format as tests/eval/labels). It prints numbers only, never
CV or job text (hard rule 7), and writes no report into the repo.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.analyze import load_configured_reranker  # noqa: E402
from core.config import get_settings  # noqa: E402
from core.llm import OllamaClient  # noqa: E402
from core.match import MatchConfig  # noqa: E402
from evals.metrics import REPORTS_DIR  # noqa: E402
from evals.runners import (  # noqa: E402
    DESCRIBED_CVS,
    DESCRIBED_DIR,
    EVAL_DIR,
    NONTECH_CVS,
    NONTECH_DIR,
    EvalReport,
    run_eval,
)

PRIVATE = ROOT.parent / "private" / "eval"


def print_report(report: EvalReport) -> None:
    by_jd: dict[str, list[int]] = {}
    for p in report.pairs:
        got = by_jd.setdefault(p.jd, [0, 0])
        got[0] += p.agreed
        got[1] += len(p.rows)
    print(f"Configuration: {report.config}")
    print("Agreement per job post:")
    for jd, (agreed, total) in sorted(by_jd.items()):
        print(f"  {jd:<24} {agreed:>3}/{total:<3} {agreed / total:6.1%}")
    print("Metrics:")
    for name, value in sorted(report.metrics.items()):
        print(f"  {name:<44} {value:.3f}")
    errors = [p for p in report.pairs if p.error]
    if errors:
        print(f"Pairs with errors: {len(errors)}")


async def main_async(args: argparse.Namespace) -> int:
    settings = get_settings()
    reranker = None if args.no_reranker else load_configured_reranker(settings)

    def make() -> MatchConfig:
        return MatchConfig.from_settings(settings, reranker)

    if args.private:
        cv = PRIVATE / "cv.docx"
        if not cv.is_file():
            print("private/eval/cv.docx is missing. See the docstring for the folder layout.")
            return 2
        kwargs = dict(labels_dir=PRIVATE / "labels", jds_dir=PRIVATE / "jds",
                      cv_paths={"cv": cv}, only_cvs=())  # fmt: skip
    elif args.nontech:
        kwargs = dict(labels_dir=NONTECH_DIR / "labels", jds_dir=NONTECH_DIR / "jds",
                      only_cvs=NONTECH_CVS)  # fmt: skip
    elif args.described:
        kwargs = dict(labels_dir=DESCRIBED_DIR / "labels", jds_dir=DESCRIBED_DIR / "jds",
                      only_cvs=DESCRIBED_CVS)  # fmt: skip
    else:
        kwargs = dict(labels_dir=EVAL_DIR / "labels", jds_dir=EVAL_DIR / "jds")
    from tests.fixtures.build_fixtures import OUT, build_all

    build_all(OUT)
    with tempfile.TemporaryDirectory(prefix="groundcv-eval-") as tmp:
        async with OllamaClient(settings) as llm:
            reports = await run_eval(
                llm, settings, {"configured": make}, fixtures_dir=OUT, work_dir=Path(tmp), **kwargs
            )
    report = reports["configured"]
    print_report(report)
    if not args.private:
        name = "latest.json"
        if args.nontech or args.described:
            name = "nontech_eval.json" if args.nontech else "described_eval.json"
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        (REPORTS_DIR / name).write_text(json.dumps(report.to_json(), indent=1) + "\n")
        print(f"Report written to {REPORTS_DIR / name}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", action="store_true", help="evaluate files in private/eval/")
    parser.add_argument("--no-reranker", action="store_true", help="judge every item instead")
    parser.add_argument("--nontech", action="store_true", help="the synthetic non-tech set")
    parser.add_argument("--described", action="store_true", help="the Stage 13 set")
    return asyncio.run(main_async(parser.parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
