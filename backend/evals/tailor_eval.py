"""S4-L01 (R26): tailor the 10 eval JDs against the fixture CVs with scripted answers, then
diff each output against its cleaned baseline. Every changed paragraph must correspond to a
verified, applied edit op; anything else is a writer bug. Each JD is paired with one eval CV
in turn (two JDs per CV).

Scripted answers: the first missing skill requirement is answered "yes, used it" at the CV's
first role; the second is answered "no".
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from core.additions import approve, propose
from core.analyze import load_configured_reranker
from core.build import BuildInput, build_cv
from core.config import Settings
from core.docx_package import DocxPackage
from core.gaps import apply_answers
from core.ingest.pipeline import ingest
from core.ingest.region_map import build_region_map
from core.llm import OllamaClient
from core.match import MatchConfig, match_requirements
from core.retrieval.dense import EmbeddingCache
from core.schemas import Answer
from core.tools import load_configured_nli
from core.verify import code_check
from core.writer.apply_edits import norm
from evals.runners import EVAL_CVS, EVAL_DIR, EVAL_TODAY, load_labels, prepare

log = logging.getLogger(__name__)


@dataclass
class TailorResult:
    pairs: list[dict] = field(default_factory=list)
    unexplained: list[str] = field(default_factory=list)  # "jd/cv: paragraph" (no CV text logged)
    over_budget: list[str] = field(default_factory=list)
    review: list[tuple[str, str, list[str]]] = field(default_factory=list)  # pair, line, sources
    metrics: dict[str, float] = field(default_factory=dict)

    def review_lines(self) -> list[str]:
        return [
            f"[{pair}] {line}\n    from: {' | '.join(sources)}"
            for pair, line, sources in self.review
        ]

    def to_json(self) -> dict:
        return {
            "pairs": self.pairs,
            "unexplained": self.unexplained,
            "over_budget": self.over_budget,
            "metrics": self.metrics,
            "review": [list(r) for r in self.review],
        }


def _texts(path: Path, work: Path) -> list[str]:
    rmap = build_region_map(DocxPackage.open(path, work))
    return [norm(r.text) for r in rmap.regions if r.text.strip()]


async def run_tailor_eval(
    settings: Settings,
    fixtures_dir: Path,
    work_dir: Path,
    today: date = EVAL_TODAY,
    only: set[str] | None = None,
) -> TailorResult:
    jds = sorted(p.stem for p in (EVAL_DIR / "jds").glob("*.txt"))
    plan = [(jd, EVAL_CVS[i % len(EVAL_CVS)]) for i, jd in enumerate(jds)]
    if only:
        plan = [(jd, cv) for jd, cv in plan if f"{jd}/{cv}" in only]
    labels = [s for s in load_labels(EVAL_DIR / "labels") if (s.jd, s.cv) in set(plan)]
    result = TailorResult()
    cache = EmbeddingCache()
    reranker = load_configured_reranker(settings)
    nli = load_configured_nli(settings)
    failing = 0
    async with OllamaClient(settings) as llm:
        prepared = await prepare(
            llm,
            settings,
            labels,
            jds_dir=EVAL_DIR / "jds",
            fixtures_dir=fixtures_dir,
            work_dir=work_dir / "prep",
            cache=cache,
            today=today,
        )
        for jd, cv in plan:
            tag = f"{jd}/{cv}"
            bank, requirements = prepared.banks[cv], prepared.requirements[jd]
            config = MatchConfig.from_settings(settings, reranker)
            config.today = today
            run = await match_requirements(requirements, bank, llm, config, settings, cache)
            missing = [
                r
                for r, m in zip(requirements, run.matches, strict=True)
                if m.status == "missing" and r.category == "skill"
            ]
            roles = bank.roles()
            answers: list[Answer] = []
            if missing and roles:
                where = roles[0].company or roles[0].title or roles[0].text
                answers.append(
                    Answer(
                        key=missing[0].key,
                        requirement_text=missing[0].text,
                        level="used",
                        where=where,
                        what="internal tools for the team",
                    )
                )
            if len(missing) > 1:
                answers.append(
                    Answer(key=missing[1].key, requirement_text=missing[1].text, status="no")
                )
            matches = apply_answers(requirements, run.matches, answers)
            baseline = ingest(fixtures_dir / f"{cv}.docx", work_dir / tag / "in", settings)
            proposal = await propose(answers, requirements, bank, baseline.region_map.regions, llm)
            approved = approve(proposal.items, "approve", answers).approved
            built = await build_cv(
                BuildInput(
                    baseline=baseline.baseline,
                    original_name=f"{cv}.docx",
                    bank=bank,
                    requirements=requirements,
                    matches=matches,
                    approved=approved,
                    answers=answers,
                    company=None,
                ),
                llm,
                settings,
                work_dir / tag / "build",
                work_dir / tag / "out",
                nli=nli,
                cache=cache,
                today=today,
            )
            entry = {
                "pair": tag,
                "status": built.status,
                "pages": built.pages,
                "base_pages": built.base_pages,
                "ops": dict(Counter(o.reason or o.op for o in built.applied)),
                "notes": built.notes,
            }
            result.pairs.append(entry)
            if built.status != "ok" or built.docx is None:
                if built.status == "needs_user_choice":
                    result.over_budget.append(tag)
                continue
            if built.pages > built.base_pages:
                result.over_budget.append(tag)
            before = _texts(baseline.baseline, work_dir / tag / "c1")
            after = _texts(built.docx, work_dir / tag / "c2")
            allowed = {
                norm(o.new_text)
                for o in built.applied
                if o.op in ("rephrase", "insert", "reorder_skills")
            }
            skill_items = {o.new_text for o in built.applied if o.op == "add_skill"}
            changed = list((Counter(after) - Counter(before)).elements())
            for text in changed:
                explained = text in allowed or any(item in text for item in skill_items)
                if not explained:
                    result.unexplained.append(f"{tag}: changed paragraph of {len(text)} chars")
            for line in built.review:
                result.review.append((tag, line.text, line.sources))
                if line.op == "insert" or line.reason in ("answer", "summary"):
                    level = (
                        next((a.level for a in answers if a.status == "yes"), None)
                        if line.reason == "answer"
                        else None
                    )
                    if code_check(line.text, line.sources, level=level):
                        failing += 1
    result.metrics["lines_failing_final_verifier"] = float(failing)
    result.metrics["tailored_pairs"] = float(len([p for p in result.pairs if p["status"] == "ok"]))
    return result
