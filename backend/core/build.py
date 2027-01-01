"""Build the tailored CV (PLAN 4.7, 5.3 to 5.4, 6.5 to 6.8).

1. Plan the edit list (core/plan_edits.py) and write the summary if the CV has one.
2. Verify every new or changed line (core/verify.py). A failing summary is regenerated once,
   then kept as it was; a failing insert is left out and reported; a failing swap is skipped.
3. Apply the edits to a copy of the cleaned baseline and validate the file.
4. Render with LibreOffice. Over the page budget: drop the lowest-relevance eligible bullet and
   render again, until it fits; with nothing left to drop, return `needs_user_choice` (keep the
   extra page, or remove one of the new lines).
5. Layout check (R16). On failure, retry once without moves and drops; if it still fails,
   leave out the edits on the affected pages and say so.

Verification, render checks and the page budget always run; there is no switch to skip them
(hard rule 12, S4-T23).
"""

from __future__ import annotations

import asyncio
import logging
import shutil
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Literal

from core import tracing
from core.config import Settings
from core.docx_package import DocxPackage
from core.gaps import confirmed_name
from core.ingest.region_map import RegionMap, build_region_map, edit_mode
from core.llm import LLMClient
from core.naming import output_paths
from core.plan_edits import Plan, drop_candidates, plan_edits, score_bullets
from core.render import Box, RenderError, layout_check, page_count, shape_check, to_pdf
from core.retrieval.dense import EmbeddingCache
from core.rewrite import rewrite_summary
from core.schemas import Answer, EditOp, FactBank, Match, ProposedAddition, Requirement
from core.synonyms import mentions
from core.verify import NLIModel, verify_line
from core.writer.apply_edits import ApplyResult, apply_edits
from core.writer.shapes import NO_ROOM
from core.writer.validate import validate_docx

log = logging.getLogger(__name__)

BuildStatus = Literal["ok", "needs_user_choice", "analysis_only", "failed"]


@dataclass
class ReviewLine:
    text: str
    sources: list[str]
    op: str
    reason: str


@dataclass
class BuildResult:
    status: BuildStatus
    docx: Path | None = None
    pdf: Path | None = None
    pages: int = 0
    base_pages: int = 0
    applied: list[EditOp] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # user-facing
    options: list[str] = field(default_factory=list)  # needs_user_choice: the new lines
    review: list[ReviewLine] = field(default_factory=list)


@dataclass
class BuildInput:
    baseline: Path  # cleaned base CV
    original_name: str
    bank: FactBank
    requirements: list[Requirement]
    matches: list[Match]
    approved: list[ProposedAddition]
    answers: list[Answer]
    company: str | None = None
    protected: Collection[str] = ()
    frozen: Collection[str] = ()
    keep_extra_page: bool = False
    remove_numbers: Collection[int] = ()  # approved items the user chose to remove
    want_pdf: bool = True
    drop: Collection[str] = ()  # bullets the user asked to drop (addresses)


def _sources_for(op: EditOp, data: BuildInput, rmap: RegionMap) -> tuple[list[str], str | None]:
    """The facts a new line must be supported by, and the answer level for inserts."""
    if op.reason in ("answer", "skill"):
        answer = next((a for a in data.answers if a.key == op.answer_key), None)
        if answer is None:
            return [], None
        anchor = data.bank.get(
            next(
                (i.role_id for i in data.approved if i.answer_key == op.answer_key and i.role_id),
                "",
            )
            or ""
        )
        sources = [
            answer.text,
            answer.what,
            answer.scale,
            answer.when,
            answer.where,
            confirmed_name(answer),
            # Skills told about in the same reply share one line ("Used X and Y for ...").
            *(
                confirmed_name(a)
                for a in data.answers
                if answer.text
                and a.key != answer.key
                and a.status == "yes"
                and (a.text, a.where, a.what) == (answer.text, answer.where, answer.what)
            ),
            anchor.text if anchor else "",
        ]
        return [s for s in sources if s], answer.level
    if op.reason == "correction":
        item = next(
            (i for i in data.approved if i.kind == "correction" and i.target_address == op.address),
            None,
        )
        return [rmap.get(op.address).text, item.text if item else ""], None
    texts = [f.text for fid in op.fact_ids if (f := data.bank.get(fid)) is not None]
    if op.reason == "synonym":
        texts += [r.text for r in data.requirements]
    return texts or [rmap.get(op.address).text], None


def said_yes_to(op: EditOp, answers: Sequence[Answer]) -> bool:
    """A skill on its own, which the user said yes to by name: nothing for a model to judge. A
    single word gave a different verdict from one run to the next. Not when the answer leaves open
    which of several tools it was, or when the text says more than the name."""
    answer = next((a for a in answers if a.key == op.answer_key), None)
    if op.op != "add_skill" or answer is None or answer.status != "yes" or answer.needs():
        return False
    if answer.named:
        return op.new_text in answer.named
    if answer.choices or answer.about:
        return False
    return mentions(answer.requirement_text, op.new_text, in_list=True)


@tracing.traced("verify")
async def verify_ops(
    ops: list[EditOp],
    data: BuildInput,
    rmap: RegionMap,
    llm: LLMClient,
    settings: Settings,
    nli: NLIModel | None,
) -> tuple[list[EditOp], list[str], list[ReviewLine]]:
    """Keep ops whose new text passes verification. Moves, drops and reorders change no
    wording and need no check."""
    kept, notes, review = [], [], []
    companies = [r.company for r in data.bank.roles() if r.company]
    for op in ops:
        if op.op in ("move", "drop", "reorder_skills"):
            kept.append(op)
            continue
        sources, level = _sources_for(op, data, rmap)
        line = op.new_text
        if said_yes_to(op, data.answers):
            op.verified = True
            kept.append(op)
            review.append(ReviewLine(line, sources, op.op, op.reason))
            continue
        verdict = await verify_line(
            line,
            sources,
            llm,
            nli=nli,
            nli_pass=settings.nli_pass,
            nli_fail=settings.nli_fail,
            companies=companies,
            level=level,
        )
        if verdict.ok:
            op.verified = True
            kept.append(op)
            review.append(ReviewLine(line, sources, op.op, op.reason))
            continue
        log.info("verification failed op=%s layer=%s", op.op, verdict.layer)
        if op.op in ("insert", "add_skill"):
            notes.append(f'I left out "{line}" because it says more than your answer supports.')
    return kept, notes, review


def _anchored_boxes(rmap: RegionMap, applied: Sequence[EditOp] = ()) -> list[Box]:
    """Page-anchored text boxes as boxes in points (first page only; good enough for CVs).
    A box holding an edited line (a skill added in a sidebar, R37) is checked by text, not
    pixels, so it is left out here."""
    edited = {o.address for o in applied}
    from core.ingest.ooxml import qn

    boxes = []
    for region in rmap.regions:
        if (
            region.region != "text_box"
            or not region.textbox
            or region.address != f"{region.textbox}/p[0]"
            or any(e.startswith(region.textbox + "/") for e in edited)
        ):
            continue
        p = rmap.resolve(region.textbox.rsplit("/txbx[", 1)[0])
        for anchor in p.iter(qn("wp:anchor")):
            h, v = anchor.find(qn("wp:positionH")), anchor.find(qn("wp:positionV"))
            extent = anchor.find(qn("wp:extent"))
            if h is None or v is None or extent is None or h.get("relativeFrom") != "page":
                continue
            try:
                x = int(h.findtext(qn("wp:posOffset")) or 0) / 12700
                y = int(v.findtext(qn("wp:posOffset")) or 0) / 12700
                boxes.append(
                    Box(0, x, y, int(extent.get("cx")) / 12700, int(extent.get("cy")) / 12700)
                )
            except (TypeError, ValueError):
                continue
    return boxes


async def build_cv(
    data: BuildInput,
    llm: LLMClient,
    settings: Settings,
    work_dir: Path,
    out_dir: Path,
    *,
    nli: NLIModel | None = None,
    cache: EmbeddingCache | None = None,
    today: date | None = None,
) -> BuildResult:
    cache = cache or EmbeddingCache()
    work_dir.mkdir(parents=True, exist_ok=True)  # noqa: ASYNC240
    rmap = build_region_map(DocxPackage.open(data.baseline, work_dir / "base"))
    if edit_mode(rmap.regions) == "none":
        return BuildResult(
            "analysis_only",
            notes=[
                "This CV's layout can't be edited safely (its lines are grouped or locked shapes), "
                "so I can't make a tailored file. Your score, gaps, cover letter and email "
                "still work."
            ],
        )

    font_note = await asyncio.to_thread(_font_note, data.baseline, work_dir)
    approved = [i for i in data.approved if i.number not in data.remove_numbers]
    data_used = BuildInput(**{**data.__dict__, "approved": approved})
    scores = await score_bullets(data.bank, data.requirements, data.matches, llm, cache)
    summary = await rewrite_summary(data.bank, data.requirements, llm)
    plan: Plan = plan_edits(
        data.bank,
        rmap.regions,
        data.requirements,
        data.matches,
        approved,
        scores,
        summary=summary,
        protected=data.protected,
        frozen=data.frozen,
    )
    bullets = {f.address for f in data.bank.by_kind("bullet") if f.address and f.source == "cv"}
    for address in data.drop:
        if address in bullets:  # never headers, dates or education
            plan.ops = [o for o in plan.ops if o.address != address or o.op == "insert"]
            plan.ops.append(EditOp(op="drop", address=address, reason="drop"))
    ops, notes, review = await verify_ops(plan.ops, data_used, rmap, llm, settings, nli)
    if (
        summary is not None
        and not any(o.reason == "summary" for o in ops)
        and any(o.reason == "summary" for o in plan.ops)
    ):
        retry = await rewrite_summary(
            data.bank, data.requirements, llm, problems="claims beyond the facts"
        )
        if retry is not None:
            again = plan_edits(
                data.bank,
                rmap.regions,
                data.requirements,
                data.matches,
                [],
                {},
                summary=retry,
                frozen=data.frozen,
            )
            extra, _, more = await verify_ops(
                [o for o in again.ops if o.reason == "summary"], data_used, rmap, llm, settings, nli
            )
            ops += extra
            review += more
    notes += plan.notes

    result = await _write_and_check(
        ops, data_used, rmap, scores, settings, work_dir, out_dir, today
    )
    result.notes = ([font_note] if font_note else []) + notes + result.notes
    result.review = review
    return result


def _font_note(baseline: Path, work_dir: Path) -> str:
    """The missing-font warning. Blocking (`fc-match` per font): run in a thread (R43)."""
    from core.fonts import font_warning, missing_fonts

    return font_warning(missing_fonts(DocxPackage.open(baseline, work_dir / "fonts")))


async def _render(docx: Path, folder: Path, settings: Settings) -> tuple[Path, int]:
    pdf = await to_pdf(docx, folder, settings)
    return pdf, page_count(pdf)


async def _write_and_check(
    ops: list[EditOp],
    data: BuildInput,
    rmap: RegionMap,
    scores: dict,
    settings: Settings,
    work_dir: Path,
    out_dir: Path,
    today: date | None,
) -> BuildResult:
    out_docx, out_pdf = output_paths(data.original_name, data.company, out_dir, today)
    try:
        base_pdf, base_pages = await _render(data.baseline, work_dir / "render_base", settings)
    except RenderError as exc:
        return BuildResult("failed", notes=[str(exc)])
    dropped: list[EditOp] = []
    attempt = 0
    current = list(ops)
    notes: list[str] = []
    while True:
        attempt += 1
        trial = work_dir / f"trial_{attempt}.docx"
        written = apply_edits(
            data.baseline, current + dropped, trial, work_dir / f"apply_{attempt}"
        )
        for op, why in written.skipped:
            if op.op in ("insert", "add_skill"):
                notes.append(f'I couldn\'t add "{op.new_text}" in this layout ({why}).')
            elif op.op == "drop" and written.shapes is not None:
                notes.append(f"I couldn't take out that bullet ({why}).")
        if any(why == NO_ROOM for _, why in written.skipped):
            notes.append("To make room, tell me which bullet to drop.")
        validate_docx(trial)
        pdf, pages = await _render(trial, work_dir / f"render_{attempt}", settings)
        if pages <= base_pages or data.keep_extra_page or written.shapes is not None:
            break
        candidates = drop_candidates(
            data.bank,
            rmap.regions,
            scores,
            settings.tau_low,
            protected=data.protected,
            dropped={d.address for d in dropped},
        )
        if not candidates:
            new_lines = [
                i for i in data.approved if i.kind in ("bullet", "project", "certification")
            ]
            return BuildResult(
                "needs_user_choice",
                pages=pages,
                base_pages=base_pages,
                notes=[
                    f"The tailored CV is {pages} pages; your original is {base_pages}. Keep "
                    "the extra page, or remove one of the new lines?"
                ],
                options=[f"{i.number}. {i.text}" for i in new_lines],
            )
        dropped.append(candidates[0])

    if written.shapes is not None:
        return await _deliver_shapes(
            current, written, trial, pdf, base_pdf, base_pages, notes, data, settings, work_dir,
            out_docx, out_pdf,
        )  # fmt: skip
    edited_addresses = {
        o.address for o in written.applied if o.op in ("rephrase", "add_skill", "reorder_skills")
    }
    report = await layout_check(
        base_pdf,
        pdf,
        unedited=[
            r.text
            for r in rmap.regions
            if r.text.strip()
            and r.address not in edited_addresses
            and r.address not in {o.address for o in written.applied}
        ],
        edited_texts=[
            rmap.get(o.address).text for o in written.applied if o.address in rmap._by_address
        ],
        boxes=_anchored_boxes(rmap, written.applied),
        work_dir=work_dir / f"layout_{attempt}",
    )
    if not report.ok and any(o.op in ("move", "drop") for o in written.applied):
        log.info(
            "layout check failed; retrying without moves and drops problems=%d",
            len(report.problems),
        )
        fewer = [o for o in current if o.op not in ("move", "drop")]
        retry = work_dir / "trial_fewer.docx"
        written = apply_edits(data.baseline, fewer, retry, work_dir / "apply_fewer")
        validate_docx(retry)
        pdf, pages = await _render(retry, work_dir / "render_fewer", settings)
        trial = retry
        report = await layout_check(
            base_pdf,
            pdf,
            unedited=[
                r.text
                for r in rmap.regions
                if r.text.strip() and r.address not in {o.address for o in written.applied}
            ],
            edited_texts=[rmap.get(o.address).text for o in written.applied],
            boxes=_anchored_boxes(rmap, written.applied),
            work_dir=work_dir / "layout_fewer",
        )
        notes.append("I kept your bullet order as it was so the layout stays the same.")
    if not report.ok:
        log.info("layout check still failing problems=%d", len(report.problems))
        return BuildResult(
            "failed",
            pages=pages,
            base_pages=base_pages,
            notes=[
                "The edits would change your CV's layout, so I kept it as it was: "
                + "; ".join(report.problems[:3])
                + "."
            ],
        )

    final_pdf = _copy_out(trial, pdf, out_docx, out_pdf if data.want_pdf else None)
    if dropped:
        notes.append(f"I removed {len(dropped)} less relevant bullet(s) to keep your page count.")
    return BuildResult("ok", out_docx, final_pdf, pages, base_pages, list(written.applied), notes)


def _copy_out(docx: Path, pdf: Path, out_docx: Path, out_pdf: Path | None) -> Path | None:
    out_docx.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(docx, out_docx)
    if out_pdf is not None:
        shutil.copyfile(pdf, out_pdf)
    return out_pdf


async def _deliver_shapes(
    ops: list[EditOp],
    written: ApplyResult,
    trial: Path,
    pdf: Path,
    base_pdf: Path,
    base_pages: int,
    notes: list[str],
    data: BuildInput,
    settings: Settings,
    work_dir: Path,
    out_docx: Path,
    out_pdf: Path,
) -> BuildResult:
    """The rendered check for a CV made of shapes (Stage 18). If it fails, the file is made again
    without the changes that move shapes."""
    assert written.shapes is not None
    report = await shape_check(base_pdf, pdf, written.shapes, work_dir / "shapes")
    moving = [o for o in written.applied if o.op in ("insert", "drop")]
    if not report.ok and moving:
        log.info("shape check failed; retrying in place problems=%d", len(report.problems))
        trial = work_dir / "trial_in_place.docx"
        fewer = [o for o in ops if o.op not in ("insert", "drop")]
        written = apply_edits(data.baseline, fewer, trial, work_dir / "apply_in_place")
        validate_docx(trial)
        pdf, _ = await _render(trial, work_dir / "render_in_place", settings)
        assert written.shapes is not None
        report = await shape_check(base_pdf, pdf, written.shapes, work_dir / "shapes_in_place")
        lines = ", ".join(f'"{o.new_text}"' for o in moving if o.op == "insert")
        if lines:
            notes.append(f"I couldn't add {lines}: it would change the look of your page.")
        if any(o.op == "drop" for o in moving):
            notes.append("I kept every bullet, because removing one would change your page.")
    if not report.ok:
        log.info("shape check still failing problems=%d", len(report.problems))
        note = "The edits would change your CV's layout, so I kept it as it was: "
        note += "; ".join(report.problems[:3]) + "."
        return BuildResult("failed", base_pages=base_pages, notes=[*notes, note])
    if any(o.op == "insert" for o in written.applied):
        notes.append(
            "Every line of your CV has a fixed place on the page, so I moved the lines below the "
            "new text down. Please look at the page once before you send it."
        )
    final_pdf = _copy_out(trial, pdf, out_docx, out_pdf if data.want_pdf else None)
    return BuildResult(
        "ok", out_docx, final_pdf, base_pages, base_pages, list(written.applied), notes
    )


def describe_changes(applied: Sequence[EditOp]) -> str:
    counts: dict[str, int] = {}
    for op in applied:
        counts[op.reason or op.op] = counts.get(op.reason or op.op, 0) + 1
    words = {
        "synonym": "term swaps",
        "reorder": "reorders",
        "drop": "drops",
        "answer": "new lines",
        "skill": "skills added",
        "summary": "summary rewrite",
        "correction": "corrections",
    }
    return ", ".join(f"{n} {words.get(k, k)}" for k, n in counts.items())
