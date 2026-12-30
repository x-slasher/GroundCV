"""Edit planning (PLAN 5.2, 5.3, 6.4): bullet signals and the edit list.

r_b = max_i (w_i / 2) * sim(b, R_i), sim = embedding cosine clipped to 0..1 (R36).
e_b: the bullet is cited as evidence for a requirement. t_b: the bullet already uses the JD's
term for that requirement. tau_low is fixed at the configured 0.35 (R65).

| Action   | When                                                                 |
| Reorder  | always, within each role by r_b; skills lines: JD-matched items first |
| Rephrase | (1) e_b and not t_b: code swaps to the JD term (synonyms only)        |
|          | (2) an existing summary (model, rewrite.py) (3) approved corrections  |
| Insert   | approved additions, cloned from a sibling                            |
| Drop     | only over the page budget: r_b < tau_low, not e_b, role keeps >= 2,  |
|          | lowest r_b first (see `drop_candidates`)                             |

Never: reorder roles, new sections or headings, touching job titles, edits in locked regions.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field

from core.ingest.region_map import edit_mode, in_own_shape
from core.keys import skill_key
from core.llm import LLMClient
from core.retrieval.dense import EmbeddingCache, cosine, query_text
from core.schemas import EditOp, Fact, FactBank, Match, ProposedAddition, Region, Requirement
from core.synonyms import canonical, find_terms, is_known, variants
from core.writer.apply_edits import reorder_skill_line, split_skill_line

WEIGHT = {"must": 2, "nice": 1}
EDITABLE = ("body", "layout_table")


@dataclass
class BulletScore:
    fact_id: str
    address: str
    role_id: str | None
    r_b: float
    e_b: bool
    t_b: bool


@dataclass
class Plan:
    ops: list[EditOp] = field(default_factory=list)
    scores: dict[str, BulletScore] = field(default_factory=dict)
    swaps: int = 0
    notes: list[str] = field(default_factory=list)


def jd_term(requirement: Requirement) -> str | None:
    """The term as the JD writes it, if it names one known skill ("Kubernetes" in
    "Kubernetes in production")."""
    text = requirement.text
    terms = find_terms(text, in_list=True)
    if len(terms) != 1:
        return None
    name = next(iter(terms))
    for form in sorted(variants(name), key=len, reverse=True):
        match = re.search(rf"(?<![\w+#.]){re.escape(form)}(?![\w+#])", text, re.I)
        if match:
            return match.group(0)
    return None


def uses_term(text: str, term: str) -> bool:
    """The text uses the term itself (a plural counts: "REST APIs" uses "REST API")."""
    pattern = rf"(?<![\w+#.]){re.escape(term)}(?:e?s)?(?![\w+#])"
    return re.search(pattern, text, re.I) is not None


def _same_word(a: str, b: str) -> bool:
    """Singular and plural of the same term are not a swap ("API" / "APIs")."""
    x, y = a.lower(), b.lower()
    return x == y or x in (y + "s", y + "es") or y in (x + "s", x + "es")


def swap_to_jd_term(text: str, term: str) -> str | None:
    """Replace the first synonym of `term` in `text` with `term` itself; None if the text
    already uses the term or names it in no other way."""
    if uses_term(text, term):
        return None
    name = canonical(term)
    for form in sorted(variants(name), key=len, reverse=True):
        if _same_word(form, term):
            continue
        match = re.search(rf"(?<![\w+#.]){re.escape(form)}(?![\w+#])", text, re.I)
        same_size = len(match.group(0).split()) == len(term.split()) if match else False
        if match and same_size and not _same_word(match.group(0), term):
            # A swap renames the same thing ("k8s" -> "Kubernetes"); it never adds words.
            return text[: match.start()] + term + text[match.end() :]
    return None


async def score_bullets(
    bank: FactBank,
    requirements: Sequence[Requirement],
    matches: Sequence[Match],
    llm: LLMClient,
    cache: EmbeddingCache,
) -> dict[str, BulletScore]:
    bullets = [f for f in bank.by_kind("bullet") if f.address and f.source == "cv"]
    if not bullets or not requirements:
        return {}
    vectors = await cache.get_many(llm, [b.text for b in bullets], persist=True)
    queries = await cache.get_many(llm, [query_text(r.text) for r in requirements])
    cited = {fid for m in matches if m.status != "missing" for fid in m.fact_ids}
    by_req = {m.requirement_id: m for m in matches}
    out: dict[str, BulletScore] = {}
    for bullet, vector in zip(bullets, vectors, strict=True):
        r_b = max(
            (WEIGHT[r.type] / 2) * min(1.0, max(0.0, cosine(vector, q)))
            for r, q in zip(requirements, queries, strict=True)
        )
        t_b = False
        for r in requirements:
            m = by_req.get(r.id)
            if m and bullet.id in m.fact_ids:
                term = jd_term(r)
                t_b = t_b or bool(term and uses_term(bullet.text, term))
        out[bullet.id] = BulletScore(
            bullet.id, bullet.address, bullet.role_id, r_b, bullet.id in cited, t_b
        )  # type: ignore[arg-type]
    return out


def _region_ok(region: Region | None) -> bool:
    return region is not None and region.region in EDITABLE and not region.is_heading


def plan_edits(
    bank: FactBank,
    regions: Sequence[Region],
    requirements: Sequence[Requirement],
    matches: Sequence[Match],
    approved: Sequence[ProposedAddition],
    scores: dict[str, BulletScore],
    *,
    summary: tuple[Fact, str, list[str]] | None = None,
    protected: Collection[str] = (),
    frozen: Collection[str] = (),
) -> Plan:
    """The edit list without drops (drops come from the page budget loop)."""
    by_address = {r.address: r for r in regions}
    shapes = edit_mode(regions) == "shapes"  # lines at fixed places: never reordered
    plan = Plan(scores=scores)
    by_req = {m.requirement_id: m for m in matches}

    # Rephrase (1): synonym swaps on evidence bullets, in code.
    swapped: dict[str, str] = {}
    for requirement in requirements:
        match = by_req.get(requirement.id)
        term = jd_term(requirement)
        if not match or match.status == "missing" or not term:
            continue
        for fid in match.fact_ids:
            fact = bank.get(fid)
            if fact is None or fact.kind != "bullet" or not fact.address or fact.address in frozen:
                continue
            region = by_address.get(fact.address)
            if not _region_ok(region) and not (shapes and region and in_own_shape(region)):
                continue
            current = swapped.get(fact.address, region.text)  # type: ignore[union-attr]
            new = swap_to_jd_term(current, term)
            if new and new != current:
                swapped[fact.address] = new
    for address, new in swapped.items():
        plan.ops.append(
            EditOp(
                op="rephrase",
                address=address,
                expected_old_text=by_address[address].text,
                new_text=new,
                reason="synonym",
                fact_ids=[f.id for f in bank.facts if f.address == address],
            )
        )
        plan.swaps += 1

    # Rephrase (2): the existing summary (wording from the model, verified later).
    if summary is not None:
        fact, text, fact_ids = summary
        region = by_address.get(fact.address or "")
        if (
            region is not None
            and region.region in ("body", "layout_table", "text_box")
            and text != region.text
        ):
            plan.ops.append(
                EditOp(
                    op="rephrase",
                    address=region.address,
                    expected_old_text=region.text,
                    new_text=text,
                    reason="summary",
                    fact_ids=fact_ids,
                )
            )

    # Rephrase (3): approved corrections of printed dates or companies (R39, R52).
    for item in approved:
        if item.kind != "correction" or not item.target_address:
            continue
        region = by_address.get(item.target_address)
        if region is None or item.old_text not in region.text:
            plan.notes.append(f'I couldn\'t find "{item.old_text}" in your CV to change it.')
            continue
        plan.ops.append(
            EditOp(
                op="rephrase",
                address=region.address,
                expected_old_text=region.text,
                new_text=region.text.replace(item.old_text, item.text, 1),
                reason="correction",
                fact_ids=[item.fact_id or ""],
            )
        )

    # Inserts and skill-line items from approved additions.
    for item in approved:
        if item.kind in ("bullet", "project", "certification") and item.target_address:
            plan.ops.append(
                EditOp(
                    op="insert",
                    address=item.target_address,
                    after_address=item.target_address,
                    new_text=item.text,
                    answer_key=item.answer_key,
                    reason="answer",
                )
            )
        elif item.kind == "skill" and item.target_address:
            region = by_address.get(item.target_address)
            if region is not None:
                plan.ops.append(
                    EditOp(
                        op="add_skill",
                        address=region.address,
                        expected_old_text=region.text,
                        new_text=item.text,
                        answer_key=item.answer_key,
                        reason="skill",
                    )
                )

    # Reorder bullets within each role by r_b (roles keep their order).
    for role in bank.roles():
        bullets = [b for b in bank.bullets_for(role.id) if b.address and b.id in scores]
        if len(bullets) < 2 or not all(
            _region_ok(by_address.get(b.address or "")) for b in bullets
        ):
            continue
        order = sorted(bullets, key=lambda b: -scores[b.id].r_b)
        if [b.id for b in order] == [b.id for b in bullets]:
            continue
        # Move each bullet after the previous one, starting after the line before the first.
        first_index = next(i for i, r in enumerate(regions) if r.address == bullets[0].address)
        anchor = regions[first_index - 1].address if first_index > 0 else None
        if anchor is None:
            continue
        for bullet in order:
            plan.ops.append(
                EditOp(op="move", address=bullet.address, after_address=anchor, reason="reorder")
            )  # type: ignore[arg-type]
            anchor = bullet.address  # type: ignore[assignment]

    # Skills lines: JD-matched items first (no line that also gets new items).
    adding = {op.address for op in plan.ops if op.op == "add_skill"}
    wanted = [r.text for r in requirements if r.category == "skill"]
    keys = {skill_key(w): w for w in wanted}
    for address in dict.fromkeys(f.address for f in bank.by_kind("skill") if f.address):
        region = by_address.get(address)
        if region is None or address in adding or region.region == "locked" or region.is_heading:
            continue
        _, _, items = split_skill_line(region.text)
        first = [i for i in items if skill_key(i) in keys or (is_known(i) and skill_key(i) in keys)]
        new = reorder_skill_line(region.text, first)
        if len(items) > 1 and new != region.text:
            plan.ops.append(
                EditOp(
                    op="reorder_skills",
                    address=address,
                    expected_old_text=region.text,
                    new_text=new,
                    reason="reorder",
                )
            )
    return plan


def drop_candidates(
    bank: FactBank,
    regions: Sequence[Region],
    scores: dict[str, BulletScore],
    tau_low: float,
    *,
    protected: Collection[str] = (),
    dropped: Collection[str] = (),
) -> list[EditOp]:
    """Bullets that may be dropped, lowest r_b first: r_b < tau_low, not evidence, the role
    keeps at least 2 bullets, not protected. Never headers, dates or education."""
    by_address = {r.address: r for r in regions}
    remaining: dict[str | None, int] = {}
    for score in scores.values():
        if score.address not in dropped:
            remaining[score.role_id] = remaining.get(score.role_id, 0) + 1
    out = []
    for score in sorted(scores.values(), key=lambda s: s.r_b):
        region = by_address.get(score.address)
        if (
            score.address in dropped
            or score.address in protected
            or score.e_b
            or score.r_b >= tau_low
            or region is None
            or region.section != "experience"
            or not region.is_bullet
            or not _region_ok(region)
            or remaining.get(score.role_id, 0) <= 2
        ):
            continue
        remaining[score.role_id] -= 1
        out.append(EditOp(op="drop", address=score.address, reason="drop"))
    return out
