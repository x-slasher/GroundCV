"""Results view (PLAN 4.4): what the user sees first, all items numbered in one sequence.

Order: matched, partial, missing (must-haves first in each group), then the other
requirements (years, degree, location, language) that are not counted yet, with the question
which of them to count (per item, R53), then personal qualities, which are not scored and not
asked about (Stage 13). Then questions about unclear CV details, notes, and
an invitation to answer the gaps.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence

from core.qualities import is_quality
from core.schemas import (
    FactBank,
    Match,
    Requirement,
    ResultItem,
    ResultsView,
    ScoreResult,
)
from core.score import is_counted
from core.skill_signs import areas_asked

GROUP_TITLES = {"matched": "Matched", "partial": "Partial", "missing": "Missing"}
QUALITIES_NOTE = "A CV can't show these, so they don't change your score."
STATUS_WORDS = {
    "matched": "found in your CV",
    "partial": "partly in your CV",
    "missing": "not found in your CV",
}


def _numbers(numbers: Sequence[int]) -> str:
    if not numbers:
        return ""
    if list(numbers) == list(range(numbers[0], numbers[-1] + 1)) and len(numbers) > 2:
        return f"{numbers[0]} to {numbers[-1]}"
    if len(numbers) == 1:
        return str(numbers[0])
    return ", ".join(str(n) for n in numbers[:-1]) + f" and {numbers[-1]}"


_LED = re.compile(r"^(?:led|managed|headed)\b", re.I)
LED_WORDS = 9


def _led(bank: FactBank) -> tuple[str, str]:
    """The first CV line that starts with "Led", cut at its first comma, and its company: the
    line a question about leading people should name."""
    for fact in bank.facts:
        if fact.kind == "bullet" and fact.source != "user_answer" and _LED.match(fact.text):
            role = bank.get(fact.role_id) if fact.role_id else None
            words = fact.text.split(",")[0].rstrip(" .").split()
            line = " ".join(words[:LED_WORDS]) + ("..." if len(words) > LED_WORDS else "")
            return line, (role.company or "") if role else ""
    return "", ""


def _asks_leading(requirement: Requirement) -> bool:
    return any(a.name == "leadership" for a in areas_asked(requirement.text))


def build_view(
    requirements: Sequence[Requirement],
    matches: Sequence[Match],
    score: ScoreResult,
    bank: FactBank,
    *,
    count_other: Mapping[str, bool] | None = None,
    count_ids: Collection[str] | None = None,
    notes: Sequence[str] = (),
    numbers: Mapping[str, int] | None = None,
) -> ResultsView:
    """`numbers` keeps the item numbers shown earlier in the session (requirement id ->
    number), so "answer 9" means the same item after a rescore."""
    by_id = {m.requirement_id: m for m in matches}
    must_first = sorted(requirements, key=lambda r: (r.type != "must",))
    groups: dict[str, list[Requirement]] = {"matched": [], "partial": [], "missing": []}
    other: list[Requirement] = []
    qualities: list[Requirement] = []
    for requirement in must_first:
        if is_quality(requirement):
            qualities.append(requirement)
            continue
        if not is_counted(requirement, count_other, count_ids):
            other.append(requirement)
            continue
        status = by_id[requirement.id].status if requirement.id in by_id else "missing"
        groups[status].append(requirement)

    led_line, led_where = _led(bank)
    items: list[ResultItem] = []
    for group, members in (*groups.items(), ("other", other), ("quality", qualities)):
        if numbers:
            members = sorted(members, key=lambda r: numbers.get(r.id, 10**6))
        for requirement in members:
            match = by_id.get(requirement.id)
            number = numbers.get(requirement.id) if numbers else None
            items.append(
                ResultItem(
                    number=number if number is not None else len(items) + 1,
                    group=group,  # type: ignore[arg-type]
                    requirement_id=requirement.id,
                    text=requirement.text,
                    type=requirement.type,
                    category=requirement.category,
                    status=match.status if match else "missing",
                    evidence=match.evidence if match else "",
                    note=match.note if match else "",
                    listed=requirement.listed,
                    duty=requirement.duty,
                    absent=[
                        n for n in requirement.listed if n not in (match.shown if match else [])
                    ]
                    if group in ("partial", "missing")
                    else [],
                    led_line=led_line if _asks_leading(requirement) else "",
                    led_where=led_where if _asks_leading(requirement) else "",
                )
            )

    view = ResultsView(score=score.score, reason=score.reason, items=items, notes=list(notes))
    other_numbers = sorted(i.number for i in view.group("other"))
    if other_numbers:
        view.other_question = (
            f"The job also lists {_numbers(other_numbers)}. Should I count any of them in "
            'your score? You can say "count all" or name the ones to count.'
        )
    view.questions = [u.question for u in bank.uncertain]
    gaps = sorted(i.number for i in items if i.group in ("partial", "missing"))
    if gaps:
        view.closing = (
            f"Answer any of {_numbers(gaps)} in your own words, in any order. Say no for the "
            "ones you don't have."
        )
    return view


def render(view: ResultsView) -> str:
    """The results message as plain text."""
    lines: list[str] = []
    if view.score is None:
        lines.append(f"I couldn't score this job. {view.reason}".strip())
    else:
        lines.append(f"Your match is {view.score:g}/10: {view.reason}".rstrip(": "))
    for group, title in GROUP_TITLES.items():
        members = view.group(group)
        if not members:
            continue
        lines.append("")
        lines.append(f"{title} ({len(members)}):")
        for item in members:
            line = f"  {item.number}. {item.text}"
            if group != "missing" and item.evidence:
                line += f' ("{item.evidence}")'
            if group != "matched" and item.note:
                line += f": {item.note}"
            if group == "missing" and item.type == "must":
                line += " (must-have)"
            lines.append(line)
    others = view.group("other")
    if others:
        lines.append("")
        lines.append("Other requirements:")
        for item in others:
            quote = f'"{item.evidence}"' if item.evidence else STATUS_WORDS[item.status]
            detail = item.note or quote
            lines.append(f"  {item.number}. {item.text} ({detail})")
        if view.other_question:
            lines.append(view.other_question)
    qualities = view.group("quality")
    if qualities:
        lines.append("")
        lines.append(f"Personal qualities ({len(qualities)}): {QUALITIES_NOTE}")
        lines += [f"  {item.number}. {item.text}" for item in qualities]
    if view.questions:
        lines.append("")
        lines.extend(view.questions)
    if view.notes:
        lines.append("")
        lines.extend(view.notes)
    if view.closing:
        lines.append("")
        lines.append(view.closing)
    return "\n".join(lines)
