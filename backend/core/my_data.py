"""What GroundCV has stored about the user, in plain groups for the "My data" screen
(Stage 12, PLAN 3.1 to 3.3). Read only. Ids, paragraph addresses and paths are left out."""

from __future__ import annotations

from pydantic import BaseModel, Field

from core.schemas import Answer, Fact, FactBank
from core.store.profile import Profile

GROUPS = (
    ("contact", "Contact details"),
    ("summary", "Summary"),
    ("role", "Work experience"),
    ("project", "Projects"),
    ("skill", "Skills"),
    ("education", "Education"),
    ("certification", "Certifications"),
)
OTHER = "Other lines"
LEVELS = {
    "familiar": "Familiar with it",
    "used": "Used it",
    "production": "Used it in production",
    "led": "Led work with it",
}


class Entry(BaseModel):
    text: str
    lines: list[str] = Field(default_factory=list)  # the lines under a role or project


class Group(BaseModel):
    title: str
    entries: list[Entry]


class AnswerView(BaseModel):
    key: str  # sent back to forget this answer
    name: str
    status: str  # yes, no or skipped
    detail: str = ""
    words: str = ""  # what the user wrote


class ScoreChoice(BaseModel):
    name: str
    counted: bool


class MyData(BaseModel):
    empty: bool
    cv_name: str = ""
    groups: list[Group] = Field(default_factory=list)
    answers: list[AnswerView] = Field(default_factory=list)
    score_choices: list[ScoreChoice] = Field(default_factory=list)


def my_data(profile: Profile) -> MyData:
    bank = profile.load_fact_bank() or FactBank()
    answers = profile.answers()
    keys = {a.key for a in answers}
    # A "yes" answer is also kept as a fact; it is listed once, under the answers.
    facts = [f for f in bank.facts if not (f.source == "user_answer" and f.answer_key in keys)]
    groups = _groups(facts)
    choices = [ScoreChoice(name=n, counted=c) for n, c in sorted(profile.count_other().items())]
    cv_name = str(profile.get_setting("cv_name", "") or "")
    return MyData(
        empty=not (groups or answers or choices or cv_name or profile.load_base_cv()),
        cv_name=cv_name,
        groups=groups,
        answers=[_answer(a) for a in answers],
        score_choices=choices,
    )


def _groups(facts: list[Fact]) -> list[Group]:
    titles = dict(GROUPS)
    parents = {f.id for f in facts if f.kind != "bullet"}
    entries: dict[str, list[Entry]] = {title: [] for title in (*titles.values(), OTHER)}
    for fact in facts:
        if fact.kind == "bullet" and fact.role_id in parents:
            continue  # shown under its role or project
        lines = [f.text for f in facts if f.kind == "bullet" and f.role_id == fact.id]
        entries[titles.get(fact.kind, OTHER)].append(Entry(text=_text(fact), lines=lines))
    return [Group(title=title, entries=found) for title, found in entries.items() if found]


def _text(fact: Fact) -> str:
    if fact.kind == "role" and fact.title:
        dates = " to ".join(d for d in (fact.start, fact.end) if d)
        name = fact.title + (f" at {fact.company}" if fact.company else "")
        return f"{name}, {dates}" if dates else name
    if fact.kind == "skill" and fact.label:
        return f"{fact.label}: {fact.text}"
    return fact.text


def _answer(answer: Answer) -> AnswerView:
    parts = (
        LEVELS.get(answer.level or "", ""),
        answer.what,
        answer.scale,
        answer.where,
        answer.when,
    )
    return AnswerView(
        key=answer.key,
        name=answer.requirement_text or answer.key,
        status=answer.status,
        detail=", ".join(p for p in parts if p),
        words=answer.text,
    )
