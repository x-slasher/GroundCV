"""Pydantic models for data crossing module boundaries.

Stage 1 adds `Region` and `TableInfo`; Stage 2 adds Fact, FactBank, Requirement, Match,
ScoreResult and ResultsView. Later stages add Answer, ProposedAddition and EditOp.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

RegionType = Literal["body", "data_table", "layout_table", "text_box", "locked"]
Section = Literal[
    "summary", "experience", "education", "skills", "projects", "certifications", "contact", "other"
]
TableKind = Literal["data_table", "layout_table"]


class Numbering(BaseModel):
    num_id: str
    ilvl: str = "0"


class Region(BaseModel):
    """One paragraph of the document with where it is and what may be done to it."""

    address: str
    part: str
    region: RegionType
    section: Section
    text: str
    style: str = ""
    numbering: Numbering | None = None
    is_heading: bool = False
    is_bullet: bool = False
    table: str | None = None  # address of the innermost table, if any
    textbox: str | None = None  # address of the logical text box, if any
    textbox_paragraphs: int | None = None  # paragraphs in that box (R21)
    textbox_pair: str | None = None  # address of the same paragraph in the box's other copy
    hidden_chars: int = 0


class TableInfo(BaseModel):
    address: str
    kind: TableKind
    rows: int
    columns: int
    header: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage 2: facts, requirements, matches, score, results view

FactKind = Literal[
    "bullet",
    "skill",
    "role",
    "project",
    "education",
    "certification",
    "summary",
    "contact",
    "other",
]
FactSource = Literal["cv", "user_answer"]


class Fact(BaseModel):
    """One fact from the CV (PLAN 3.1). `text` is the CV wording with invisible characters
    removed; `address` points at the paragraph it came from."""

    id: str
    kind: FactKind
    text: str
    role_id: str | None = None  # bullets: the role they belong to
    source: FactSource = "cv"
    address: str | None = None
    section: str | None = None
    label: str | None = None  # skills: the line's label ("Languages")
    # role
    title: str | None = None
    company: str | None = None
    start: str | None = None
    end: str | None = None
    # education row
    institute: str | None = None
    degree: str | None = None
    result: str | None = None
    year: str | None = None
    # user answers (PLAN 3.1)
    answer_key: str | None = None
    where: str | None = None
    what: str | None = None
    scale: str | None = None
    when: str | None = None
    level: str | None = None


UncertainKind = Literal["role_without_dates", "ambiguous_date"]


class UncertainItem(BaseModel):
    """Something extraction could not settle; asked as a question in the results."""

    kind: UncertainKind
    fact_id: str
    question: str


class FactBank(BaseModel):
    facts: list[Fact] = Field(default_factory=list)
    uncertain: list[UncertainItem] = Field(default_factory=list)

    def get(self, fact_id: str) -> Fact | None:
        return next((f for f in self.facts if f.id == fact_id), None)

    def by_kind(self, *kinds: str) -> list[Fact]:
        return [f for f in self.facts if f.kind in kinds]

    def roles(self) -> list[Fact]:
        return self.by_kind("role")

    def bullets_for(self, role_id: str) -> list[Fact]:
        return [f for f in self.facts if f.kind == "bullet" and f.role_id == role_id]


RequirementType = Literal["must", "nice"]
Category = Literal["skill", "experience_years", "education", "language", "location", "soft"]


class Requirement(BaseModel):
    id: str
    text: str
    type: RequirementType
    category: Category
    key: str = ""  # canonical requirement key (R35)
    listed: list[str] = Field(default_factory=list)  # names in "tools such as A, B and C"
    duty: bool = False  # a line of the duties ("Plan the daily routes"), not a skill by name


MatchStatus = Literal["matched", "partial", "missing"]


class Match(BaseModel):
    requirement_id: str
    status: MatchStatus
    fact_ids: list[str] = Field(default_factory=list)
    evidence: str = ""  # short CV excerpt (up to 12 words)
    note: str = ""  # what is short, for partial items; how years were counted
    method: str = ""  # exact, synonym, kind, location, years, rerank, judge, degree
    shown: list[str] = Field(default_factory=list)  # names of the requirement's list in the CV


class ScoreResult(BaseModel):
    score: float | None
    reason: str = ""
    counted_ids: list[str] = Field(default_factory=list)
    possible: int = 0
    earned: float = 0.0


ItemGroup = Literal["matched", "partial", "missing", "other", "quality"]


class ResultItem(BaseModel):
    number: int
    group: ItemGroup
    requirement_id: str
    text: str
    type: RequirementType
    category: Category
    status: MatchStatus
    evidence: str = ""
    note: str = ""
    listed: list[str] = Field(default_factory=list)  # names in "tools such as A, B and C"
    absent: list[str] = Field(default_factory=list)  # those the CV doesn't show
    duty: bool = False  # a line of the duties, asked about as something done
    led_line: str = ""  # leadership items: the start of a CV line that says "Led ..."
    led_where: str = ""  # and the company of that line


class GapQuestion(BaseModel):
    """One question asked after the results. `tool`: the items ask for the same thing. `list`:
    which of `names` were used. `lead`: how many people were led. `confirm`: a `list` asked
    again as "have you used them", so a yes is about every name."""

    text: str
    items: list[int]
    kind: Literal["tool", "list", "lead", "open", "confirm"]
    names: list[str] = Field(default_factory=list)
    where: str = ""  # the company the question is about
    answered: bool = False


class ResultsView(BaseModel):
    """What the user sees first (PLAN 4.4). All items are numbered in one sequence."""

    score: float | None
    reason: str
    items: list[ResultItem] = Field(default_factory=list)
    other_question: str = ""
    questions: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    closing: str = ""

    def group(self, name: str) -> list[ResultItem]:
        return [i for i in self.items if i.group == name]


# ---------------------------------------------------------------------------
# Stage 3: answers and proposed additions

AnswerLevel = Literal["familiar", "used", "production", "led"]
AnswerStatus = Literal["yes", "no", "skipped"]
AnswerKind = Literal["work", "project", "certification", "skill"]


class Answer(BaseModel):
    """What the user said about one requirement (PLAN 4.5). Stored by requirement key."""

    key: str
    requirement_text: str = ""
    item_number: int | None = None
    status: AnswerStatus = "yes"
    kind: AnswerKind = "work"
    where: str = ""  # company or project, in the user's words
    what: str = ""  # what was done
    scale: str = ""  # how much, how many
    when: str = ""
    level: AnswerLevel | None = None
    text: str = ""  # the user's own words for this item
    # When the requirement names several tools: the ones the user named (`named`), what a CV line
    # may call it (`about`), and the options to choose from when none was named (`choices`).
    named: list[str] = Field(default_factory=list)
    about: str = ""
    choices: list[str] = Field(default_factory=list)

    def needs(self) -> list[str]:
        """Fields still missing before a CV line can be written (follow-ups ask for these)."""
        if self.status != "yes":
            return []
        missing = ["which"] if self.choices and not self.named else []
        if self.level is None:
            missing.append("level")
        elif self.level != "familiar" and self.kind == "work" and not self.where.strip():
            missing.append("where")
        return missing


AdditionKind = Literal["bullet", "skill", "project", "certification", "correction"]


class ProposedAddition(BaseModel):
    """One new or changed line shown for approval (PLAN 4.6)."""

    number: int
    kind: AdditionKind
    location: str  # user-facing label, for example "Company B, new bullet"
    text: str
    answer_key: str = ""
    requirement_id: str = ""
    section: str = ""
    target_address: str | None = None  # paragraph to clone after, or the skills line to edit
    role_id: str | None = None
    fact_id: str | None = None  # corrections: the fact that changes
    old_text: str = ""  # corrections: the printed text that changes
    approved: bool = False


# ---------------------------------------------------------------------------
# Stage 4: edit list

EditKind = Literal["rephrase", "move", "drop", "insert", "add_skill", "reorder_skills"]


class EditOp(BaseModel):
    """One change to the document (PLAN 6.5 step 6). Addresses refer to the cleaned baseline."""

    op: EditKind
    address: str  # the paragraph changed, moved, dropped, or cloned for an insert
    expected_old_text: str = ""  # skip the op if the paragraph no longer reads like this
    new_text: str = ""  # rephrase, insert, add_skill (the item), reorder_skills (full line)
    after_address: str | None = None  # move and insert: place after this paragraph
    fact_ids: list[str] = Field(default_factory=list)  # facts the new text cites
    answer_key: str = ""
    reason: str = ""  # synonym, summary, answer, correction, reorder, drop, skill
    verified: bool = False
