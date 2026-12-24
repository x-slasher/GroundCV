"""CV -> fact bank (PLAN 4.2 step 3, Stage 2 item 3).

Code does everything that needs no judgement: contact, summary, project, certification and
"other" lines become facts directly; skill lists are split on their separators; data table
rows become structured facts (no model call). The model reads, one call per role, the role
header lines (title, company, dates) and, one call per section, education lines and skills
written as prose. Every call fits `num_ctx` (inputs are chunked with core/budget.py).

The model must copy addresses from its input. Code drops any fact whose address was not in
that call's input, takes each fact's text from the CV (never from the model), and keeps a
structured field (title, company, dates, degree...) only if it appears in the CV line.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from core import tracing
from core.budget import chunk, estimate_messages, estimate_tokens
from core.config import Settings, get_settings
from core.docx_package import MAIN_PART
from core.ingest.region_map import RegionMap, section_for
from core.ingest.tables import grid_values, header_key
from core.jd import strip_invisible
from core.llm import READING_TEMPERATURE, LLMClient, build_messages, load_prompt
from core.schemas import Fact, FactBank, Region, UncertainItem
from core.synonyms import normalise
from core.years import parse_month

log = logging.getLogger(__name__)

EXTRACT_OUTPUT_TOKENS = 1024
# Stage 11: bump when a code change alters what extraction returns, so stored results from
# an older version are not reused (see `extraction_key`).
EXTRACT_VERSION = 2
SKILL_ITEM_MAX_WORDS = 5
SKILL_ITEM_MAX_CHARS = 40
_SKILL_SEPARATORS = re.compile(r"\s*[,;|•·▪]\s*")
_LABEL = re.compile(r"^\s*([^:]{1,40}):\s*(.+)$")
_DATE_WORD = re.compile(r"\b(19\d{2}|20\d{2})\b|\b(present|current|now|ongoing|to date)\b", re.I)
_DATE_RANGE = re.compile(
    r"((?:[A-Za-z]{3,9}\.?\s+)?(?:\d{1,2}\s*/\s*)?(?:19|20)\d{2})\s*(?:-|–|—|to|until|till)\s*"
    r"((?:[A-Za-z]{3,9}\.?\s+)?(?:\d{1,2}\s*/\s*)?(?:19|20)\d{2}|present|current|now|ongoing)",
    re.I,
)
CODE_SECTIONS = {
    "contact": "contact",
    "summary": "summary",
    "projects": "project",
    "certifications": "certification",
    "other": "other",
}
TABLE_KINDS = {
    "education": "education",
    "skills": "skill",
    "certifications": "certification",
    "experience": "role",
    "projects": "project",
}


class ExtractedFact(BaseModel):
    address: str
    kind: Literal["role", "bullet", "education", "skill", "other"]
    name: str = ""  # skills: the skill as written
    title: str = ""
    company: str = ""
    start: str = ""
    end: str = ""
    institute: str = ""
    degree: str = ""
    result: str = ""
    year: str = ""


class ExtractReply(BaseModel):
    facts: list[ExtractedFact]


def _write_all(schema: dict[str, Any]) -> None:
    schema["required"] = list(schema["properties"])


class _Line(BaseModel):
    """What one section's lines can hold. The reply format asks for these fields and no others:
    writing the empty ones of the other sections took a third of the reading time."""

    model_config = ConfigDict(json_schema_extra=_write_all)

    address: str
    kind: Literal["role", "bullet", "education", "skill", "other"]


class _JobLine(_Line):
    title: str = ""
    company: str = ""
    start: str = ""
    end: str = ""


class _EducationLine(_Line):
    institute: str = ""
    degree: str = ""
    result: str = ""
    year: str = ""


class _SkillLine(_Line):
    name: str = ""


class JobLines(BaseModel):
    facts: list[_JobLine]


class EducationLines(BaseModel):
    facts: list[_EducationLine]


class SkillLines(BaseModel):
    facts: list[_SkillLine]


SECTION_REPLIES: dict[str, type[JobLines | EducationLines | SkillLines]] = {
    "experience": JobLines,
    "education": EducationLines,
    "skills": SkillLines,
}


def clean_text(text: str) -> str:
    """CV text as it goes into facts and prompts: no invisible characters, single spaces."""
    return " ".join(strip_invisible(text).split())


def _contains(haystack: str, needle: str) -> bool:
    return bool(needle.strip()) and normalise(needle) in normalise(haystack)


@dataclass
class _Builder:
    settings: Settings
    llm: LLMClient
    today: date
    facts: list[Fact] = field(default_factory=list)
    uncertain: list[UncertainItem] = field(default_factory=list)
    calls: int = 0

    def add(self, kind: str, text: str, region: Region | None, **fields: object) -> Fact:
        fact = Fact(
            id=f"F{len(self.facts) + 1:03d}",
            kind=kind,  # type: ignore[arg-type]
            text=clean_text(text),
            address=region.address if region else None,
            section=region.section if region else None,
            **{k: v for k, v in fields.items() if v not in (None, "")},  # type: ignore[arg-type]
        )
        self.facts.append(fact)
        return fact

    # -- model calls --------------------------------------------------------

    def _room(self) -> int:
        overhead = estimate_messages(
            [{"role": "system", "content": load_prompt("extract_cv")}, {"role": "user"}],
            self.settings.chars_per_token,
        )
        wrapper = estimate_tokens(
            "<section>\nexperience\n</section>\n\n<cv_text>\n\n</cv_text>",
            self.settings.chars_per_token,
        )
        return self.settings.num_ctx - EXTRACT_OUTPUT_TOKENS - overhead - wrapper - 16

    async def ask(self, section: str, lines: Sequence[Region]) -> dict[str, ExtractedFact]:
        """One call per budget-sized part; returns facts keyed by a valid input address."""
        out: dict[str, ExtractedFact] = {}
        rendered = [f"{r.address} | {clean_text(r.text)}" for r in lines]
        for part in chunk(rendered, self._room(), self.settings.chars_per_token):
            allowed = {line.split(" | ", 1)[0] for line in part}
            messages = build_messages(
                "extract_cv", {"section": section, "cv_text": "\n".join(part)}
            )
            reply = await self.llm.chat(
                "extract_cv",
                messages,
                SECTION_REPLIES[section],
                READING_TEMPERATURE,
                max_output_tokens=EXTRACT_OUTPUT_TOKENS,
            )
            self.calls += 1
            assert isinstance(reply, JobLines | EducationLines | SkillLines)
            dropped = 0
            for item in reply.facts:
                address = item.address.strip()
                if address not in allowed:
                    dropped += 1
                    continue
                out.setdefault(address, ExtractedFact(**item.model_dump()))
            if dropped:
                log.warning("extract dropped facts with unknown addresses count=%d", dropped)
        return out

    # -- sections -----------------------------------------------------------

    async def experience(self, lines: list[Region]) -> None:
        roles = role_segments(lines)
        if not any(bullets for _, bullets in roles):
            await self._experience_unstructured(lines)
            return
        for header, bullets in roles:
            role: Fact | None = None
            if header:
                role = await self._role(header)
            for b in bullets:
                self.add("bullet", b.text, b, role_id=role.id if role else None)

    async def _role(self, header: list[Region]) -> Fact:
        """One call for the role's header lines: which are the header, which are
        descriptions, and the title, company and dates."""
        got = await self.ask("experience", header)
        header_lines = [r for r in header if got.get(r.address, None) is None or
                        got[r.address].kind != "bullet"]  # fmt: skip
        if not header_lines:
            header_lines = header[:1]
        text = " | ".join(clean_text(r.text) for r in header_lines)
        fields = _role_fields(text, [got[r.address] for r in header_lines if r.address in got])
        role = self.add("role", text, header_lines[0], **fields)
        for r in header:
            if r not in header_lines:
                self.add("bullet", r.text, r, role_id=role.id)
        self._check_dates(role)
        return role

    async def _experience_unstructured(self, lines: list[Region]) -> None:
        """No bullets found: the model sorts header lines from descriptions."""
        got = await self.ask("experience", lines)
        role: Fact | None = None
        for r in lines:
            item = got.get(r.address)
            if item is not None and item.kind == "role":
                fields = _role_fields(clean_text(r.text), [item])
                role = self.add("role", r.text, r, **fields)
                self._check_dates(role)
            else:
                self.add("bullet", r.text, r, role_id=role.id if role else None)

    async def education(self, lines: list[Region]) -> None:
        got = await self.ask("education", lines)
        for r in lines:
            item = got.get(r.address)
            text = clean_text(r.text)
            fields: dict[str, str] = {}
            if item is not None:
                for name in ("institute", "degree", "result", "year"):
                    value = getattr(item, name).strip()
                    if _contains(text, value):
                        fields[name] = value
            self.add("education", r.text, r, **fields)

    async def skills(self, lines: list[Region]) -> None:
        prose: list[Region] = []
        for r in lines:
            items = skill_items(r.text)
            if items is None:
                prose.append(r)
                continue
            label, names = items
            for name in names:
                self.add("skill", name, r, label=label)
        if prose:
            got = await self.ask("skills", prose)
            for r in prose:
                item = got.get(r.address)
                if item is not None and item.kind == "skill" and _contains(r.text, item.name):
                    self.add("skill", item.name, r)
                    continue
                self.add("skill", r.text, r)

    def plain(self, kind: str, lines: list[Region]) -> None:
        for r in lines:
            self.add(kind, r.text, r)

    def projects(self, lines: list[Region]) -> None:
        for r in lines:
            self.add("project", r.text, r)

    # -- data tables --------------------------------------------------------

    def data_table(self, region_map: RegionMap, table_address: str, regions: list[Region]) -> None:
        """Each row is one structured fact (skills rows give one fact per item); no model."""
        section = regions[0].section
        kind = TABLE_KINDS.get(section, "other")
        tbl = region_map.resolve(table_address)
        grid = grid_values(tbl, region_map.styles)
        if len(grid) < 2:
            return
        used: set[str] = set()
        keys = [header_key(text, used) for text in grid[0]]
        for index, values in enumerate(grid[1:], start=1):
            if not any(v.strip() for v in values):
                continue
            prefix = f"{table_address}/tr[{index}]/"
            first = next((r for r in regions if r.address.startswith(prefix)), None)
            if kind == "skill":
                label = values[0].strip() if len(values) > 1 else None
                cells = values[1:] if len(values) > 1 else values
                for cell in cells:
                    split = skill_items(cell)
                    for name in split[1] if split else [cell]:
                        if name.strip():
                            self.add("skill", name, first, label=label)
                continue
            record = dict(zip(keys, (clean_text(v) for v in values), strict=True))
            text = " | ".join(v for v in record.values() if v)
            fields = {k: record.get(k, "") for k in ("institute", "degree", "result", "year")}
            if kind == "role":
                fields = {k: record.get(k, "") for k in ("title", "company", "start", "end")}
            self.add(kind, text, first, **fields)

    # -- dates --------------------------------------------------------------

    def _check_dates(self, role: Fact) -> None:
        name = role.text if len(role.text) <= 60 else role.text[:57] + "..."
        has_date_text = bool(_DATE_WORD.search(role.text))
        start = parse_month(role.start, end=False, today=self.today)
        end = parse_month(role.end, end=True, today=self.today)
        if not role.start and not role.end and not has_date_text:
            self.uncertain.append(
                UncertainItem(
                    kind="role_without_dates",
                    fact_id=role.id,
                    question=f'Your CV shows no dates for "{name}". When did you start and '
                    "finish there?",
                )
            )
        elif start is None or end is None or end < start:
            self.uncertain.append(
                UncertainItem(
                    kind="ambiguous_date",
                    fact_id=role.id,
                    question=f'I could not read the dates for "{name}". When did you start '
                    "and finish there?",
                )
            )


def _role_fields(text: str, items: Sequence[ExtractedFact]) -> dict[str, str]:
    """Title, company and dates from the model, kept only if they appear in the CV text.
    Dates the model got wrong fall back to a date range found in the text."""
    fields: dict[str, str] = {}
    for item in items:
        for name in ("title", "company", "start", "end"):
            value = getattr(item, name).strip()
            if name not in fields and _contains(text, value):
                fields[name] = value
    if "start" not in fields or "end" not in fields:
        found = _DATE_RANGE.search(text)
        if found:
            fields.setdefault("start", found.group(1).strip())
            fields.setdefault("end", found.group(2).strip())
    return fields


def skill_items(text: str) -> tuple[str | None, list[str]] | None:
    """Split a skills line ("Languages: Python, Go") into (label, items), or None when the
    line reads as prose. Commas inside parentheses do not split."""
    line = clean_text(text)
    label = None
    match = _LABEL.match(line)
    if match and len(match.group(1).split()) <= 4:
        label, line = match.group(1).strip(), match.group(2)
    items: list[str] = []
    depth, current = 0, ""
    for ch in line:
        depth += ch == "("
        depth -= ch == ")"
        if depth <= 0 and _SKILL_SEPARATORS.fullmatch(ch):
            items.append(current)
            current = ""
            continue
        current += ch
    items.append(current)
    items = [i.strip(" .") for i in items if i.strip(" .")]
    if not items:
        return None
    for item in items:
        words = re.sub(r"\(.*?\)", "", item).split()
        if len(words) > SKILL_ITEM_MAX_WORDS or len(item) > SKILL_ITEM_MAX_CHARS * 2:
            return None
    return label, items


def role_segments(lines: Sequence[Region]) -> list[tuple[list[Region], list[Region]]]:
    """Split experience lines into roles: leading non-bullet lines are the header, the
    bullets after them belong to that role. A non-bullet line after bullets starts a role."""
    roles: list[tuple[list[Region], list[Region]]] = []
    for r in lines:
        if r.is_bullet:
            if not roles:
                roles.append(([], []))
            roles[-1][1].append(r)
        elif not roles or roles[-1][1]:
            roles.append(([r], []))
        else:
            roles[-1][0].append(r)
    return roles


def _blocks(regions: Sequence[Region]) -> list[tuple[str, list[Region]]]:
    """Consecutive regions with the same section, in reading order."""
    blocks: list[tuple[str, list[Region]]] = []
    for r in regions:
        if blocks and blocks[-1][0] == r.section:
            blocks[-1][1].append(r)
        else:
            blocks.append((r.section, [r]))
    return blocks


def _usable(r: Region) -> bool:
    """Paragraphs that carry facts: visible text, not a section heading, not a footer."""
    if not clean_text(r.text):
        return False
    if r.part != MAIN_PART and not r.part.rsplit("/", 1)[-1].startswith("header"):
        return False
    return not (r.is_heading and section_for(r.text))


def extraction_key(cv_bytes: bytes, region_map: RegionMap, settings: Settings, today: date) -> str:
    """What decides an extraction result (Stage 11): the uploaded file's bytes, the regions
    ingest found in it (facts point at their addresses, so an ingest change must never reuse
    old facts), the chat model, the `extract_cv` prompt, this module's version, the budget
    settings (they decide the parts) and the month ("Present" dates, R22). Same key: the
    stored result is reused."""
    regions = hashlib.sha256()
    for item in [*region_map.regions, *region_map.tables]:
        regions.update(item.model_dump_json().encode("utf-8"))
        regions.update(b"\n")
    parts = [
        hashlib.sha256(cv_bytes).hexdigest(),
        regions.hexdigest(),
        settings.model,
        hashlib.sha256(load_prompt("extract_cv").encode("utf-8")).hexdigest(),
        str(EXTRACT_VERSION),
        str(settings.num_ctx),
        str(settings.chars_per_token),
        today.strftime("%Y-%m"),
    ]
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


@tracing.traced("extract")
async def extract_facts(
    region_map: RegionMap,
    llm: LLMClient,
    settings: Settings | None = None,
    today: date | None = None,
) -> FactBank:
    settings = settings or get_settings()
    builder = _Builder(settings=settings, llm=llm, today=today or date.today())
    regions = [r for r in region_map.regions if _usable(r)]
    tables_done: set[str] = set()
    data_tables = {t.address for t in region_map.tables if t.kind == "data_table"}
    flowing: list[Region] = []

    async def flush() -> None:
        for section, lines in _blocks(flowing):
            if section == "experience":
                await builder.experience(lines)
            elif section == "education":
                await builder.education(lines)
            elif section == "skills":
                await builder.skills(lines)
            elif section == "projects":
                builder.projects(lines)
            else:
                builder.plain(CODE_SECTIONS.get(section, "other"), lines)
        flowing.clear()

    for r in regions:
        table = _data_table_of(r, data_tables)
        if table is None:
            flowing.append(r)
            continue
        if table in tables_done:
            continue
        await flush()
        tables_done.add(table)
        builder.data_table(region_map, table, [x for x in regions if x.table == table])
    await flush()
    log.info(
        "extract facts=%d uncertain=%d calls=%d",
        len(builder.facts),
        len(builder.uncertain),
        builder.calls,
    )
    return FactBank(facts=builder.facts, uncertain=builder.uncertain)


def _data_table_of(r: Region, data_tables: set[str]) -> str | None:
    if r.region != "data_table" or r.table is None:
        return None
    return r.table if r.table in data_tables else None
