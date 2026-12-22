"""Where an approved answer goes in the CV (PLAN 4.6, R37). Never a section the CV lacks.

| Answer                                         | Goes to                                   |
| skill with no context, or level familiar       | the best-matching existing skills line    |
| work at a role, level used or higher           | new bullet under that role (+ skills line |
|                                                | if the skill is not listed there)         |
| personal or side project                       | projects section                          |
| certification or course                        | certifications section                    |
| target section missing                         | closest existing section, else ask_user   |
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from core.keys import skill_key
from core.schemas import Answer, Fact, FactBank, Region
from core.synonyms import normalise

PlacementKind = Literal["bullet", "skill", "project", "certification", "ask_user"]
EDITABLE = ("body", "layout_table", "data_table", "text_box")
# Closest existing section when the natural one is missing (PLAN 4.6 last row).
CLOSEST = {
    "certifications": ("education",),
    "projects": (),
    "skills": (),
}
# Skill groups and the skills-line labels that hold them (R37: best-matching category line).
GROUPS: dict[str, tuple[set[str], tuple[str, ...]]] = {
    "languages": (
        {
            "python",
            "javascript",
            "typescript",
            "go",
            "java",
            "kotlin",
            "swift",
            "rust",
            "c++",
            "c#",
            "scala",
            "ruby",
            "php",
            "sql",
            "r",
            "bash",
            "dart",
            "objective-c",
        },
        ("language", "programming"),
    ),
    "data": (
        {
            "postgresql",
            "mysql",
            "mongodb",
            "redis",
            "kafka",
            "spark",
            "airflow",
            "dbt",
            "bigquery",
            "snowflake",
            "tableau",
            "looker",
            "power bi",
            "elasticsearch",
            "pandas",
        },
        ("data", "database", "analytics", "visualisation", "visualization"),
    ),
    "cloud": (
        {
            "aws",
            "gcp",
            "azure",
            "kubernetes",
            "docker",
            "terraform",
            "helm",
            "ansible",
            "jenkins",
            "github actions",
            "ci/cd",
            "argo cd",
            "prometheus",
            "grafana",
            "linux",
        },
        ("cloud", "devops", "infrastructure", "platform", "tools", "ops"),
    ),
    "web": (
        {
            "react",
            "vue.js",
            "angular",
            "next.js",
            "django",
            "flask",
            "fastapi",
            "node.js",
            "spring boot",
            "graphql",
            "css",
            "html",
        },
        ("framework", "web", "frontend", "backend", "librar"),
    ),
}
PROJECT_WORDS = (
    "personal project",
    "side project",
    "own project",
    "hobby",
    "open source",
    "open-source",
    "at home",
    "for fun",
    "my project",
)


@dataclass
class Placement:
    kind: PlacementKind
    section: str = ""
    role_id: str | None = None
    target_address: str | None = None  # insert after this paragraph, or the skills line
    skill_address: str | None = None  # bullets: skills line to add the skill to, if absent
    reason: str = ""


def _sections(regions: Sequence[Region]) -> set[str]:
    return {r.section for r in regions if r.text.strip() and r.part == "word/document.xml"}


def _group(skill: str) -> str | None:
    key = skill_key(skill)
    return next((g for g, (members, _) in GROUPS.items() if key in members), None)


def skills_lines(bank: FactBank, regions: Sequence[Region]) -> list[str]:
    """Addresses of editable skills lines, in document order."""
    by_address = {r.address: r for r in regions}
    seen: list[str] = []
    for fact in bank.by_kind("skill"):
        region = by_address.get(fact.address or "")
        if region is None or region.region not in EDITABLE or region.is_heading:
            continue
        if region.region == "text_box" and (region.textbox_paragraphs or 0) < 1:
            continue
        if fact.address not in seen:
            seen.append(fact.address)  # type: ignore[arg-type]
    return seen


def best_skills_line(skill: str, bank: FactBank, regions: Sequence[Region]) -> str | None:
    """The skills line whose label or items share the skill's group, else the last line."""
    lines = skills_lines(bank, regions)
    if not lines:
        return None
    group = _group(skill)
    if group:
        members, labels = GROUPS[group]
        for address in lines:
            facts = [f for f in bank.by_kind("skill") if f.address == address]
            label = normalise(facts[0].label or "") if facts else ""
            if any(word in label for word in labels):
                return address
        for address in lines:
            items = {skill_key(f.text) for f in bank.by_kind("skill") if f.address == address}
            if items & members:
                return address
    return lines[-1]


def skill_listed(skill: str, bank: FactBank) -> bool:
    key = skill_key(skill)
    return any(skill_key(f.text) == key for f in bank.by_kind("skill"))


def find_role(where: str, bank: FactBank) -> Fact | None:
    """The role whose company or title the user named."""
    target = normalise(where)
    if not target:
        return None
    for role in bank.roles():
        for value in (role.company, role.title, role.text):
            name = normalise(value or "")
            if name and (target in name or (len(name) > 2 and name in target)):
                return role
    return None


def _last_line(bank: FactBank, role: Fact) -> str | None:
    bullets = [b for b in bank.bullets_for(role.id) if b.address]
    return bullets[-1].address if bullets else role.address


def _section_end(regions: Sequence[Region], section: str) -> str | None:
    lines = [
        r
        for r in regions
        if r.section == section and r.text.strip() and not r.is_heading and r.region in EDITABLE
    ]
    return lines[-1].address if lines else None


def _closest(section: str, regions: Sequence[Region]) -> str | None:
    present = _sections(regions)
    if section in present:
        return section
    return next((s for s in CLOSEST.get(section, ()) if s in present), None)


def place(answer: Answer, skill: str, bank: FactBank, regions: Sequence[Region]) -> Placement:
    """Placement for one answer about `skill` (the requirement's skill name)."""
    if answer.kind == "certification":
        section = _closest("certifications", regions)
        if section is None:
            return Placement(
                "ask_user", reason="your CV has no certifications or education section"
            )
        return Placement("certification", section, target_address=_section_end(regions, section))
    # Work done at a company of the CV belongs under that job, also when it was "a project".
    is_project = any(w in normalise(answer.where) for w in PROJECT_WORDS) or (
        answer.kind == "project" and find_role(answer.where, bank) is None
    )
    if is_project:
        section = _closest("projects", regions)
        if section is None:
            return Placement("ask_user", reason="your CV has no projects section")
        return Placement("project", section, target_address=_section_end(regions, section))
    if answer.level in (None, "familiar") or answer.kind == "skill" or not answer.where.strip():
        address = best_skills_line(skill, bank, regions)
        if address is None:
            return Placement("ask_user", reason="your CV has no skills line")
        return Placement("skill", "skills", target_address=address)
    role = find_role(answer.where, bank)
    if role is None:
        return Placement("ask_user", reason="I can't find that company in your CV")
    also = None if skill_listed(skill, bank) else best_skills_line(skill, bank, regions)
    return Placement(
        "bullet",
        "experience",
        role_id=role.id,
        target_address=_last_line(bank, role),
        skill_address=also,
    )
