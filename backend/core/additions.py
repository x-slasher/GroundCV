"""Proposed additions (PLAN 4.6): numbered lines with their location, for approval.

Skill-line items and certifications use the user's words in code. Bullets and project lines
are drafted by the model (`draft_addition.md`), then checked in code (level wording and
numbers, core/verify.py). A failing draft is redrafted once with the problem stated; if it
fails again a template sentence built only from the answer fields is used; if that fails too
the item is dropped and reported (R9). Corrections to printed dates or companies are added as
`correction` items (R39, R52); only approved items are returned by `approve`.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel

from core.gaps import Correction, plain_name
from core.llm import LLMClient, LLMError, build_messages
from core.placement import Placement, best_skills_line, place, skill_listed
from core.schemas import Answer, FactBank, ProposedAddition, Region, Requirement
from core.skill_signs import areas_asked
from core.synonyms import find_terms, is_known, mentions, normalise
from core.verify import check_draft

log = logging.getLogger(__name__)

DRAFT_OUTPUT_TOKENS = 160


class DraftReply(BaseModel):
    text: str


@dataclass
class Proposal:
    items: list[ProposedAddition] = field(default_factory=list)
    dropped: list[tuple[str, str]] = field(default_factory=list)  # (requirement, reason)
    ask_where: list[tuple[Answer, str]] = field(default_factory=list)  # placement needs user


_VERBS = (
    "led",
    "built",
    "ran",
    "used",
    "managed",
    "wrote",
    "designed",
    "developed",
    "created",
    "maintained",
    "migrated",
    "deployed",
    "automated",
    "processed",
    "set",
    "moved",
    "added",
)


def template_sentence(answer: Answer, skill: str) -> str:
    """A plain sentence built only from the answer fields (R9 fallback). If the user's own
    words start with a verb they are used as they are; the skill is named only if it is a
    technical term the words do not already mention."""
    what = answer.what.strip().rstrip(".")
    scale = answer.scale.strip().rstrip(".")
    technical = bool(find_terms(skill, in_list=True)) and not mentions(what, skill)
    if what and what.split()[0].lower() in _VERBS:
        text = what + (f" using {skill}" if technical else "")
    elif answer.level == "led":
        text = f"Led {what}" if what else f"Led work on {skill}"
        text += f" using {skill}" if what and technical else ""
    elif answer.level == "production":
        text = f"Ran {skill} in production for {what}" if what else f"Ran {skill} in production"
    else:
        text = f"Used {skill} for {what}" if what else f"Used {skill}"
    if scale and scale.lower() not in text.lower():
        text += f", {scale}"
    return text[0].upper() + text[1:] + "."


def _answer_block(answer: Answer, skill: str, role_label: str) -> str:
    return "\n".join(
        f"{k}: {v}"
        for k, v in (
            ("skill", skill),
            ("role", role_label),
            ("level", answer.level or ""),
            ("what", answer.what),
            ("scale", answer.scale),
            ("when", answer.when),
            ("user_words", answer.text),
        )
        if v
    )


_COUNTED = re.compile(r"\b(\d[\d,.]*[kKmM]?\+?)\s+([a-z]{4,})\b")
_NOT_COUNTED = frozenset({"with", "from", "across", "using", "every", "into", "over", "during"})


def uncounted(text: str, said: str) -> list[str]:
    """Numbers the draft gives a meaning the user didn't: "3 at Company B" is not "3 users"."""
    values = re.sub(r"^\w+:", "", said, flags=re.M).lower()  # without the field names
    words = {w.rstrip("s") for w in re.findall(r"[a-z]{3,}", values)} - {"use"}
    return [
        f"the answer does not say {number} {noun}"
        for number, noun in _COUNTED.findall(text)
        if noun not in _NOT_COUNTED and not any(noun.startswith(w[:6]) for w in words)
    ]


async def draft_line(
    answer: Answer, skill: str, role_label: str, llm: LLMClient
) -> tuple[str | None, str]:
    """Drafted text that passes the code checks, or (None, reason). Redrafts once, then
    falls back to the template sentence."""
    problems: list[str] = []
    for attempt in range(2):
        variables = {"answer": _answer_block(answer, skill, role_label)}
        if problems:
            variables["problems"] = "; ".join(problems)
        try:
            reply = await llm.chat(
                "draft_addition",
                build_messages("draft_addition", variables),
                DraftReply,
                0.5,
                max_output_tokens=DRAFT_OUTPUT_TOKENS,
            )
        except LLMError:
            break
        assert isinstance(reply, DraftReply)
        text = " ".join(reply.text.split())
        problems = check_draft(text, answer) if text else ["empty line"]
        problems += uncounted(text, variables["answer"])
        if not problems:
            return text, ""
        log.info("draft failed checks attempt=%d problems=%d", attempt + 1, len(problems))
    fallback = template_sentence(answer, skill)
    if not check_draft(fallback, answer):
        return fallback, "template"
    return None, "the line could not be written without going beyond what you said"


def skill_label(requirement: Requirement | None, skill: str) -> str | None:
    """The name to put on a skills line: the technical term as the JD writes it
    ("Kubernetes" for "Kubernetes in production"); None for soft skills and phrases."""
    if requirement is not None and requirement.category != "skill":
        return None
    from core.plan_edits import jd_term

    if requirement is not None:
        term = jd_term(requirement)
        if term:
            return term
    return skill if is_known(skill) else None


def _role_label(bank: FactBank, role_id: str | None) -> str:
    role = bank.get(role_id) if role_id else None
    if role is None:
        return ""
    return role.company or role.title or role.text


def _single_name(answer: Answer, requirement: Requirement | None) -> str | None:
    """The tool names of an answer as a line may write them, or None for a phrase."""
    if answer.status != "yes" or answer.level is None:
        return None
    if answer.about or answer.named:
        return ", ".join(answer.named) or None
    text = requirement.text if requirement else answer.requirement_text
    if any(a.name == "leadership" for a in areas_asked(text)):
        return None
    return skill_label(requirement, text)


def _names_only(answer: Answer, bank: FactBank) -> bool:
    """Nothing to write a line about: the user only named tools, or named several tools and
    several companies, so a line could put a tool at the wrong one."""
    if not answer.what.strip():
        return True
    text = normalise(answer.text)
    companies = {normalise(r.company) for r in bank.roles() if r.company}
    return len(answer.named) > 1 and sum(c in text for c in companies) > 1


async def propose(
    answers: Sequence[Answer],
    requirements: Sequence[Requirement],
    bank: FactBank,
    regions: Sequence[Region],
    llm: LLMClient,
    corrections: Sequence[Correction] = (),
) -> Proposal:
    """Numbered proposals for every "yes" answer with a level, plus printed corrections."""
    by_key = {r.key: r for r in requirements}
    proposal = Proposal()

    def add(**fields: object) -> None:
        proposal.items.append(ProposedAddition(number=len(proposal.items) + 1, **fields))  # type: ignore[arg-type]

    # The bank also holds the user's own answers; only what the CV prints is there already.
    printed = FactBank(facts=[f for f in bank.facts if f.source != "user_answer"])

    def add_skills(names: Sequence[str], common: dict[str, str]) -> None:
        for name in names:
            address = best_skills_line(name, bank, regions)
            listed = {i.text for i in proposal.items if i.kind == "skill"}
            if address is None or name in listed or skill_listed(name, printed):
                continue
            add(
                kind="skill",
                location=f"Skills line: add {name}",
                text=name,
                section="skills",
                target_address=address,
                **common,
            )

    seen: set[tuple[str, str, str]] = set()
    lines: set[tuple[str, str, str, str]] = set()  # one reply about several skills: one line
    for answer in answers:
        if answer.status != "yes" or answer.level is None:
            continue
        requirement = by_key.get(answer.key)
        skill = requirement.text if requirement else answer.requirement_text or answer.key
        skill_name = skill_label(requirement, skill)
        if len(plain_name(skill)) < len(skill):  # "Experience in X" is about X
            skill = plain_name(skill)
        if answer.about:  # one of several tools: only the ones the user named
            skill = answer.about
            skill_name = None
        elif any(a.name == "leadership" for a in areas_asked(skill)):
            said = f"{answer.text} {answer.what}"  # "leading an Agile team": Agile only if said
            skill_name = skill_name if skill_name and mentions(said, skill_name) else None
        names = answer.named or ([skill_name] if skill_name else [])
        told = (normalise(answer.text), normalise(answer.where), skill.lower())
        if told in seen:
            continue  # two items that ask for the same thing get one line
        seen.add(told)
        where: Placement = place(answer, names[0] if names else skill, bank, regions)
        if where.kind == "bullet" and answer.named and _names_only(answer, bank):
            where = Placement("skill", "skills", target_address=where.skill_address)
        if where.kind == "ask_user":
            proposal.ask_where.append((answer, where.reason))
            continue
        common = {"answer_key": answer.key, "requirement_id": requirement.id if requirement else ""}
        if where.kind == "skill":
            if not names:
                proposal.ask_where.append(
                    (answer, "it needs a job to go under, so tell me where you did it")
                )
                continue
            add_skills(names, common)
            continue
        if where.kind == "certification":
            text = (answer.what or answer.text or skill).strip().rstrip(".")
            if re.match(r"(?:yes\b|i\b|i['’])", text, re.I):  # "I got my ...": no CV line
                text = ", ".join(t for t in (skill[:1].upper() + skill[1:], answer.when) if t)
            add(
                kind="certification",
                location=f"{where.section.capitalize()}: new line",
                text=text,
                section=where.section,
                target_address=where.target_address,
                **common,
            )
            continue
        same = (normalise(answer.text), normalise(answer.where), answer.what, answer.level or "")
        if answer.text and same in lines:
            if names:
                add_skills(names, common)
            continue
        together = [skill]
        if answer.text and names:
            together += [
                other
                for a in answers
                if a.key != answer.key
                and (normalise(a.text), normalise(a.where), a.what, a.level or "") == same
                and (other := _single_name(a, by_key.get(a.key)))
                and other not in names
            ]
        if len(together) > 1:
            together[0] = ", ".join(names)
            skill = f"{', '.join(together[:-1])} and {together[-1]}"
            lines.add(same)
        label = _role_label(bank, where.role_id) if where.kind == "bullet" else "personal project"
        text, how = await draft_line(answer, skill, label, llm)
        if how == "template" and requirement is not None and requirement.duty:
            # "Used plan the routes" is no sentence; without details there is no line to write.
            what = answer.what.strip().rstrip(".")
            text = f"{what[:1].upper()}{what[1:]}." if what else None
            text = None if text is None or check_draft(text, answer) else text
            how = "tell me in a few words what you did, and I'll add it"
        if text is None:
            proposal.dropped.append((skill, how))
            continue
        if any(
            i.target_address == where.target_address and normalise(i.text) == normalise(text)
            for i in proposal.items
        ):  # one answer can cover two requirements: the CV needs its line once
            if where.kind == "bullet" and names:
                add_skills(names, common)
            continue
        location = f"{label}, new bullet" if where.kind == "bullet" else "Projects: new line"
        add(
            kind=where.kind,
            location=location,
            text=text,
            section=where.section,
            target_address=where.target_address,
            role_id=where.role_id,
            **common,
        )
        if where.kind == "bullet" and names:
            add_skills(names, common)

    for correction in corrections:
        if correction.declined or not correction.printed:
            continue
        role = bank.get(correction.fact_id)
        label = (role.company or role.title) if role else ""
        add(
            kind="correction",
            location=f"{label}: change {correction.field} date"
            if correction.field in ("start", "end")
            else f"{label}: change company",
            text=correction.new,
            old_text=correction.old,
            fact_id=correction.fact_id,
            target_address=role.address if role else None,
            section="experience",
        )
    return proposal


# ---------------------------------------------------------------------------
# Approval

_NEXT = r"(?:remove|drop|delete|change|approve)\b"
_CHANGE = re.compile(
    rf"\bchange\s+(\d+)\s+to\s+(.+?)(?=\s*(?:;|[.,]\s+{_NEXT}|\band\s+{_NEXT}|$))", re.I | re.S
)
_REMOVE = re.compile(r"\b(?:remove|drop|delete)\s+((?:\d+\s*(?:,|and)?\s*)+)", re.I)
_APPROVE = re.compile(r"\b(approve|approved|looks good|go ahead|ok|okay|yes|fine|do it)\b", re.I)


@dataclass
class ApprovalResult:
    items: list[ProposedAddition]  # the current list after edits and removals
    approved: list[ProposedAddition] = field(default_factory=list)
    removed: list[ProposedAddition] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def approve(
    items: Sequence[ProposedAddition], message: str, answers: Sequence[Answer] = ()
) -> ApprovalResult:
    """Apply "change N to ...", "remove N" and "approve" to the proposal list. Edited text
    passes the same level check as a draft. Only approved items are returned as approved."""
    current = [i.model_copy() for i in items]
    result = ApprovalResult(items=current)
    by_answer = {a.key: a for a in answers}
    for match in _CHANGE.finditer(message):
        number, text = int(match.group(1)), " ".join(match.group(2).split()).strip(" .\"'")
        item = next((i for i in current if i.number == number), None)
        if item is None:
            result.problems.append(f"There is no item {number}.")
            continue
        answer = by_answer.get(item.answer_key)
        problems = (
            check_draft(text, answer) if answer and item.kind in ("bullet", "project") else []
        )
        if problems:
            result.problems.append(
                f"Item {number} would claim more than you told me ({problems[0]})."
            )
            continue
        item.text = text
    for match in _REMOVE.finditer(message):
        for number in (int(n) for n in re.findall(r"\d+", match.group(1))):
            item = next((i for i in current if i.number == number), None)
            if item is None:
                result.problems.append(f"There is no item {number}.")
                continue
            current.remove(item)
            result.removed.append(item)
    rest = _REMOVE.sub(" ", _CHANGE.sub(" ", message))
    if _APPROVE.search(rest):
        for item in current:
            item.approved = True
        result.approved = list(current)
    return result
