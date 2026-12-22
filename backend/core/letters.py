"""Cover letter (DOCX) and job email (subject + body, never sent) (PLAN 4.7 step 7, R12, R58).

The JD may supply the company name, the role title and the employer's stated needs. Every
claim about the user must cite profile facts and pass the verifier. The model labels each
sentence as about the user or the employer; a sentence in the first person is treated as a
claim about the user whatever its label. A failing letter is redrafted once; sentences that
still fail are left out.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from core.budget import estimate_messages
from core.config import Settings
from core.gaps import declines
from core.llm import LLMClient, build_messages
from core.naming import safe_part
from core.retrieval.select import fact_line, pick_facts
from core.schemas import FactBank
from core.verify import NLIModel, verify_line

log = logging.getLogger(__name__)

LETTER_OUTPUT_TOKENS = 900
# Facts block size: the most relevant facts up to this many tokens (keeps CPU prompt time
# near the old 30-fact block), or less when the rest of the prompt leaves less room.
CV_TEXT_MAX_TOKENS = 1000
PROBLEMS_RESERVE_TOKENS = 350  # room for the redraft's `problems` (up to 5 failed lines)
LETTER_KINDS = ("role", "bullet", "skill", "education", "summary", "project", "certification")
_FIRST_PERSON = re.compile(r"\b(i|i'm|i've|i'd|my|me|myself|mine)\b", re.I)


# Words that claim rank, ownership or depth. A letter may use one only when the cited CV lines
# use a word of the same kind: "the team ran sprints" is not "leading development".
_STRONG = {
    "leading": r"led|lead|leads|leading|leadership|headed|spearhead(?:ed|ing)?|directed",
    "managing": r"manag(?:ed|es|ing|e|er)|supervis(?:ed|ing|or)",
    "ownership": r"architect(?:ed|ing)?|owned|owns|owning|ownership",
    "depth": r"expert|expertise|proficien(?:t|cy)|extensive(?:ly)?|advanced|mastery|specialist|"
    r"deep|strong|solid|proven|seasoned",
}
_STRONG_WORDS = {k: re.compile(rf"\b(?:{v})\b", re.I) for k, v in _STRONG.items()}


def overclaims(text: str, sources: Sequence[str], allowed: Sequence[str] = ()) -> list[str]:
    """Words of rank or depth in a claim about the user that the cited lines don't support.
    `allowed`: the role title and company, which may hold such words ("Team Lead")."""
    for name in allowed:
        if name:
            text = re.sub(re.escape(name), " ", text, flags=re.I)
    joined = " ".join(sources)
    return [
        m.group(0).lower()
        for pattern in _STRONG_WORDS.values()
        if (m := pattern.search(text)) and not pattern.search(joined)
    ]


_NOT_KNOWN = re.compile(
    r"\b(?:don'?t|do\s+not|dont|no\s+idea|not\s+sure|unknown|doesn'?t\s+say|not\s+(?:given|named))\b",
    re.I,
)
_MANAGER = re.compile(
    r"\b(?:(?:the\s+)?hiring\s+)?manager(?:'s\s+name)?(?:\s+is|\s+name\s+is|\s*:)?\s+(?P<name>\S.*)$",
    re.I,
)
# Replies to "Which company is this for?" that name none.
_NO_NAME = re.compile(
    r"^\W*(?:(?:ok(?:ay)?|yes|just|please)\W+)*(?:skip(?:\s+(?:it|that|this|the\s+(?:name|company)))?"
    r"|go\s+ahead|(?:write|do)\s+it(?:\s+anyway)?|any(?:\s+company)?|leave\s+it\s+(?:blank|out|empty)"
    r"|none|no\s+(?:name|company)|n/?a|whatever|(?:it\s+)?doesn'?t\s+matter|continue|proceed)"
    r"(?:\s+please)?\W*$",
    re.I,
)
_CLAUSE = re.compile(
    r"[.!?;]+(?=\s|$)|\n+|,\s+(?!(?:inc|ltd|llc|llp|gmbh|plc|corp|co)\b)"
    r"|\s+(?:and|but)\s+(?=(?:i|the\s+hiring|the\s+manager|hiring|manager)\b)",
    re.I,
)
_COMPANY_LEAD = re.compile(
    r"^(?:(?:it'?s|it\s+is|its|that'?s|this\s+is|for|at|the\s+company(?:'s\s+name)?\s+is|"
    r"company\s*:|company\s+is|yes|ok(?:ay)?)\s*,?\s+)+", re.I
)  # fmt: skip


def read_addressee(text: str) -> tuple[str, str, bool]:
    """Company, hiring manager and "they don't know the company" from a reply such as "acme. i
    dont know the manager's name". Only the names are kept, never the whole message."""
    company = manager = ""
    unknown = False
    if _NO_NAME.match(text) or declines(text):
        return "", "", not declines(text)
    for clause in _CLAUSE.split(" ".join(text.split()) if "\n" not in text else text):
        clause = clause.strip(" .,;!\"'")
        if not clause or re.fullmatch(r"(?i)yes|yeah|yep|ok(?:ay)?|sure|no", clause):
            continue
        if _NOT_KNOWN.search(clause):
            unknown = True
        elif found := _MANAGER.search(clause):
            manager = manager or found.group("name").strip()
        elif not company:
            company = _COMPANY_LEAD.sub("", clause).strip()
    if company.islower():
        company = " ".join(w[:1].upper() + w[1:] for w in company.split())
    return company, manager, unknown and not company


class Sentence(BaseModel):
    text: str
    about: Literal["user", "employer", "other"]
    fact_ids: list[str] = []


class Paragraph(BaseModel):
    sentences: list[Sentence]


class LetterReply(BaseModel):
    subject: str = ""
    paragraphs: list[Paragraph]


@dataclass
class Letter:
    kind: Literal["cover_letter", "email"]
    subject: str = ""
    greeting: str = ""
    paragraphs: list[str] = field(default_factory=list)
    closing: str = ""
    removed: int = 0  # sentences left out because they failed verification
    path: Path | None = None

    def text(self) -> str:
        parts = []
        if self.subject:
            parts.append(f"Subject: {self.subject}")
        parts += [self.greeting, *self.paragraphs, self.closing]
        return "\n\n".join(p for p in parts if p)


def _user_name(bank: FactBank) -> str:
    contact = next((f.text for f in bank.by_kind("contact")), "")
    return contact if contact and "@" not in contact and len(contact.split()) <= 5 else ""


def _facts_block(
    bank: FactBank, needs: Sequence[str], max_tokens: int, chars_per_token: float
) -> str:
    """The facts most relevant to the job needs that fit `max_tokens`, in CV order."""
    facts = [f for f in bank.facts if f.kind in LETTER_KINDS]
    picked = pick_facts(facts, " ".join(needs), max_tokens, chars_per_token)
    if len(picked) < len(facts):
        log.info("letter facts kept=%d of %d (token budget)", len(picked), len(facts))
    return "\n".join(fact_line(f) for f in picked)


def _is_user_claim(sentence: Sentence) -> bool:
    return sentence.about == "user" or bool(_FIRST_PERSON.search(sentence.text))


# "Regarding CI/CD pipelines, I added GitHub Actions checks ...": the lead-in repeats
# the job's word, the rest is the CV's. Without the lead-in the sentence says less, never more.
_LEAD_IN = re.compile(r"^[^,;:]{1,160}[,;:]\s+(?:and\s+)?(?=(?:I|my)\b)", re.S)
# Links to a sentence that may have been left out.
_LINK = re.compile(
    r"^(?:furthermore|additionally|moreover|also|specifically|in addition(?: to (?:that|this))?|"
    r"for (?:example|instance)|similarly|finally)\s*,\s+",
    re.I,
)
# "..., demonstrating my experience with CI/CD": praise added after the fact. It says nothing the
# CV says, so it always goes.
_PRAISE = re.compile(
    r",\s+(?:(?:which|and\s+this|this)\s+)?(?:(?:directly|closely|clearly|also)\s+)?"
    r"(?:align(?:s|ing)|speak(?:s|ing)\s+to|demonstrat(?:es|ing)|show(?:s|ing|cases|casing)|"
    r"highlight(?:s|ing)|reflect(?:s|ing)|illustrat(?:es|ing)|prov(?:es|ing)|match(?:es|ing)|"
    r"fit(?:s|ting)|underlin(?:es|ing))\b[^.!?]*(?=[.!?]?$)",
    re.I,
)
# Points back at the sentence before it; reads wrong when that one was left out.
_POINTS_BACK = re.compile(
    r"^(?:this|that|these|those|it)\b"
    r"|\b(?:this|that|these|such)\s+(?:experience|work|skills?|background|knowledge|approach)\b",
    re.I,
)
MIN_WORK_LINES = 4  # with this many lines about work, a bare skill name is not enough to cite
PARAGRAPH_SENTENCES = 3


def _capital(text: str) -> str:
    return text[:1].upper() + text[1:]


@dataclass
class _Kept:
    """One sentence that passed. `facts` is empty for a sentence about the employer."""

    text: str
    facts: frozenset[str] = frozenset()


async def _verify(
    reply: LetterReply,
    bank: FactBank,
    llm: LLMClient,
    settings: Settings,
    nli: NLIModel | None,
    allowed: Sequence[str] = (),
) -> tuple[list[list[_Kept]], list[str]]:
    """Paragraphs of sentences that passed, and the problems of those that failed, each with
    its reason so the redraft can fix it."""
    kept: list[list[_Kept]] = []
    problems: list[str] = []
    enough_work = sum(f.kind in ("bullet", "project") for f in bank.facts) >= MIN_WORK_LINES
    for paragraph in reply.paragraphs:
        good: list[_Kept] = []
        failed = -1  # problems so far; a paragraph's first sentence has nothing to point back at
        for sentence in paragraph.sentences:
            dropped_before, failed = len(problems) > failed, len(problems)
            text = _capital(_PRAISE.sub("", _LINK.sub("", " ".join(sentence.text.split()))))
            if not text:
                continue
            if dropped_before and _POINTS_BACK.search(text):
                problems.append(f'"{text}": points back at a sentence that was left out')
                continue
            if not _is_user_claim(sentence):
                good.append(_Kept(text))
                continue
            facts = [f for fid in sentence.fact_ids if (f := bank.get(fid)) is not None]
            if not facts:
                problems.append(f'"{text}" cites no line')
                continue
            if enough_work and all(f.kind == "skill" for f in facts):
                # A bare "Docker" says nothing about how it was used, and invites guessing.
                problems.append(f'"{text}": cite a line about work, not only a skill name')
                continue
            # A line belongs to the job it is listed under, so that job's header supports it.
            roles = [r for f in facts if f.role_id and (r := bank.get(f.role_id)) is not None]
            sources = list(dict.fromkeys(f.text for f in [*facts, *roles]))
            shorter = _capital(_LEAD_IN.sub("", text))
            reason = ""
            for wording in dict.fromkeys((text, shorter)):
                if words := overclaims(wording, sources, allowed):
                    reason = reason or f"claims more than its lines ({', '.join(words)})"
                    continue
                verdict = await verify_line(
                    wording,
                    sources,
                    llm,
                    nli=nli,
                    nli_pass=settings.nli_pass,
                    nli_fail=settings.nli_fail,
                )
                if verdict.ok:
                    good.append(_Kept(wording, frozenset(f.id for f in facts)))
                    break
                reason = reason or verdict.reason or "not supported by its lines"
            else:
                problems.append(f'"{text}": {reason}')
        if any(k.facts for k in good):  # what the employer needs, with nothing to answer it, goes
            kept.append(good)
    return kept, problems


def _join_drafts(first: list[list[_Kept]], second: list[list[_Kept]]) -> list[list[_Kept]]:
    """The first draft's sentences that passed, plus the redraft's about other CV lines."""
    used = {fid for paragraph in first for k in paragraph for fid in k.facts}
    out = list(first)
    for paragraph in second:
        new = [k for k in paragraph if not k.facts & used]
        if any(k.facts for k in new):
            out.append(new)
            used |= {fid for k in new for fid in k.facts}
    return out


def _paragraphs(kept: list[list[_Kept]]) -> list[str]:
    """Paragraph texts; ones left with a sentence or two are joined into fuller ones."""
    out: list[list[str]] = []
    for paragraph in kept:
        texts = [k.text for k in paragraph]
        if out and len(out[-1]) + len(texts) <= PARAGRAPH_SENTENCES:
            out[-1] += texts
        else:
            out.append(texts)
    return [" ".join(texts) for texts in out]


def _opening(kind: str, role_title: str, company: str) -> str:
    """The first line, written in code: it names the role and makes no claim about the user."""
    role = f"the {role_title} role" if role_title else "this role"
    where = f" at {company}" if company else ""
    if role_title or company:
        role = role if role_title else "the open role"
    tail = " My CV is attached." if kind == "email" else ""
    return f"I'm applying for {role}{where}.{tail}"


CLOSING_LINE = "I'd be glad to talk through any of this. Thank you for your time."


async def write_letter(
    kind: Literal["cover_letter", "email"],
    bank: FactBank,
    needs: Sequence[str],
    company: str,
    llm: LLMClient,
    settings: Settings,
    *,
    manager: str = "",
    role_title: str = "",
    nli: NLIModel | None = None,
) -> Letter:
    """`needs`: the employer's stated requirements (parsed from the JD)."""
    variables = {
        "job_needs": "\n".join(f"- {n}" for n in needs),
        "cv_text": "",
        "details": f"company: {company}\nrole: {role_title}\nhiring manager: {manager}",
    }
    cpt = settings.chars_per_token
    room = (
        settings.num_ctx
        - estimate_messages(build_messages(kind, variables), cpt)
        - LETTER_OUTPUT_TOKENS
        - PROBLEMS_RESERVE_TOKENS
    )
    variables["cv_text"] = _facts_block(bank, needs, min(CV_TEXT_MAX_TOKENS, room), cpt)
    problems: list[str] = []
    paragraphs: list[list[_Kept]] = []
    subject = ""
    for attempt in range(2):
        if problems:
            variables["problems"] = "; ".join(problems[:5])
        reply = await llm.chat(
            kind,
            build_messages(kind, variables),
            LetterReply,
            0.5,
            max_output_tokens=LETTER_OUTPUT_TOKENS,
        )
        assert isinstance(reply, LetterReply)
        passed, problems = await _verify(
            reply, bank, llm, settings, nli, allowed=(role_title, company)
        )
        paragraphs = _join_drafts(paragraphs, passed)
        subject = " ".join(reply.subject.split())
        if not problems:
            break
        log.info("letter failed verification attempt=%d problems=%d", attempt + 1, len(problems))
    letter = Letter(
        kind=kind,
        subject=(subject or f"Application: {role_title or 'open role'}") if kind == "email" else "",
        greeting=f"Dear {manager}," if manager else "Dear Hiring Manager,",
        paragraphs=[
            _opening(kind, role_title, company),
            *_paragraphs(paragraphs),
            CLOSING_LINE,
        ],
        closing="Kind regards," + (f"\n{_user_name(bank)}" if _user_name(bank) else ""),
        removed=len(problems),
    )
    return letter


def save_cover_letter(
    letter: Letter, folder: Path, stem: str, company: str, today: date | None = None
) -> Path:
    """A plain DOCX: date, greeting, paragraphs, closing."""
    import docx

    document = docx.Document()
    document.add_paragraph((today or date.today()).strftime("%d %B %Y"))
    document.add_paragraph(letter.greeting)
    for paragraph in letter.paragraphs:
        document.add_paragraph(paragraph)
    for line in letter.closing.split("\n"):
        document.add_paragraph(line)
    folder.mkdir(parents=True, exist_ok=True)
    name = [safe_part(stem, 80) or "cv", safe_part(company), "cover_letter.docx"]
    path = folder / "_".join(part for part in name if part)
    document.save(path)
    letter.path = path
    return path
