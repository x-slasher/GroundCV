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


async def _verify(
    reply: LetterReply, bank: FactBank, llm: LLMClient, settings: Settings, nli: NLIModel | None
) -> tuple[list[list[str]], list[str]]:
    """Paragraphs of sentences that passed, and the problems of those that failed."""
    kept: list[list[str]] = []
    problems: list[str] = []
    for paragraph in reply.paragraphs:
        good = []
        for sentence in paragraph.sentences:
            text = " ".join(sentence.text.split())
            if not text:
                continue
            if _is_user_claim(sentence):
                sources = [f.text for fid in sentence.fact_ids if (f := bank.get(fid)) is not None]
                verdict = (
                    await verify_line(
                        text,
                        sources,
                        llm,
                        nli=nli,
                        nli_pass=settings.nli_pass,
                        nli_fail=settings.nli_fail,
                    )
                    if sources
                    else None
                )
                if verdict is None or not verdict.ok:
                    problems.append(f'"{text}" is not supported by the cited facts')
                    continue
            good.append(text)
        if good:
            kept.append(good)
    return kept, problems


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
    paragraphs: list[list[str]] = []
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
        paragraphs, problems = await _verify(reply, bank, llm, settings, nli)
        subject = " ".join(reply.subject.split())
        if not problems:
            break
        log.info("letter failed verification attempt=%d problems=%d", attempt + 1, len(problems))
    letter = Letter(
        kind=kind,
        subject=subject if kind == "email" else "",
        greeting=f"Dear {manager}," if manager else "Dear Hiring Manager,",
        paragraphs=[" ".join(p) for p in paragraphs],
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
    path = (
        folder / f"{safe_part(stem, 80) or 'cv'}_{safe_part(company) or 'cover'}_cover_letter.docx"
    )
    document.save(path)
    letter.path = path
    return path


def missing_details(company: str | None) -> Sequence[str]:
    return [] if company else ["company"]
