"""Verification of new or changed CV lines (PLAN 5.4).

Stage 3 adds the code checks used at the proposal step: wording may not be stronger than the
user's level (PLAN 4.5), and every number in a drafted line must come from the user's own
answer. Stage 4 adds the full code check, NLI and the model check.
"""

from __future__ import annotations

import logging
import math
import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Literal, Protocol

from pydantic import BaseModel

from core import tracing
from core.llm import LLMClient, LLMError, build_messages
from core.schemas import Answer
from core.synonyms import STOPWORDS, canonical, find_terms, is_known, normalise, tokens, variants
from core.years import MONTHS

log = logging.getLogger(__name__)

# Words a line may not use below a level. Familiar and used: no leading or ownership words
# (Stage 3 item 6). Familiar also never claims depth. Production: no leading words.
_LEADING = [
    "led",
    "lead",
    "leading",
    "leads",
    "managed",
    "manage",
    "managing",
    "manages",
    "headed",
    "heading",
    "spearheaded",
    "spearheading",
    "directed",
    "supervised",
]
_OWNING = [
    "architected",
    "architect",
    "architecting",
    "owned",
    "own",
    "owning",
    "owns",
    "expert",
    "expertise",
]
_DEPTH = [
    "proficient",
    "proficiency",
    "advanced",
    "extensive",
    "extensively",
    "deep",
    "mastery",
    "specialist",
    "senior",
]
FORBIDDEN: dict[str, list[str]] = {
    "familiar": _LEADING + _OWNING + _DEPTH,
    "used": _LEADING + _OWNING,
    "production": _LEADING,
    "led": [],
}
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*\s*[kKmM%]?")


def level_violations(text: str, level: str | None) -> list[str]:
    """Forbidden words in `text` for the answer level, in the order they appear."""
    words = FORBIDDEN.get(level or "familiar", FORBIDDEN["familiar"])
    found = []
    for match in re.finditer(r"[A-Za-z]+", text):
        word = match.group(0).lower()
        if word in words and word not in found:
            found.append(word)
    return found


def _numbers(text: str) -> set[str]:
    return {re.sub(r"[\s,]", "", m.group(0)).lower() for m in _NUMBER.finditer(text)}


def unsupported_numbers(text: str, sources: Iterable[str]) -> list[str]:
    """Numbers in `text` that appear in none of the sources (50k matches "50k" or "50,000")."""
    known: set[str] = set()
    for source in sources:
        for n in _numbers(source):
            known.add(n)
            if n.endswith("k") and n[:-1].replace(".", "").isdigit():
                known.add(str(int(float(n[:-1]) * 1000)))
            if n.isdigit() and int(n) % 1000 == 0 and int(n) >= 1000:
                known.add(f"{int(n) // 1000}k")
    return sorted(n for n in _numbers(text) if n not in known)


# Letters of other alphabets that look like Latin ones: a check for "I" must also see them.
_LOOKALIKES = str.maketrans(
    {
        c: latin
        for latin, others in {
            "A": "АΑ", "B": "ВΒ", "C": "С", "E": "ЕΕ", "H": "НΗ", "I": "ІӀΙƖ", "J": "Ј", "K": "КΚ",
            "M": "МΜ", "N": "Ν", "O": "ОΟ", "P": "РΡ", "S": "Ѕ", "T": "ТΤ", "X": "ХΧ", "Y": "Υ",
            "Z": "Ζ", "a": "аα", "c": "с", "d": "ԁ", "e": "е", "h": "һ", "i": "іıι", "j": "ј",
            "l": "ӏ", "o": "оο", "p": "рρ", "q": "ԛ", "s": "ѕ", "u": "υ", "v": "ν", "w": "ԝ",
            "x": "хχ", "y": "у",
        }.items()
        for c in others
    }
)  # fmt: skip


def fold_lookalikes(text: str) -> str:
    """The text as it looks to a reader: Latin letters for look-alikes, nothing invisible."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    return " ".join(
        text.translate(_LOOKALIKES).replace("\u2019", "'").replace("\u2018", "'").split()
    )


_AMOUNT = re.compile(
    r"(?<![\w.,])(\d{1,3}(?:,\d{3})+|\d{1,15}(?:\.\d{1,6})?)(?:\s?(k|thousand|m|mn|million|bn|billion)\b)?"
    r"(\s?(?:%|percent\b))?",
    re.I,
)
_UNITS = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mn": 1e6, "million": 1e6, "bn": 1e9, "billion": 1e9}
_COUNT_WORDS = {
    "two": 2.0, "three": 3.0, "four": 4.0, "five": 5.0, "six": 6.0, "seven": 7.0,
    "eight": 8.0, "nine": 9.0, "ten": 10.0, "eleven": 11.0, "twelve": 12.0,
}  # fmt: skip
_SHORT_YEAR = re.compile(r"['/](\d{2})\b")
_IRREGULAR = {
    "ran": "run", "wrote": "write", "written": "write", "built": "build", "led": "lead",
    "made": "make", "kept": "keep", "taught": "teach", "grew": "grow", "sold": "sell",
    "held": "hold", "drove": "drive", "sent": "send", "oversaw": "oversee",
}  # fmt: skip
_ENDING = re.compile(r"(?:ations?|ings?|ers?|ies|ed|es|e|s|y)$")
_SMALL = (
    STOPWORDS
    | {"about", "around", "yes", "no", "yeah", "also", "just", "only", "there", "them", "these"}
    | {"those", "been", "being", "one", "some", "us"}
)
TYPO = 0.8


def _stem(word: str) -> str:
    if word in MONTHS:
        return f"month {MONTHS[word]}"
    word = _IRREGULAR.get(word, word)
    if is_known(word):
        return canonical(word)
    cut = _ENDING.sub("", word)
    cut = cut if len(cut) >= 3 else word
    return cut[:-1] if len(cut) > 3 and cut[-1] == cut[-2] else cut


def _split_amounts(text: str) -> tuple[set[tuple[float, bool]], list[str]]:
    """The numbers of a text by value ("5k" is 5000) and its other words."""
    amounts = {
        (float(m[1].replace(",", "")) * _UNITS.get((m[2] or "").lower(), 1), bool(m[3]))
        for m in _AMOUNT.finditer(text)
    }
    words = tokens(_AMOUNT.sub(" ", text))
    amounts |= {(_COUNT_WORDS[w], False) for w in words if w in _COUNT_WORDS}
    return amounts, [w for w in words if w not in _COUNT_WORDS]


def unstated(text: str, said: str) -> list[str]:
    """Numbers, names and other content words of `text` that `said` does not hold. Case, word
    endings, small typos and the way a number or a tool is written may differ."""
    text, said = fold_lookalikes(text), fold_lookalikes(said)
    if re.search(rf"(?<!\w){re.escape(text.lower())}(?!\w)", said.lower()):
        return []
    wanted, words = _split_amounts(text)
    known, said_words = _split_amounts(said)
    known |= {(float(c + y), False) for y in _SHORT_YEAR.findall(said) for c in ("19", "20")}
    missing = [f"{value:g}{'%' if percent else ''}" for value, percent in sorted(wanted - known)]
    stems = {_stem(w) for w in said_words}
    terms = find_terms(said, in_list=True)
    # "k8s" said and "Kubernetes" written: the same tool under another name.
    same = {t for name in find_terms(text, in_list=True) & terms for form in variants(name)
            for t in tokens(form)}  # fmt: skip

    def typed_wrong(word: str) -> bool:
        return len(word) >= 5 and any(
            w[0] == word[0]
            and abs(len(w) - len(word)) <= 2
            and not is_known(w)
            and SequenceMatcher(None, word, w).ratio() >= TYPO
            for w in set(said_words)
        )

    for word in dict.fromkeys(words):
        if word in _SMALL or word in same or _stem(word) in stems or typed_wrong(word):
            continue
        missing.append(word)
    return missing


def answer_sources(answer: Answer) -> list[str]:
    return [answer.text, answer.what, answer.scale, answer.when, answer.where]


def check_draft(text: str, answer: Answer) -> list[str]:
    """Problems with a drafted line for this answer; empty means it passes the code checks."""
    problems = [
        f"wording stronger than the answer level: {w}" for w in level_violations(text, answer.level)
    ]
    problems += [
        f"number not in the answer: {n}" for n in unsupported_numbers(text, answer_sources(answer))
    ]
    return problems


# ---------------------------------------------------------------------------
# Stage 4: full verifier (PLAN 5.4, 12.3)


Layer = Literal["code", "nli", "llm"]
_YEAR = re.compile(r"\b(19\d{2}|20\d{2})\b")


@dataclass
class Verdict:
    ok: bool
    layer: Layer
    reason: str = ""


def code_check(
    line: str, sources: Iterable[str], companies: Iterable[str] = (), level: str | None = None
) -> list[str]:
    """Layer 1: every number, year and skill in the line appears in its sources (synonyms
    allowed); no company name outside the sources; wording within the answer level."""
    texts = [s for s in sources if s]
    joined = " ".join(texts)
    problems = [
        f"number not in its facts: {n}"
        for n in unsupported_numbers(line, texts)
        if not _YEAR.fullmatch(n)  # years are checked as dates below
    ]
    years = set(_YEAR.findall(joined))
    problems += [f"date not in its facts: {y}" for y in _YEAR.findall(line) if y not in years]
    known_terms = find_terms(joined, in_list=True)
    problems += [f"skill not in its facts: {t}" for t in sorted(find_terms(line) - known_terms)]
    norm_joined = normalise(joined)
    for company in companies:
        if (
            company
            and normalise(company) in normalise(line)
            and normalise(company) not in norm_joined
        ):
            problems.append(f"company not in its facts: {company}")
    if level is not None:
        problems += [
            f"wording stronger than the answer level: {w}" for w in level_violations(line, level)
        ]
    return problems


class NLIModel(Protocol):
    def probabilities(self, premise: str, hypothesis: str) -> dict[str, float]:
        """{"entailment": p, "neutral": p, "contradiction": p}"""
        ...


class OnnxNLI:
    """Cross-encoder NLI on ONNX Runtime; label order from the model's config."""

    def __init__(self, session: Any, tokenizer: Any, labels: list[str], name: str = "nli") -> None:
        self.session = session
        self.tokenizer = tokenizer
        self.labels = [label.lower() for label in labels]
        self.name = name
        self.input_names = {i.name for i in session.get_inputs()}
        tokenizer.enable_truncation(max_length=512)

    def probabilities(self, premise: str, hypothesis: str) -> dict[str, float]:
        import numpy as np

        enc = self.tokenizer.encode(premise, hypothesis)
        feeds = {
            "input_ids": np.array([enc.ids], dtype=np.int64),
            "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
        }
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.array([enc.type_ids], dtype=np.int64)
        (logits,) = self.session.run(None, feeds)
        row = [float(x) for x in logits[0]]
        peak = max(row)
        exps = [math.exp(x - peak) for x in row]
        total = sum(exps)
        probs = {label: e / total for label, e in zip(self.labels, exps, strict=True)}
        return {k: probs.get(k, 0.0) for k in ("entailment", "neutral", "contradiction")}


def load_nli(name: str) -> OnnxNLI:
    """Load a registered NLI model offline (raises ModelMissing if not installed)."""
    import json as _json

    from core.models.loader import load_onnx_session, load_tokenizer, resolve

    folder = resolve(name)
    config = _json.loads((folder / "config.json").read_text(encoding="utf-8"))
    id2label = config.get("id2label") or {}
    labels = [id2label[str(i)] if str(i) in id2label else id2label[i] for i in range(len(id2label))]
    return OnnxNLI(load_onnx_session(name), load_tokenizer(name), labels, name=name)


class SupportReply(BaseModel):
    supported: bool


def premise_text(sources: Iterable[str]) -> str:
    return " ".join(s.strip().rstrip(".") + "." for s in sources if s and s.strip())


async def verify_line(
    line: str,
    sources: Sequence[str],
    llm: LLMClient,
    *,
    nli: NLIModel | None = None,
    nli_pass: float = 0.80,
    nli_fail: float = 0.50,
    companies: Sequence[str] = (),
    level: str | None = None,
) -> Verdict:
    """Three layers, cheapest first. NLI switched off (None): the model checks every line that
    passes the code check (R24)."""
    problems = code_check(line, sources, companies, level)
    if problems:
        return Verdict(False, "code", problems[0])
    premise = premise_text(sources)
    if nli is not None:
        with tracing.span("nli"):
            probs = nli.probabilities(premise, line)
        if probs["entailment"] >= nli_pass:
            return Verdict(True, "nli")
        if probs["contradiction"] >= nli_fail:
            return Verdict(False, "nli", "the line contradicts its facts")
    messages = build_messages("verify_line", {"cv_text": premise, "line": line})
    try:
        reply = await llm.chat("verify_line", messages, SupportReply, 0.0, max_output_tokens=32)
    except LLMError:
        return Verdict(False, "llm", "the check could not run")
    assert isinstance(reply, SupportReply)
    return Verdict(reply.supported, "llm", "" if reply.supported else "not supported by its facts")
