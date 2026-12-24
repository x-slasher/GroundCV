"""Does a reworded sentence still say what the fixed one says? Checked in code (hard rules 1
and 9) before the model's wording is shown (docs/TASKS.md, task 4)."""

from __future__ import annotations

import re
from collections.abc import Sequence

from core.synonyms import find_terms, normalise

MAX_ACK_WORDS = 60
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_NO = re.compile(
    r"\b(?:no|not|never|without|none|out|won['’]?t|don['’]?t|haven['’]?t|didn['’]?t|isn['’]?t)\b",
    re.I,
)
_CAPITAL = re.compile(r"(?<![.!?:]\s)(?<!^)\b[A-Z][\w+#.-]*\w")


def keeps_the_facts(
    text: str, facts: str, yes: Sequence[str], no: Sequence[str], message: str = ""
) -> bool:
    """The reworded acknowledgement says what `facts` says: every name and number, each no as a
    no and each yes apart from it, and no name, number or question of its own (hard rule 1)."""
    if not text or "?" in text or len(text.split()) > MAX_ACK_WORDS:
        return False
    if set(_NUMBER.findall(facts)) != set(_NUMBER.findall(text)):
        return False
    source = f"{facts}\n{message}"
    if find_terms(text) - find_terms(source, in_list=True):
        return False
    known = normalise(source)
    if any(normalise(w) not in known for w in _CAPITAL.findall(text) if len(w) > 1):
        return False
    parts = [normalise(s) for s in re.split(r"(?<=[.!;])\s+", text)]
    refusing = [normalise(s) for s in re.split(r"(?<=[.!;])\s+", text) if _NO.search(s)]
    for name in map(normalise, no):
        about = [p for p in parts if name in p]
        if not about or any(p not in refusing for p in about):
            return False
    return all(any(name in p and p not in refusing for p in parts) for name in map(normalise, yes))
