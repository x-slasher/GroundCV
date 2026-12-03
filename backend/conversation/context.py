"""Conversation context (Stage 5 item 3): the last 6 turns plus a session summary (score,
numbered items last shown, pending questions, proposed additions), and references such as
"the second one" or "item 4" resolved to item numbers."""

from __future__ import annotations

import re

from core.store.session import SessionState

MAX_TURNS = 6
ORDINALS = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "last": -1,
}
_ORDINAL = re.compile(rf"\bthe\s+({'|'.join(ORDINALS)})\s+(?:one|item|line|bullet)\b", re.I)
_NUMBERED = re.compile(r"\b(?:item|number|no\.?|#)\s*(\d+)\b", re.I)


def add_turn(state: SessionState, role: str, text: str) -> None:
    state.turns = [*state.turns, {"role": role, "text": text}][-MAX_TURNS:]


def resolve_numbers(text: str, last_numbers: list[int]) -> list[int]:
    """Item numbers a message refers to, in order: "item 4" -> 4; "the second one" -> the
    second number in the list last shown."""
    found: list[tuple[int, int]] = []
    for match in _NUMBERED.finditer(text):
        found.append((match.start(), int(match.group(1))))
    for match in _ORDINAL.finditer(text):
        index = ORDINALS[match.group(1).lower()]
        if last_numbers and (index == -1 or index <= len(last_numbers)):
            found.append((match.start(), last_numbers[index if index == -1 else index - 1]))
    return [n for _, n in sorted(found)]


def rewrite_references(text: str, last_numbers: list[int]) -> str:
    """Replace "the second one" with "item N" so later steps see plain numbers."""

    def swap(match: re.Match[str]) -> str:
        index = ORDINALS[match.group(1).lower()]
        if not last_numbers or (index != -1 and index > len(last_numbers)):
            return match.group(0)
        return f"item {last_numbers[index if index == -1 else index - 1]}"

    return _ORDINAL.sub(swap, text)


def summary(state: SessionState) -> str:
    """What the router sees about the session (no CV text)."""
    lines = [f"state: {state.conv_state}"]
    if state.score is not None and state.score.score is not None:
        lines.append(f"score: {state.score.score}")
    lines.append(
        f"cv: {'yes' if state.cv_path else 'no'}; job post: {'yes' if state.jd_text else 'no'}"
    )
    if state.view is not None:
        open_items = [
            f"{i.number}: {i.text} ({i.group})" for i in state.view.items if i.group != "matched"
        ]
        if open_items:
            lines.append("items: " + "; ".join(open_items[:20]))
    if state.proposals:
        lines.append(
            "proposed lines: " + "; ".join(f"{p.number}: {p.location}" for p in state.proposals)
        )
    if state.pending:
        lines.append(f"waiting for: {state.pending.get('kind')}")
    elif state.pending_followup:
        lines.append("waiting for: the answer to a follow-up question about a gap item")
    return "\n".join(lines)


def recent_turns(state: SessionState) -> str:
    return "\n".join(f"{t['role']}: {t['text'][:300]}" for t in state.turns[-MAX_TURNS:])
