"""Clearer partial items (2026-12-21)."""

from __future__ import annotations

from conversation.rules import partial_items
from core.gaps import GapItem, short_name
from core.results import build_view, render
from core.schemas import Match
from core.score import compute_score
from tests.stage2.helpers import req
from tests.stage13.test_matching import _cv


def test_s13_t20_a_partial_item_shows_its_line_and_the_reason() -> None:
    """S13-T20: the quote and the note, never the note alone."""
    reqs = [req("R1", "Understanding of concurrency")]
    quote, note = "Moved heavy work to background queues.", "Your CV hints at this."
    match = Match(requirement_id="R1", status="partial", evidence=quote, note=note)
    text = render(build_view(reqs, [match], compute_score(reqs, [match]), _cv()))
    assert quote in text and note in text


def test_s13_t20_questions_read_like_questions() -> None:
    """S13-T20: "Does that cover object-oriented programming?"; many items, one message."""
    names = {
        "Solid knowledge of object-oriented programming concepts": "object-oriented programming",
        "Understanding of basic networking concepts": "networking",
        "Familiarity with Linux/Unix-based development environments": "Linux/Unix-based "
        "development environments",
        "Team leadership": "Team leadership",
        "Concepts": "Concepts",
    }
    assert {k: short_name(k) for k in names} == names
    item = GapItem(9, req("R1", "Understanding of concurrency"), "partial", evidence="Queues.")
    assert item.question() == '9. Your CV shows "Queues.". Does that cover concurrency?'
    message = partial_items([9, 10, 12])
    assert message.startswith("Items 9, 10 and 12 are partly") and '"9 yes"' in message
