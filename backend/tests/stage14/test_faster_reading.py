"""S14-T19: reading a CV and a long job post costs less model time. Invented text."""

from __future__ import annotations

import pytest

from core.extract import SECTION_REPLIES
from core.jd import OUTLINE_LINE_WORDS, _outline, check
from tests.conftest import FakeLLM


@pytest.mark.parametrize(
    ("section", "fields"),
    [
        ("experience", ["title", "company", "start", "end"]),
        ("education", ["institute", "degree", "result", "year"]),
        ("skills", ["name"]),
    ],
)
def test_s14_t19_each_section_asks_only_for_its_fields(section, fields) -> None:
    """All of them are required: when the model could leave fields out, it lost universities."""
    (line,) = SECTION_REPLIES[section].model_json_schema()["$defs"].values()
    assert line["required"] == list(line["properties"]) == ["address", "kind", *fields]


async def test_s14_t19_a_long_post_is_checked_by_its_outline() -> None:
    filler = "We care about calm releases and " + "very " * 40 + "clear writing."
    lines = ["Backend Engineer, Example Ltd", *[filler] * 10, "Requirements", "- Python"]
    long = "\n".join(lines)
    seen = _outline(long).split("\n")
    assert len(seen) == len(lines) and seen[0] == lines[0] and seen[-1] == "- Python"
    assert all(len(line.split()) <= OUTLINE_LINE_WORDS + 1 for line in seen)
    short = "\n".join(lines[:4])
    assert _outline(short) == short
    fake = FakeLLM().queue("jd_check", {"multiple": False, "titles": ["Backend Engineer"]})
    assert (await check(long, fake)).status == "ok"
    (call,) = fake.calls_for("jd_check")
    assert "very very very very very very very very" not in call.messages[-1]["content"]
