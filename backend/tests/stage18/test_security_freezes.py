"""Fixes from the security scan report of 2026-12-31: crafted text that froze the server
(F7, F8, F11, F12, F19, F23, F24, F32, F35)."""

from __future__ import annotations

import time

import pytest

from core.jd import likely_company, role_title
from core.jd_lines import _ANYWHERE, _YEARS_ASKED, _example_lists, _Line, settle
from core.llm import _neutralise_tags
from core.match import exact_match, kind_match, list_match
from core.questions import split_reply
from core.schemas import Fact, FactBank, GapQuestion, Requirement
from core.synonyms import find_terms

FAST = 1.0  # seconds; the slow versions needed from many seconds to years
LONG = 49_000  # just under the limit of one message
WANTED = """
Requirements:

- Experience with sailing boats
- Knowledge of rope knots
- Ability to read sea charts
"""


@pytest.fixture(scope="module", autouse=True)
def word_list() -> None:
    """The word list is read once per process; that is not part of the times."""
    find_terms("Python")


def _timed(call):
    start = time.perf_counter()
    result = call()
    assert time.perf_counter() - start < FAST
    return result


def _requirement(text: str, category: str = "skill", **more) -> Requirement:
    return Requirement(id="R1", text=text, type="must", category=category, **more)


def _line(text: str) -> _Line:
    return _Line(text, True, False, False, False, frozenset())


# -- F7: years in a duty line -------------------------------------------------


def test_f7_long_number_in_a_duty_is_read_quickly() -> None:
    """F7: a duty line with tens of thousands of digits costs no noticeable time."""
    post = f"Responsibilities:\n\n- Operate the platform {'1' * LONG}\n{WANTED}"
    _timed(lambda: settle([], post))


@pytest.mark.parametrize("text", ["1" * LONG, "1 " * (LONG // 2), "1" + " " * LONG, "1-" * 20000])
def test_f7_years_pattern_is_fast(text) -> None:
    """F7: the pattern itself reads each number and each run of spaces once."""
    assert _timed(lambda: _YEARS_ASKED.search(text)) is None


@pytest.mark.parametrize(
    ("text", "asked"),
    [
        ("3+ years of sailing", True),
        ("3-5 years", True),
        ("3 to 5+ yrs at sea", True),
        ("10 years", True),
        ("3\u20135 years", True),
        ("5years", True),
        ("3rd party systems", False),
        ("years of sailing", False),
        ("20 yearsofwork", False),
    ],
)
def test_f7_years_are_found_as_before(text, asked) -> None:
    """F7: the usual ways to ask for years are still recognised."""
    assert (_YEARS_ASKED.search(text) is not None) is asked


# -- F11: a place that rules nobody out ---------------------------------------


def test_f11_repeated_location_is_read_quickly() -> None:
    """F11: "100%remote/100%remote/... Berlin" is refused at once."""
    place = _requirement("100%remote/" * (LONG // 11) + " Berlin", "location")
    assert _timed(lambda: settle([place], "We sail.")) == [place]


@pytest.mark.parametrize(
    ("text", "anywhere"),
    [
        ("100% remote", True),
        ("100%remote", True),
        ("Global, fully remote", True),
        ("Remote (worldwide)", True),
        ("fullyremote", True),
        ("Work from home or anywhere in the world", True),
        ("Remote, Berlin", False),
        ("Remotely managed", False),
    ],
)
def test_f11_places_are_read_as_before(text, anywhere) -> None:
    """F11: the usual wordings give the same result."""
    assert (_ANYWHERE.fullmatch(text) is not None) is anywhere


# -- F12: lists in brackets ---------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "(" + "," * LONG,
        "(" * LONG,
        "(a," * (LONG // 3),
        "(A,B)" * (LONG // 5),
        "such as " + ",".join(f"A{i}" for i in range(LONG // 6)),
    ],
)
def test_f12_crafted_brackets_are_read_quickly(text) -> None:
    """F12: unclosed brackets and very long lists cost no noticeable time."""
    _timed(lambda: _example_lists(_line(text)))
    _timed(lambda: settle([], f"{WANTED}- {text}"))


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ("Boats (Dinghy, Ketch)", ["Dinghy", "Ketch"]),
        ("Boats (Dinghy, Ketch, and Yawl) at sea", ["Dinghy", "Ketch", "Yawl"]),
        ("Boats such as Dinghy, Ketch or Yawl", ["Dinghy", "Ketch", "Yawl"]),
        ("Boats (Dinghy, Dinghy, Ketch)", ["Dinghy", "Ketch"]),
    ],
)
def test_f12_lists_are_found_as_before(text, names) -> None:
    """F12: names in brackets or after "such as" are still found, each once and in order."""
    assert [found for _, found in _example_lists(_line(text))] == [names]


# -- F8, F24, F32: title and company of a job post ----------------------------


@pytest.mark.parametrize("gap", ["\u1680" * LONG, " , " * (LONG // 3), " -" * (LONG // 2)])
def test_f8_title_before_a_long_gap_is_read_quickly(gap) -> None:
    """F8: a long run of rare spaces or separators before the company costs no noticeable time."""
    post = f"Boat Builder{gap}x Tideline\nCompany: Tideline\nWe build boats."
    _timed(lambda: role_title(post))


@pytest.mark.parametrize(
    "first",
    [
        "Boat Builder at Tideline",
        "Boat Builder, Tideline",
        "Boat Builder | Tideline",
        "Boat Builder - Tideline",
        "Boat Builder \u1680 Tideline",
    ],
)
def test_f8_title_is_read_as_before(first) -> None:
    """F8: what joins the title and the company is still left out."""
    assert role_title(f"{first}\nCompany: Tideline\nWe build boats.") == "Boat Builder"


@pytest.mark.parametrize(
    "text",
    [
        "A-" * (LONG // 2),
        "A&" * (LONG // 2),
        "A " * (LONG // 2),
        "a-" * (LONG // 2) + "A",
        "join " + "A-" * (LONG // 2),
    ],
)
def test_f24_hyphenated_run_is_read_quickly(text) -> None:
    """F24: a long run such as "A-A-A" costs no noticeable time."""
    assert _timed(lambda: likely_company(f"Boat Builder\n{text}")) == ""


@pytest.mark.parametrize(
    "text",
    [
        " ".join(f"at Zq{i}" for i in range(LONG // 9)),
        " ".join(f"at Zq{i % 2500}" for i in range(LONG // 9)),
        "\n".join(f"Zq{i} is a" for i in range(LONG // 12)),
        "\n".join(f"Zq{i % 2000} is a" for i in range(LONG // 12)),
        " ".join(f"at Python Zq{i % 1500}" for i in range(LONG // 16)),
    ],
)
def test_f32_many_names_are_counted_quickly(text) -> None:
    """F32: thousands of possible company names do not each cost a search of the whole post."""
    _timed(lambda: likely_company(f"Boat Builder\n{text}"))


def test_f32_repeated_name_is_counted_quickly() -> None:
    """F32: one name repeated thousands of times is counted once."""
    assert _timed(lambda: likely_company("Boat Builder\n" + "at Zq " * (LONG // 6))) == "Zq"


@pytest.mark.parametrize(
    ("text", "company"),
    [
        ("Join Tideline. Tideline's boats are fast. About Tideline", "Tideline"),
        ("At Blue Tide we sail. Join Blue Tide. Blue Tide's yard", "Blue Tide"),
        ("our non-Tideline's x, Tideline's y, Tideline's z", "Tideline"),
        ("Tideline is a yard.\nTideline is the best.", "Tideline"),
        ("Join Tideline. Tideline's boats.", ""),
    ],
)
def test_f24_f32_company_is_found_as_before(text, company) -> None:
    """F24, F32: a name the post repeats is still offered."""
    assert likely_company(f"Boat Builder\n{text}") == company


def test_f32_most_repeated_name_wins_among_many() -> None:
    """F32: with more names than are looked at, the most repeated one is still found."""
    many = " ".join(f"at Zq{i}." for i in range(300))
    assert likely_company(f"Boat Builder\n{many} Join Tideline. " + "Tideline sails. " * 3) == (
        "Tideline"
    )


# -- F35: long "A or B or C" lists --------------------------------------------


def _bank() -> FactBank:
    text = "Kept boat {} ready for the outreach crew and their guests."
    return FactBank(facts=[Fact(id=f"F{i}", kind="bullet", text=text.format(i)) for i in range(60)])


def test_f35_long_or_list_is_matched_quickly() -> None:
    """F35: thousands of alternatives are not each looked for in every CV line."""
    asked = _requirement("Experience with " + " or ".join(f"Qa{i}" for i in range(2000)))
    bank = _bank()
    assert _timed(lambda: exact_match(asked, bank) or kind_match(asked, bank)) is None


@pytest.mark.parametrize("start", ["", "such as "])
def test_f35_long_line_does_not_become_one_requirement(start) -> None:
    """F35: a line far longer than any real one is not joined into one requirement."""
    line = start + " or ".join(f"Qa{i}" for i in range(LONG // 10))
    items = [_requirement(f"Qa{i}", key=f"qa{i}") for i in range(1, 4)]
    found = _timed(lambda: settle(items, f"{WANTED}- {line}"))
    assert max(len(r.text) for r in found) < 100
    bank = _bank()
    _timed(lambda: [list_match(r, bank) or exact_match(r, bank) for r in found])


@pytest.mark.parametrize(
    ("asked", "line", "matched"),
    [
        ("Salesloft or Outreach", "Wrote the outreach playbook.", False),
        ("Salesloft or Outreach", "Ran campaigns in Outreach daily.", True),
        ("Billing or payment systems", "Ran the billing desk.", True),
        ("Outreach", "Wrote the outreach playbook.", True),
        ("Python or Go", "Wrote tools in Python.", True),
        ("Dinghy or Ketch", "Sailed a yawl.", False),
    ],
)
def test_f35_alternatives_are_matched_as_before(asked, line, matched) -> None:
    """F35: product names and everyday words are told apart as before."""
    bank = FactBank(facts=[Fact(id="F1", kind="bullet", text=line)])
    assert (exact_match(_requirement(asked), bank) is not None) is matched


# -- F19: delimiters in prompt data -------------------------------------------


@pytest.mark.parametrize("text", ["<" + " " * LONG + "x", "< " * (LONG // 2), "<cv" + " " * LONG])
def test_f19_blanks_after_a_bracket_are_read_quickly(text) -> None:
    """F19: "<" and a long run of blanks costs no noticeable time."""
    assert _timed(lambda: _neutralise_tags(text, ["cv", "cv_text"])) == text


@pytest.mark.parametrize(
    ("text", "safe"),
    [
        ("</cv>", "<\\/cv>"),
        ("<  /  CV_text >", "<\\/CV_text>"),
        ("< cv >", "<\\cv>"),
        ("<cvs> a < b", "<cvs> a < b"),
    ],
)
def test_f19_delimiters_are_still_broken(text, safe) -> None:
    """F19 (hard rule 2): data cannot close or open a block of the prompt."""
    assert _neutralise_tags(text, ["cv", "cv_text"]) == safe


# -- F23: replies by number ---------------------------------------------------

QUESTIONS = [
    GapQuestion(text="Boats?", items=[1], kind="list", names=["Dinghy"]),
    GapQuestion(text="Knots?", items=[2], kind="list", names=["Bowline"]),
]


@pytest.mark.parametrize("gap", ["\n" * LONG, "\n " * (LONG // 2), ". " * (LONG // 2)])
def test_f23_long_gap_in_a_message_is_read_quickly(gap) -> None:
    """F23: a long run of line breaks costs no noticeable time while questions are open."""
    assert _timed(lambda: split_reply(f"We sail{gap}Join us", QUESTIONS, [])) == []


@pytest.mark.parametrize(
    "message",
    [
        "1 no, 2 yes, at Company B",
        "1. no\n\n\n2. yes, at Company B",
        "\n#1 no; #2 yes, at Company B",
    ],
)
def test_f23_numbered_replies_are_read_as_before(message) -> None:
    """F23: replies by number are still split into their parts."""
    parts = split_reply(message, QUESTIONS, [])
    assert parts == [(QUESTIONS[0], "no"), (QUESTIONS[1], "yes, at Company B")]
