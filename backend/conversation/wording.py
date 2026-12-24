"""What the assistant says around the results, the answers and the finished CV.

Built in code from what was found and said (rule 9), so it is exact and instant. Replies name
the things they are about instead of listing item numbers, ask about the few items that matter
most, and never repeat a question that was already asked.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence

from core.schemas import GapQuestion, ResultItem, ResultsView
from core.tools import MAX_CONFIRM, build_questions, plain_name, same_ask

MAX_STRENGTH_WORDS = 5
SHOWN = 3  # names listed in one sentence before "and N more"


def and_list(names: Sequence[str], limit: int = SHOWN, word: str = "and") -> str:
    """ "a", "a and b", "a, b and c", "a, b and 4 more"."""
    names = list(dict.fromkeys(names))
    if len(names) > limit:
        return f"{', '.join(names[:limit])} {word} {len(names) - limit} more"
    if len(names) < 2:
        return "".join(names)
    joint = f", {word} " if any(" and " in n or " or " in n for n in names) else f" {word} "
    return ", ".join(names[:-1]) + joint + names[-1]


def _names(items: Sequence[ResultItem]) -> list[str]:
    return [plain_name(i.text) for i in items]


def _must_first(items: Sequence[ResultItem]) -> list[ResultItem]:
    return sorted(items, key=lambda i: (i.type != "must", i.number))


def _fit(score: float) -> str:
    if score >= 8:
        return "This is a strong fit."
    if score >= 6:
        return "This is a good fit, with a few gaps."
    if score >= 4:
        return "This is a moderate fit."
    return "This is a weak fit on paper."


_YEARS_SHOWN = re.compile(r"about (\d+(?:\.\d+)?) years of work; the job asks for (\d+\+?)")


def _verdict(view: ResultsView) -> str:
    matched, partial, missing = (view.group(g) for g in ("matched", "partial", "missing"))
    total = len(matched) + len(partial) + len(missing)
    text = (
        f"{_fit(view.score or 0)} Your CV fully shows {len(matched)} of the {total} "
        f"thing{'' if total == 1 else 's'} I scored"
    )
    if partial:
        text += f" and partly shows {len(partial)}"
    text += "."
    if matched:
        names = _names(_must_first(matched))
        names.sort(key=lambda n: len(n.split()) > MAX_STRENGTH_WORDS)  # long duties last
        text += f" Your strongest points are {and_list(names)}."
    for item in view.group("other"):
        years = _YEARS_SHOWN.search(item.note)
        if years and item.status == "matched":
            text += f" You have about {years[1]} years of experience; they ask for {years[2]}."
            break
    return text


def _blockers(view: ResultsView, told_no: Collection[int]) -> str:
    """The must-haves the CV doesn't show, each named once."""
    items: list[ResultItem] = []
    for item in _must_first(view.group("missing")):
        if item.number not in told_no and not any(same_ask(item, i) for i in items):
            items.append(item)
    musts = [i for i in items if i.type == "must"]
    names = and_list(_names(musts or items))
    if len(musts) == 1:
        return f"The real blocker is {names}: it's a must-have, and your CV doesn't show it."
    if musts:
        return f"The real blockers are {names}: they're must-haves, and your CV doesn't show them."
    if items:
        return f"No must-have is missing outright. The gaps are nice-to-haves: {names}."
    return ""


def opening(
    view: ResultsView,
    told_no: Collection[int] = (),
    can_build: bool = True,
) -> tuple[str, list[GapQuestion]]:
    """The message after the score card, and the questions in it: a verdict, what stands in the
    way, then a few specific questions. `told_no`: items the user said no to in an earlier job,
    which are not asked again."""
    paragraphs = []
    if view.score is not None:
        paragraphs.append(_verdict(view))
    if blockers := _blockers(view, told_no):
        paragraphs.append(blockers)
    questions = build_questions(view, skip=told_no)
    asked = {n for q in questions for n in q.items}
    if questions:
        weak = view.score is not None and view.score < 6
        start = "If you want to go for it" if weak else "To get the most out of your CV"
        lead_in = f"{start}, answer {'this' if len(questions) == 1 else 'these'} first:"
        rows = [f"{n}. {q.text}" for n, q in enumerate(questions, 1)]
        paragraphs.append(lead_in + "\n" + "\n".join(rows))
        tail = "Short answers are fine. If it's a yes, tell me where and what it was for."
        core = [str(n) for n, q in enumerate(questions, 1) if q.kind == "tool"]
        if weak and core:
            both = "the answer to 1 is" if len(core) == 1 else "1 and 2 are both"
            tail += f" If {both} no, I'd put jobs that match you better first."
        paragraphs.append(tail)
    left = [i for i in view.group("partial") if i.number not in {*told_no, *asked}]
    if len(left) > MAX_CONFIRM:
        paragraphs.append(
            f"{len(left)} more are partly there, such as {and_list(_names(_must_first(left)), 2)}. "
            "The list shows the line I found for each. If you've done more than that line says, "
            "tell me."
        )
    known = [i for i in view.items if i.number in told_no]
    if known:
        paragraphs.append(
            f"You told me before that you don't have {and_list(_names(known))}, so I won't ask "
            "again."
        )
    if other := view.group("other"):
        them = "it" if len(other) == 1 else "them"
        shown = _names([i for i in other if i.status == "matched"])
        rest = _names([i for i in other if i.status != "matched"])
        said = [f"{and_list(shown)}, which your CV shows"] if shown else []
        said += [f"{and_list(rest)}, which it doesn't fully show"] if rest else []
        paragraphs.append(
            f"The job also asks for {'; and '.join(said)}. I left {them} out of the score. "
            f"Should I count {them}?"
        )
    if can_build:
        paragraphs.append(
            ("Or say " if questions or left else "Say ")
            + '"go ahead" and I\'ll tailor your CV with what it already shows.'
        )
    return "\n\n".join(paragraphs), questions


def next_question(
    view: ResultsView,
    remaining: Collection[int],
    asked_before: Collection[int],
    asked: Sequence[GapQuestion] = (),
) -> tuple[str, GapQuestion | None]:
    """The one next step while gaps are open: the numbered questions not answered yet, else the
    question that would help most among the items not asked about, else a plain invitation."""
    waiting = [str(n) for n, q in enumerate(asked, 1) if not q.answered]
    if len(waiting) == 1:  # said again, so nobody has to scroll up for "question 1"
        text = next(q.text for q in asked if not q.answered)
        return f'One question is left: {text} Or say "go ahead" and I\'ll tailor your CV.', None
    if waiting:
        which = (
            "My questions above are"
            if len(waiting) == len(asked) > 1
            else f"Question{'' if len(waiting) == 1 else 's'} {and_list(waiting, limit=9)} "
            f"{'is' if len(waiting) == 1 else 'are'}"
        )
        return f'{which} still open. Answer any of them, or say "go ahead" and ' + (
            "I'll tailor your CV."
        ), None
    questions = build_questions(view, skip=asked_before, only=remaining)
    if not questions:
        return (
            "If there's anything else on the list you've done, tell me. Otherwise say \"go "
            "ahead\" and I'll tailor your CV.",
            None,
        )
    return f'{questions[0].text} Or say "go ahead" and I\'ll tailor your CV.', questions[0]


def noted(yes: Sequence[str], no: Sequence[str], skipped: Sequence[str] = ()) -> str:
    """What was understood from an answer, by name."""
    parts = []
    if yes:
        parts.append(f"Got it, I've noted {and_list(yes)}.")
    if no:
        parts.append(f"{'' if yes else 'OK, noted: '}I won't claim {and_list(no, word='or')}.")
    if skipped:
        parts.append(f"I'll skip {and_list(skipped)}.")
    return " ".join(parts)


def counted(items: Sequence[ResultItem]) -> str:
    """What counting the extra requirements did: which the CV covers and which it doesn't."""
    if not items:
        return "They're already in your score."
    size = len(items)
    start = {1: "Done, it counts now.", 2: "Done, both count now."}.get(
        size, f"Done, all {size} count now."
    )
    covered = _names([i for i in items if i.status == "matched"])
    partly = _names([i for i in items if i.status == "partial"])
    absent = _names([i for i in items if i.status == "missing"])
    said = []
    if covered:
        said.append(f"covers {and_list(covered)}")
    if partly:
        said.append(f"partly covers {and_list(partly)}")
    if absent:
        said.append(f"doesn't show {and_list(absent, word='or')}")
    return f"{start} Your CV {', but '.join(said) if len(said) == 2 else ', '.join(said)}."


def score_line(before: float | None, after: float | None) -> str:
    if after is None:
        return ""
    if before is None:
        return f"Your score is now {after:g}/10."
    if before == after:
        return f"Your score stays at {after:g}/10."
    return f"Your score is now {after:g}/10, {'up' if after > before else 'down'} from {before:g}."


SCORE_QUESTION = re.compile(
    r"\b(?:why|how)\b[^.?!]*\b(?:score|rating|\d+(?:\.\d)?\s*/\s*10)\b"
    r"|\bwhy\s+(?:is|was|did|has)\s+(?:it|this|that)\b[^.?!]*\b(?:low|lower|bad|higher|high|better|down|drop|dropped)\b"
    r"|\b(?:give|provide|tell|show|what'?s|what\s+is)\b[^.?!]*\b(?:my|the|a)\s+(?:\w+\s+)?"
    r"(?:score|rating)\b(?!\s+\w*(?:range|system))"
    r"|\b(?:score|rate)\s+(?:me|my\s+cv|it)\b"
    r"|\b(?:explain|improve|raise|increase)\b[^.?!]*\bscore\b",
    re.I,
)


_MORE = re.compile(r"\b(?:letter|e-?mail|go ahead|remove|change|add|count|used|worked)\b", re.I)


def asks_score(text: str) -> bool:
    """A short message that only asks about the score."""
    return len(text.split()) <= 15 and bool(SCORE_QUESTION.search(text)) and not _MORE.search(text)


def explain_score(view: ResultsView, told_no: Collection[int] = ()) -> str:
    """Why the score is what it is, from the list on screen. `told_no`: items the user already
    said no to, which are named but not asked about again."""
    if view.score is None:
        return view.reason
    matched, partial = view.group("matched"), view.group("partial")
    missing = _must_first(view.group("missing"))
    shown = [f"fully shows {len(matched)} of the {len(matched) + len(partial) + len(missing)} "]
    shown[0] += "things I counted"
    if partial:
        shown.append(f"partly shows {len(partial)} (half credit)")
    if missing:
        shown.append(f"doesn't show {len(missing)}")
    text = f"It's {view.score:g}/10. Your CV {and_list(shown)}. Must-haves weigh double."
    open_ones = [i for i in missing if i.number not in told_no]
    open_ones = [i for i in open_ones if i.type == "must"] or open_ones
    refused = [i for i in missing if i.number in told_no]
    if refused:
        text += f" You've told me you don't have {and_list(_names(refused), word='or')}."
    if open_ones:
        one = len(open_ones) == 1
        text += (
            f" The biggest lift{' would be' if one else 's would be'} "
            f"{and_list(_names(open_ones))}. If you've done "
            f"{'it' if one else 'any of that'}, tell me where and what, and I'll score it again."
        )
    elif missing:
        text += " Without that, the rest is about how well the CV shows what you do have."
    return text


_KINDS = (
    (re.compile(r'^Added: "'), "added {n} new line{s}"),
    (re.compile(r"^Added .* to your skills\.$"), "added {n} skill{s}"),
    (re.compile(r"^Changed "), "changed {n} line{s}"),
    (re.compile(r"^Rewrote your summary"), "rewrote your summary"),
    (re.compile(r"^Put the job's skills first"), "put the job's skills first"),
    (re.compile(r"^Removed: "), "removed {n} bullet{s}"),
    (re.compile(r"^Reordered "), "put the most relevant bullets first"),
)


def built(change_list: Sequence[str]) -> str:
    """One sentence on what is different in the finished CV."""
    done = []
    for pattern, words in _KINDS:
        n = sum(bool(pattern.match(line)) for line in change_list)
        if n:
            done.append(words.format(n=n, s="" if n == 1 else "s"))
    if not done:
        return (
            "I didn't find anything to change: I only add what you've told me, and there was "
            "nothing new to add. Tell me about something from the missing list and I'll build "
            "it again."
        )
    return f"I {and_list(done, limit=9)}."
