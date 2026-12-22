"""Conversation policy (PLAN 7.4, DECISIONS 28, R10, R52): fixed replies for uploads, links,
title changes, unrelated messages and analysis-only CVs. Career questions go to the `career`
tool, which verifies every claim about the person (R55, hard rule 1)."""

from __future__ import annotations

import re

PDF_REPLY = (
    "Thanks! I work with Word files so I can edit your CV safely. Could you upload the .docx "
    "version instead?"
)
OTHER_FILE_REPLY = "I can only read CVs as .docx files. Could you upload your CV in that format?"
URL_REPLY = "I can't open links. Please paste the text of the job post here."
TITLE_REPLY = "I keep job titles exactly as they are in your CV, so I won't change that one."
REDIRECT_REPLY = "I can only help with your CV and job applications. Want to work on one?"
NEED_CV_REPLY = "Got the job post. Now upload your CV as a .docx file and I'll compare them."
NEED_JD_REPLY = "Got your CV. Now paste the job post and I'll compare them."
UNSUPPORTED_EDIT = (
    "I can only add things you've done. Where and when did you do that? I'll note it first, "
    "then add it."
)
NEW_SECTION_REPLY = (
    "I only edit the sections your CV already has, so I won't add a new one. I can add a line "
    "to an existing section if you tell me what you did."
)
OUT_OF_SCOPE_REPLY = (
    "I can't make that change. I can remove or reword a line I added, drop a bullet, keep or "
    "drop an extra page, change the file format, or fix a date or company."
)
AGENT_FALLBACK = (
    "I couldn't make that change. I can remove or reword a line I added, drop a bullet, keep or "
    "drop an extra page, change the file format, or fix a date or company."
)
ANALYSIS_ONLY = (
    "Your CV's layout can't be edited safely, so I can't make a tailored file for it. Your "
    "score, the gap questions, a cover letter and an email all still work."
)
TRACKED_NO = (
    "OK, I won't accept the tracked changes, so I'll leave your file as it is. The score and "
    "gaps still apply, and I can write a cover letter or an email."
)


_REFUSAL = re.compile(r"\b(don'?t|do not|no)\b", re.I)
_ACCEPT = re.compile(r"\b(accept|keep)\b", re.I)
_TRACKED = re.compile(r"\btracked changes\b", re.I)
_TITLE = re.compile(r"\b(job )?title\b", re.I)


def refuses_tracked_changes(text: str) -> bool:
    """True for "don't accept the tracked changes": the three parts in this order on one line.
    Checked part by part, so the time stays proportional to the length of a long message."""
    for line in text.split("\n"):
        refusal, tracked = _REFUSAL.search(line), list(_TRACKED.finditer(line))
        if refusal and tracked and _ACCEPT.search(line, refusal.end(), tracked[-1].start()):
            return True
    return False


def is_title_change(text: str) -> bool:
    return bool(_TITLE.search(text)) and bool(
        re.search(r"\b(change|rename|make|call|was|is)\b", text, re.I)
    )


_LETTER = r"(?:the|my|that|this)\s+(?:cover\s+)?(?:letter|e-?mail)\b"
_LETTER_EDIT = re.compile(
    rf"\b(?:change|edit|shorten|lengthen|reword|tweak|adjust|fix|improve|soften)\s+{_LETTER}"
    rf"|\bmake\s+{_LETTER}\s+(?:sound\s+)?(?:a\s+(?:bit|little)\s+)?(?:more|less|better|\w+er)\b",
    re.I,
)


def is_letter_edit(text: str) -> bool:
    """ "make the cover letter warmer": a change to a letter, which the app can't do yet. Writing
    a new one instead would look like the change was made."""
    return bool(_LETTER_EDIT.search(text))


HOW_TO_EDIT = (
    'I haven\'t changed anything yet. Say "change 1 to ..." or "remove 1", with the number of the '
    'line, or "approve" if they\'re fine.'
)
_EXPERIENCE = re.compile(
    r"\bi(?:'ve| have)?\s+(?:also\s+)?"
    r"(?:used|worked|built|led|ran|wrote|managed|did|done|know|set up)\b",
    re.I,
)


def tells_experience(text: str) -> bool:
    """ "I also used Splunk at Company A": new experience, not a change to the lines shown."""
    return bool(_EXPERIENCE.search(text))
