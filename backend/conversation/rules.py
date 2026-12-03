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
_TRACKED_REFUSE = re.compile(
    r"\b(don'?t|do not|no)\b.*\b(accept|keep)\b.*\btracked changes\b", re.I
)
_TITLE = re.compile(r"\b(job )?title\b", re.I)


def refuses_tracked_changes(text: str) -> bool:
    return bool(_TRACKED_REFUSE.search(text))


def is_title_change(text: str) -> bool:
    return bool(_TITLE.search(text)) and bool(
        re.search(r"\b(change|rename|make|call|was|is)\b", text, re.I)
    )
