"""Personal qualities (Stage 13): items such as "passion" or "attention to detail".

A CV cannot show them, so they are listed but not scored and not asked about (owner,
2026-12-20). Concrete ones that a CV line can show still count: team leadership, mentoring,
hiring, stakeholder communication. Decided in code (hard rule 9) from the wording, because the
model marks the same item `skill` in one job post and `soft` in the next.
"""

from __future__ import annotations

import re

from core.schemas import Requirement
from core.skill_kinds import GENERAL_WORDS
from core.synonyms import STOPWORDS, find_terms, normalise, tokens

# An attitude, whatever it is about: "passion for software", "willingness to learn".
_ATTITUDE = re.compile(
    r"""
      \bcurio(?:us|sity)\b
    | \bpassion(?:ate)?\b | \benthusias(?:m|tic)\b
    | \b(?:self[\s-]?)motivat(?:ed|ion)\b | \bmotivated\b | \bself[\s-]?starter\b
    | \battention\s+to\s+detail\b | \bdetail[\s-]oriented\b
    | \bmindset\b | \bteam\s+(?:player|spirit)\b | \bwork\s+ethic\b
    | \barticulate\b | \bcommunicator\b
    | \bwilling(?:ness)?\s+(?:and\s+ability\s+)?to\s+(?:\w+ly\s+)?(?:learn|explore|adapt)\b
    | \beager(?:ness)?\s+to\s+learn\b | \b(?:fast|quick)\s+learner\b
    | \bability\s+to\s+(?:\w+ly\s+)?learn\b
    | \bcommitment\s+to\s+(?:\w+ly\s+)?(?:writing|quality|excellence|learning|improv\w+)\b
    | \bsense\s+of\b | \binterest(?:ed)?\s+in\b
    | \b(?:identify|spot)\w*\s+(?:\w+\s+){0,2}(?:gaps?|edge\s+cases?|ambiguit\w+)\b
    """,
    re.X,
)
# A quality only when nothing concrete comes with it: "communication skills" is one,
# "communication with patients" and "commitment to safeguarding children" are not.
_PLAIN = re.compile(
    r"""
      \bproblem[\s-]?solv(?:ing|er)\b
    | \b(?:analytical|critical|logical|creative)\s+(?:thinking|thinker|mind|reasoning|skills)\b
    | \bproactive(?:ly)?\b | \binterpersonal\b | \badaptab(?:le|ility)\b | \bflexib(?:le|ility)\b
    | \bcommunication(?:\s+skills?)?\b | \bcollaborat(?:ive|ion)\b
    | \b(?:good|strong|excellent|effective|clear|verbal|written|great)\s+communication\b
    | \bcommunicate\s+(?:clearly|effectively|well)\b
    | \bability\s+to\s+(?:\w+ly\s+)?adapt\b
    | \bcommitment\s+to\b | \bdocumentation\s+skills?\b
    """,
    re.X,
)
# Words that may stand next to a plain quality without making it concrete.
_AROUND = GENERAL_WORDS | frozenset(
    {"analytical", "critical", "logical", "creative", "thinking", "complex", "solve", "problem",
     "problems", "verbal", "written", "oral", "effective", "effectively", "great", "clearly",
     "well", "quickly", "easily", "communication", "communicate", "collaboration", "collaborate",
     "collaborative", "teamwork", "team", "teams", "people", "others", "colleague", "colleagues",
     "peers", "audience", "audiences", "non", "non-technical", "attitude", "approach",
     "personality", "style", "nature", "flexible", "flexibility", "new", "change", "changes",
     "changing", "priorities", "fast-paced", "situations", "able", "work", "dynamic",
     "environment", "environments", "based", "team-based", "autonomously", "part", "fast",
     "paced", "both"}
)  # fmt: skip


def is_quality(requirement: Requirement) -> bool:
    """A personal quality, and nothing a CV line could show. "Problem-solving with Python"
    names a skill, so it is not one."""
    if requirement.category not in ("skill", "soft"):
        return False
    text = normalise(requirement.text)
    if find_terms(text, in_list=True):
        return False
    if _ATTITUDE.search(text):
        return True
    rest = tokens(_PLAIN.sub(" ", text))
    return _PLAIN.search(text) is not None and all(w in _AROUND or w in STOPWORDS for w in rest)
