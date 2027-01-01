"""Job description: sanitise, check, parse into requirements (PLAN 4.3, R6, R49).

JD text is data, never instructions (hard rule 2): it is cleaned of invisible characters and
hidden markup, and goes into prompts only inside `<job_description>` delimiters under a
system rule that its content is data.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from bisect import bisect_left
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel

from core import tracing
from core.budget import chunk, estimate_messages, estimate_tokens
from core.config import Settings, get_settings
from core.jd_lines import settle
from core.keys import requirement_key
from core.llm import READING_TEMPERATURE, LLMClient, build_messages, load_prompt
from core.places import is_known_place
from core.retrieval.dense import EmbeddingCache, cosine
from core.schemas import Category, Requirement, RequirementType
from core.skill_kinds import core_words, names_something
from core.synonyms import find_terms

log = logging.getLogger(__name__)

OUTLINE_FROM_WORDS = 400  # the job-count check reads shorter posts in full
OUTLINE_LINE_WORDS = 12
MIN_WORDS = 50
DUPLICATE_COSINE = 0.92  # R49
PARSE_OUTPUT_TOKENS = 1536
CHECK_OUTPUT_TOKENS = 192
_KEEP = {"\n", "\t"}
_INVISIBLE_RANGES = ((0xFE00, 0xFE0F), (0xE0100, 0xE01EF))  # variation selectors
# Text from a web page can be built to make a pattern slow, so the patterns below never go back
# over text they have read ("++" and "*+" keep what they matched).
_OPEN_TAG = re.compile(r"<(\w++)([^<>]*+)>")
_CLOSE_TAG = re.compile(r"</(\w++)\s*+>")
_HIDDEN_ATTR = re.compile(
    r"display\s*+:\s*+none|visibility\s*+:\s*+hidden|\shidden(?=[\s=]|$)", re.I
)
_TAG = re.compile(r"</?[a-zA-Z][a-zA-Z0-9-]*(?:\s[^<>]*)?/?>")
_URL = re.compile(r"(?:https?://|www\.)\S+|(?<![\w-])(?<![\w-]\.)[\w-]++(?:\.[\w-]++)++/\S*", re.I)


# ---------------------------------------------------------------------------
# Cleaning


def _visible(ch: str) -> bool:
    if ch in _KEEP:
        return True
    if unicodedata.category(ch) in ("Cc", "Cf", "Co", "Cn", "Cs"):
        return False
    code = ord(ch)
    return not any(a <= code <= b for a, b in _INVISIBLE_RANGES)


def strip_invisible(text: str) -> str:
    """Remove zero-width, bidi, tag and other format or control characters."""
    return "".join(ch for ch in text if _visible(ch))


def _strip_comments(text: str) -> str:
    """Remove `<!-- ... -->`. An unclosed comment stays as text."""
    out, pos = [], 0
    while (start := text.find("<!--", pos)) >= 0 and (end := text.find("-->", start + 4)) >= 0:
        out += [text[pos:start], " "]
        pos = end + 3
    return "".join(out) + text[pos:]


def _strip_hidden(text: str) -> str:
    """Remove elements hidden by a style or the `hidden` attribute, up to the next closing tag
    of the same name. An element that is never closed stays."""
    closing: dict[str, list[tuple[int, int]]] = {}
    for tag in _CLOSE_TAG.finditer(text):
        closing.setdefault(tag.group(1).lower(), []).append(tag.span())
    out, pos = [], 0
    for tag in _OPEN_TAG.finditer(text):
        ends = closing.get(tag.group(1).lower())
        if tag.start() < pos or not ends or not _HIDDEN_ATTR.search(tag.group(2)):
            continue
        index = bisect_left(ends, (tag.end(), 0))
        if index < len(ends):
            out += [text[pos : tag.start()], " "]
            pos = ends[index][1]
    return "".join(out) + text[pos:]


def sanitise(text: str) -> str:
    """Remove invisible characters and hidden markup, then collapse whitespace."""
    text = unicodedata.normalize("NFKC", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = strip_invisible(text)
    text = _strip_hidden(text)
    text = _strip_comments(text)
    text = _TAG.sub(" ", text)
    lines = [re.sub(r"[ \t\u1680]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def is_url_only(text: str) -> bool:
    """True for a bare link or a link with a few words around it."""
    urls = _URL.findall(text)
    if not urls:
        return False
    rest = _URL.sub(" ", text)
    return len(rest.split()) <= 8


# ---------------------------------------------------------------------------
# Checks

EN_STOPWORDS = frozenset(
    [
        "the",
        "and",
        "of",
        "to",
        "a",
        "in",
        "for",
        "with",
        "you",
        "we",
        "our",
        "is",
        "are",
        "will",
        "on",
        "as",
        "be",
        "your",
        "this",
        "have",
        "an",
        "or",
        "who",
        "work",
        "team",
        "experience",
        "skills",
        "years",
        "about",
        "from",
        "that",
        "what",
        "it",
        "can",
        "us",
        "all",
    ]
)
OTHER_STOPWORDS = {
    "es": frozenset(
        [
            "de",
            "la",
            "el",
            "y",
            "en",
            "los",
            "las",
            "con",
            "para",
            "por",
            "una",
            "un",
            "del",
            "se",
            "que",
            "es",
            "su",
            "al",
            "como",
            "más",
            "experiencia",
            "trabajo",
            "equipo",
            "años",
        ]
    ),
    "fr": frozenset(
        [
            "le",
            "la",
            "les",
            "et",
            "des",
            "en",
            "du",
            "pour",
            "avec",
            "une",
            "un",
            "est",
            "vous",
            "nous",
            "que",
            "dans",
            "sur",
            "au",
            "expérience",
            "équipe",
            "ans",
        ]
    ),
    "de": frozenset(
        [
            "der",
            "die",
            "das",
            "und",
            "mit",
            "für",
            "ist",
            "sie",
            "wir",
            "ein",
            "eine",
            "zu",
            "im",
            "den",
            "von",
            "auf",
            "bei",
            "erfahrung",
            "jahre",
        ]
    ),
    "pt": frozenset(
        [
            "de",
            "da",
            "do",
            "e",
            "em",
            "os",
            "as",
            "com",
            "para",
            "por",
            "uma",
            "um",
            "que",
            "é",
            "seu",
            "ao",
            "como",
            "experiência",
            "equipe",
            "anos",
        ]
    ),
}

CheckStatus = Literal["ok", "too_short", "not_english", "multiple_jobs", "url_only"]


@dataclass
class JDCheck:
    status: CheckStatus
    titles: list[str] = field(default_factory=list)


class JobsReply(BaseModel):
    multiple: bool
    titles: list[str]


def looks_english(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    latin = sum(1 for c in letters if c.isascii()) / len(letters)
    if latin < 0.7:
        return False
    words = re.findall(r"[^\W\d_]+", text.lower())
    if not words:
        return False
    en = sum(1 for w in words if w in EN_STOPWORDS) / len(words)
    other = max(
        sum(1 for w in words if w in stop) / len(words) for stop in OTHER_STOPWORDS.values()
    )
    return en >= 0.04 and en >= other


def _outline(text: str) -> str:
    """The start of every line of a long post: enough to see how many jobs it holds, without
    reading the whole post twice."""
    lines = text.split("\n")
    if len(text.split()) < OUTLINE_FROM_WORDS or len(lines) < 8:
        return text
    return "\n".join(
        " ".join(words[:OUTLINE_LINE_WORDS]) + " ..." if len(words) > OUTLINE_LINE_WORDS else line
        for line in lines
        for words in [line.split()]
    )


@tracing.traced("jd.check")
async def check(text: str, llm: LLMClient, settings: Settings | None = None) -> JDCheck:
    """`too_short`, `not_english`, `multiple_jobs` (model yes/no with titles) or `ok`."""
    settings = settings or get_settings()
    clean = sanitise(text)
    if len(clean.split()) < MIN_WORDS:
        return JDCheck("too_short")
    if not looks_english(clean):
        return JDCheck("not_english")
    titles: list[str] = []
    multiple = False
    for part in _chunks(_outline(clean), "jd_check", CHECK_OUTPUT_TOKENS, settings):
        messages = build_messages("jd_check", {"job_description": part})
        reply = await llm.chat(
            "jd_check", messages, JobsReply, 0.0, max_output_tokens=CHECK_OUTPUT_TOKENS
        )
        assert isinstance(reply, JobsReply)
        multiple = multiple or reply.multiple
        titles += [t.strip() for t in reply.titles if t.strip() and t.strip() not in titles]
    if multiple and len(titles) >= 2:
        return JDCheck("multiple_jobs", titles)
    return JDCheck("ok", titles)


# ---------------------------------------------------------------------------
# Parsing


class ParsedRequirement(BaseModel):
    text: str
    type: RequirementType
    category: Category


class JDReply(BaseModel):
    requirements: list[ParsedRequirement]


def _chunks(text: str, prompt: str, output_tokens: int, settings: Settings) -> list[str]:
    """The JD as one piece if it fits the prompt's budget, else paragraph-based parts (R6)."""
    overhead = estimate_messages(
        [{"role": "system", "content": load_prompt(prompt)}, {"role": "user", "content": ""}],
        settings.chars_per_token,
    )
    wrapper = estimate_tokens("<job_description>\n\n</job_description>", settings.chars_per_token)
    room = settings.num_ctx - output_tokens - overhead - wrapper - 16
    if room <= 0:
        raise ValueError(f"The '{prompt}' prompt leaves no room for the job description.")
    if estimate_tokens(text, settings.chars_per_token) <= room:
        return [text]
    paragraphs = [p for p in re.split(r"\n\s*\n|\n", text) if p.strip()]
    return ["\n".join(group) for group in chunk(paragraphs, room, settings.chars_per_token)]


_SYSTEM = re.compile(r"\bsystems?\b", re.I)


def _same_words(a: Requirement, b: Requirement) -> bool:
    if not {a.category, b.category} <= {"skill", "soft"}:
        return False
    if bool(_SYSTEM.search(a.text)) != bool(_SYSTEM.search(b.text)):
        return False  # "Design systems" is not "Design"
    words = core_words(a.text)
    return bool(words) and words == core_words(b.text)


async def merge_requirements(
    found: Sequence[ParsedRequirement],
    *,
    llm: LLMClient | None = None,
    cache: EmbeddingCache | None = None,
    use_cosine: bool = False,
) -> list[Requirement]:
    """Drop duplicates: same requirement key, or (with `use_cosine`) embedding cosine at least
    0.92 within the same category (R49), or the same meaningful words ("problem-solving" and
    "strong problem-solving abilities", Stage 13). Must beats nice. Ids are assigned in order."""
    kept: list[Requirement] = []
    vectors: list[list[float]] = []
    texts = [" ".join(r.text.split()) for r in found]
    if use_cosine and llm is not None and texts:
        vectors = await (cache or EmbeddingCache()).get_many(llm, texts)
    kept_vectors: list[list[float] | None] = []
    for index, parsed in enumerate(found):
        text = texts[index]
        if not text:
            continue
        candidate = Requirement(id="", text=text, type=parsed.type, category=parsed.category)
        candidate.key = requirement_key(candidate)
        vector = vectors[index] if vectors else None
        duplicate = None
        for k_index, existing in enumerate(kept):
            if existing.key == candidate.key or _same_words(existing, candidate):
                duplicate = existing
                break
            other = kept_vectors[k_index]
            if (
                vector is not None
                and other is not None
                and existing.category == candidate.category
                and cosine(vector, other) >= DUPLICATE_COSINE
            ):
                duplicate = existing
                break
        if duplicate is not None:
            if candidate.type == "must":
                duplicate.type = "must"
            continue
        kept.append(candidate)
        kept_vectors.append(vector)
    for number, requirement in enumerate(kept, start=1):
        requirement.id = f"R{number}"
    return kept


@tracing.traced("jd.parse")
async def parse(
    text: str,
    llm: LLMClient,
    settings: Settings | None = None,
    cache: EmbeddingCache | None = None,
) -> list[Requirement]:
    """Requirements from the JD, one model call per part. A JD that fits is one call."""
    settings = settings or get_settings()
    clean = sanitise(text)
    parts = _chunks(clean, "extract_jd", PARSE_OUTPUT_TOKENS, settings)
    found: list[ParsedRequirement] = []
    for part in parts:
        messages = build_messages("extract_jd", {"job_description": part})
        reply = await llm.chat(
            "extract_jd",
            messages,
            JDReply,
            READING_TEMPERATURE,
            max_output_tokens=PARSE_OUTPUT_TOKENS,
        )
        assert isinstance(reply, JDReply)
        found += reply.requirements
    requirements = await merge_requirements(found, llm=llm, cache=cache, use_cosine=len(parts) > 1)
    requirements = settle(requirements, clean)
    log.info("jd parsed parts=%d found=%d kept=%d", len(parts), len(found), len(requirements))
    return requirements


_LABELS = (
    r"(?:job\s+(?:title|grade|type|purpose|code|id|description|summary)|title|position|role|grade|"
    r"reference(?:\s+code)?|department(?:/group)?|location|company|employer|reports?\s+to|"
    r"line\s+manager|working\s+hours|salary|contract(?:\s+type)?|employment\s+type|"
    r"about\s+(?:us|the\s+role))"
)
_TITLE_LABEL = re.compile(r"^(?:job\s+title|title|position|role)\s*:\s*", re.I)
_NEXT_LABEL = re.compile(_LABELS + r"\s*:", re.I)
_COMPANY_LABEL = re.compile(
    r"^(?:company(?:\s+name)?|employer)\s*:\s*(\S[^\n]{0,59})$", re.I | re.M
)
MAX_TITLE_WORDS = 9


# How a job site or a template starts a post: no job title.
_HEADER = re.compile(
    r"^(?:(?:about\s+)?(?:the\s+|this\s+|our\s+)?(?:job|role|position|vacancy|opportunity|company|team|us)"
    r"(?:\s+(?:description|overview|summary|details|purpose|advert|posting|opening))?"
    r"|(?:full\s+)?(?:description|overview|summary|introduction|vacancy)"
    r"|(?:come\s+(?:and\s+)?)?join\s+.*|who\s+we\s+are|(?:we(?:'re|\s+are)\s+)?(?:now\s+)?hiring.*)\W*$",
    re.I,
)
# What follows a title without naming the employer: "Backend Engineer - Remote". Each run of
# spaces belongs to one place in the pattern, so a long list that fails is not tried again in
# every possible split.
_WORK_MODE = re.compile(
    r"^\s*+(?:(?:(?:fully?|partly|partially|100%)\s*+)?(?:remote|hybrid|on-?\s?site|in-?office|"
    r"full[- ]?time|part[- ]?time|permanent|temporary|contract(?:or)?|freelance|"
    r"fixed[- ]?term|internship|m/f/d|f/m/d|m/w/d|w/m/d|all\s+genders|urgent)"
    r"(?:\s+(?:only|first|role|position|work))?"
    r"(?:\s*+[/&,]\s*+|\s++or\s++|\s++|$))++$",
    re.I,
)
_LAST_PART = re.compile(r"^(.*\S)(?:\s*[,|]|\s+[-\u2013\u2014])\s+([^,|]+)$")
_LAST_BRACKET = re.compile(r"^(.*\S)\s*[(\[]([^()\[\]]*)[)\]]$")


MAX_TITLE_LINE = 300  # characters; a longer first line is not a title with a place after it


def _is_place(name: str, text: str) -> bool:
    """The post itself uses the name as a place: "based in Berlin", "Location: Berlin"."""
    before = r"\b(?:[Ll]ocation\s*:|[Ii]n|[Nn]ear|[Rr]elocat\w+ to)\s+(?:\w+\s+)?"
    return bool(re.search(rf"{before}{re.escape(name)}\b", text))


def _first_line(text: str) -> str:
    """The post's first line without what follows a title but is no employer: how or where the
    work is done. Empty when it is only a header such as "About the job"."""
    clean = sanitise(text)
    first = next((line.strip() for line in clean.splitlines() if line.strip()), "")
    if _HEADER.match(first):
        return ""
    if len(first) > MAX_TITLE_LINE:
        return first
    while (part := _LAST_BRACKET.match(first) or _LAST_PART.match(first)) and (
        _WORK_MODE.match(part[2]) or is_known_place(part[2]) or _is_place(part[2], clean)
    ):
        first = part[1]
    return first


# "The studio is hiring a Booking Systems Engineer to ...": the title in the opening text
# when the first line is only a header. Capitalised, and ending in a word for a job.
_HIRING = re.compile(
    r"\b(?:looking for|hiring|seeking|searching for|recruiting)\s+(?:an?\s+)?"
    r"((?:[A-Z][\w/&+.-]*\s+){0,4}(?:Engineer|Developer|Programmer|Architect|Manager|Lead|"
    r"Analyst|Scientist|Designer|Consultant|Specialist|Administrator|Coordinator|Officer|"
    r"Executive|Assistant|Technician|Teacher|Tester|Accountant|Director|Planner|Writer|Editor|"
    r"Nurse|Advisor|Adviser|Representative|Supervisor|Researcher|Strategist|Recruiter|Owner|"
    r"Head of [A-Z]\w+))\b"
)


# What joins a title to the company: " at", ",", "|", " -". Starts only where a run of spaces
# starts, and reads each run once.
_BEFORE_COMPANY = re.compile(r"(?<!\s)(?:\s++(?:at|-)|\s*+[,|])\s*+$")


def role_title(text: str) -> str:
    """The job title from the post's first line, with or without a "Job Title:" label. Copied
    lines may run together ("Job Title: Team LeadJob Grade: 5"). After a header such as "About
    the job", the title the opening text says is wanted. Empty when unclear."""
    first = _first_line(text)
    if not first:
        opening = "\n".join(sanitise(text).splitlines()[:6])
        hiring = _HIRING.search(opening)
        return hiring.group(1) if hiring else ""
    label = _TITLE_LABEL.match(first)
    if label:
        title = first[label.end() :]
        following = _NEXT_LABEL.search(title)
        title = title[: following.start()] if following else title
    else:
        company = company_name(text)
        title = first
        if company and company in first:
            title = first[: first.rindex(company)]
            title = _BEFORE_COMPANY.sub("", title)
        elif first.endswith((".", ":", "!", "?")):
            return ""
    title = title.strip(" ,;|-")
    return title if 1 <= len(title.split()) <= MAX_TITLE_WORDS else ""


# Starts at the first capital of a run of name characters: a later one in the same run ends in
# the same place, so it cannot do better.
_POSSESSIVE = re.compile(
    r"(?<![\w&-])(?:(?!\b[A-Z])[\w&-])*+"
    r"([A-Z][\w&-]*+(?: [A-Z][\w&-]*+){0,2})(?:['\u2019]s|(?<=s)['\u2019])(?=\s)"
)
_AFTER = re.compile(r"\b(?:[Aa]bout|[Jj]oin|[Aa]t) ([A-Z][\w&-]*(?: [A-Z][\w&-]*){0,2})\b")
_NOT_COMPANY = frozenset(
    {
        "the",
        "our",
        "your",
        "you",
        "we",
        "us",
        "that",
        "this",
        "these",
        "it",
        "its",
        "who",
        "what",
        "there",
        "here",
    }
    | {"bachelor", "master", "job", "role", "team"}
)
MIN_MENTIONS = 3
# "Acme is a leading provider of ...": the paragraph about the employer. Seen twice is enough
# for a name the post never writes in lowercase ("Experience is a plus" is not a company).
_INTRODUCED = re.compile(r"^([A-Z][\w&-]*(?: [A-Z][\w&-]*){0,2}) is (?:a|an|the)\b", re.M)
MIN_INTRODUCED = 2
MAX_CANDIDATES = 50  # names looked at, the most repeated first: each one is a search of the post
MAX_NAME_CHARS = 60


def _most_repeated(names: Iterable[str], text: str) -> list[str]:
    """The names worth counting, each once and in their order."""
    unique = [n for n in dict.fromkeys(names) if len(n) <= MAX_NAME_CHARS]
    if len(unique) <= MAX_CANDIDATES:
        return unique
    top = set(sorted(unique, key=text.count, reverse=True)[:MAX_CANDIDATES])
    return [n for n in unique if n in top]


def likely_company(text: str) -> str:
    """A name the post treats as the employer ("Acme's platform", "join Acme") and repeats at
    least three times. Only ever offered to the user as a question, never used by itself."""
    clean = sanitise(text)
    counts: dict[str, int] = {}
    words = _URL.sub(" ", clean)
    introduced = {
        name for name in _most_repeated(_INTRODUCED.findall(clean), clean)
        if names_something(name)
        and not re.search(rf"\b{re.escape(name)}\b", words.replace(name, ""), re.I)
    }  # fmt: skip
    names = _POSSESSIVE.findall(clean) + _AFTER.findall(clean) + sorted(introduced)
    for name in _most_repeated(names, clean):
        if name.split()[0].lower() in _NOT_COMPANY or find_terms(name, in_list=True):
            continue
        counts[name] = len(re.findall(rf"\b{re.escape(name)}\b", clean))
    best = max(counts, key=lambda n: counts[n], default="")
    needed = MIN_INTRODUCED if best in introduced else MIN_MENTIONS
    return best if best and counts[best] >= needed else ""


def company_name(text: str) -> str | None:
    """The company named in the post's first line ("Title, Company" or "Title at Company"),
    or after a "Company:" label. None when neither names one."""
    if labelled := _COMPANY_LABEL.search(sanitise(text)):
        return labelled.group(1).strip(" .")
    first = _first_line(text)
    # "Job Title: Team Lead - Payments" names a title, not a company.
    if not first or len(first) > 120 or _TITLE_LABEL.match(first):
        return None
    for marker in (" at ", ", ", " - ", " | "):
        if marker in first:
            name = first.rsplit(marker, 1)[1].strip(" .")
            if 1 <= len(name.split()) <= 6:
                return name
    return None
