"""Technology synonyms: normalise terms, find known terms in text, expand text for BM25.

Data lives in core/synonyms.yaml. Matching is on whole words and case-insensitive, with two
exceptions for words that are also ordinary English (`ambiguous` in the YAML) and single
letters: see `find_terms`.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

SYNONYMS_PATH = Path(__file__).parent / "synonyms.yaml"

_DASHES = dict.fromkeys(map(ord, "‐‑‒–—―−"), "-")
_QUOTES = {ord("‘"): "'", ord("’"): "'", ord("“"): '"', ord("”"): '"'}
_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#.]*[a-z0-9+#]|[a-z0-9][+#]*")
# Characters that may be part of a term, so a match must not touch them on either side.
_WORDISH = r"[\w+#]"
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "will",
        "with",
        "we",
        "you",
        "your",
        "our",
        "they",
        "their",
        "i",
        "me",
        "my",
        "he",
        "she",
        "his",
        "her",
        "using",
        "use",
        "used",
    ]
)


def unify(text: str) -> str:
    """Unicode NFKC, plain dashes and quotes, single spaces. Case is kept."""
    text = unicodedata.normalize("NFKC", text).translate(_DASHES).translate(_QUOTES)
    return re.sub(r"\s+", " ", text).strip()


def normalise(text: str) -> str:
    """Lowercase, unified form used for comparing terms."""
    return unify(text).lower().strip(" ,;:").rstrip(".")


def tokens(text: str) -> list[str]:
    """Lowercase word tokens, keeping terms such as c++, c#, node.js and 2.3 together."""
    return _TOKEN.findall(unify(text).lower())


@dataclass(frozen=True)
class _Data:
    to_canonical: dict[str, str]  # every written form (lowercase) -> canonical name
    forms: tuple[tuple[str, re.Pattern[str]], ...]  # (form, pattern), longest first
    ambiguous: frozenset[str]
    canonicals: frozenset[str]


@lru_cache(maxsize=1)
def _data() -> _Data:
    raw = yaml.safe_load(SYNONYMS_PATH.read_text(encoding="utf-8")) or {}
    to_canonical: dict[str, str] = {}
    for canonical, variants in (raw.get("synonyms") or {}).items():
        name = normalise(str(canonical))
        to_canonical[name] = name
        for variant in variants or []:
            to_canonical[normalise(str(variant))] = name
    forms = sorted(to_canonical, key=lambda f: (-len(f), f))
    patterns = tuple(
        (f, re.compile(rf"(?<![\w+#.]){re.escape(f)}(?!{_WORDISH})", re.I)) for f in forms
    )
    ambiguous = frozenset(normalise(str(a)) for a in raw.get("ambiguous") or [])
    return _Data(to_canonical, patterns, ambiguous, frozenset(to_canonical.values()))


def canonical(term: str) -> str:
    """Canonical name of a term if it is a known synonym, else the normalised term."""
    norm = normalise(term)
    return _data().to_canonical.get(norm, norm)


def is_known(term: str) -> bool:
    return normalise(term) in _data().to_canonical


def variants(term: str) -> set[str]:
    """Every written form (lowercase) of the term's canonical name, including itself."""
    name = canonical(term)
    forms = {f for f, c in _data().to_canonical.items() if c == name}
    return forms | {name}


def _allowed(form: str, match: re.Match[str], text: str, in_list: bool) -> bool:
    if len(form) == 1:
        return in_list  # single letters (R, C) only inside skill lists
    if in_list or form not in _data().ambiguous:
        return True
    # An ambiguous word in running text: must be capitalised and not the first word.
    if not match.group(0)[:1].isupper():
        return False
    return bool(text[: match.start()].strip())


def find_terms(text: str, *, in_list: bool = False) -> set[str]:
    """Canonical names of every known term written in `text`.

    Longer forms win over shorter ones inside them ("spring boot" over "spring").
    `in_list` marks text that is a skill list item, where short and ambiguous forms count.
    """
    plain = unify(text)
    claimed: list[tuple[int, int]] = []
    found: set[str] = set()
    data = _data()
    for form, pattern in data.forms:
        for match in pattern.finditer(plain):
            start, end = match.span()
            if any(start < b and a < end for a, b in claimed):
                continue
            if not _allowed(form, match, plain, in_list):
                continue
            claimed.append((start, end))
            found.add(data.to_canonical[form])
    return found


def mentions(text: str, term: str, *, in_list: bool = False) -> bool:
    """True if `text` mentions `term` or any synonym of it, as whole words."""
    name = canonical(term)
    if name in _data().canonicals:
        return name in find_terms(text, in_list=in_list)
    words = tokens(name)
    if not words:
        return False
    pattern = r"(?<![\w+#])" + r"\W+".join(re.escape(w) for w in words) + r"(?![\w+#])"
    return re.search(pattern, unify(text), re.I) is not None


def expand_tokens(text: str, *, in_list: bool = False) -> list[str]:
    """BM25 tokens: the text's own tokens (no stopwords) plus one token per known term,
    so "k8s" in a fact and "Kubernetes" in a requirement share a token."""
    own = [t for t in tokens(text) if t not in STOPWORDS]
    extra = ["~" + name.replace(" ", "_") for name in sorted(find_terms(text, in_list=in_list))]
    return own + extra
