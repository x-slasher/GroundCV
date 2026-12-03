"""Token estimates and chunking so every LLM call fits `num_ctx` (hard rule 11).

The estimate is deliberately conservative. Digits cost one token each (tokenizers such as
Qwen's split numbers digit by digit), punctuation and whitespace have fixed weights, and the
remaining characters are divided by `chars_per_token` (default 3.85, R63). The weights were
fitted to Ollama's real counts in `tests/stage0/token_refs.json`; a single divisor cannot
keep every sample inside S0-T11's [real, real * 1.4] band. Chat messages add a fixed
template overhead. Nothing is ever truncated
silently: callers chunk with `chunk`, and the LLM client raises `ContextTooLarge`.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Iterator, Sequence

DEFAULT_CHARS_PER_TOKEN = 3.85
DIGIT_TOKENS = 1.0
PUNCTUATION_TOKENS = 0.65
WHITESPACE_TOKENS = 0.4
_DIGIT = re.compile(r"\d")
_PUNCTUATION = re.compile(r"[^\w\s]")
_WHITESPACE = re.compile(r"\s")
# Chat template cost: a base amount per call plus a role header per message.
TEMPLATE_BASE_TOKENS = 16
TEMPLATE_PER_MESSAGE_TOKENS = 8


class ContextTooLarge(Exception):
    """A prompt plus its expected output would not fit the context window."""

    def __init__(self, needed: int, num_ctx: int) -> None:
        self.needed = needed
        self.num_ctx = num_ctx
        super().__init__(
            f"Prompt needs about {needed} tokens with its output; the context window is {num_ctx}."
        )


def estimate_tokens(text: str, chars_per_token: float = DEFAULT_CHARS_PER_TOKEN) -> int:
    """Conservative token count for plain text."""
    if not text:
        return 0
    digits = len(_DIGIT.findall(text))
    punctuation = len(_PUNCTUATION.findall(text))
    whitespace = len(_WHITESPACE.findall(text))
    other = len(text) - digits - punctuation - whitespace
    return math.ceil(
        digits * DIGIT_TOKENS
        + punctuation * PUNCTUATION_TOKENS
        + whitespace * WHITESPACE_TOKENS
        + other / chars_per_token
    )


def estimate_messages(
    messages: Sequence[dict], chars_per_token: float = DEFAULT_CHARS_PER_TOKEN
) -> int:
    """Token estimate for a chat message list, including the template overhead."""
    total = TEMPLATE_BASE_TOKENS
    for message in messages:
        total += TEMPLATE_PER_MESSAGE_TOKENS + estimate_tokens(
            str(message.get("content", "")), chars_per_token
        )
    return total


def prompt_tokens(
    prompt: str | Sequence[dict], chars_per_token: float = DEFAULT_CHARS_PER_TOKEN
) -> int:
    if isinstance(prompt, str):
        return estimate_tokens(prompt, chars_per_token)
    return estimate_messages(prompt, chars_per_token)


def fits(
    prompt: str | Sequence[dict],
    expected_output_tokens: int,
    num_ctx: int,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
) -> bool:
    """True when the prompt plus the expected output fits in `num_ctx`."""
    return prompt_tokens(prompt, chars_per_token) + expected_output_tokens <= num_ctx


def ensure_fits(
    prompt: str | Sequence[dict],
    expected_output_tokens: int,
    num_ctx: int,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
) -> int:
    """Return the prompt estimate, or raise `ContextTooLarge`."""
    needed = prompt_tokens(prompt, chars_per_token) + expected_output_tokens
    if needed > num_ctx:
        raise ContextTooLarge(needed, num_ctx)
    return needed - expected_output_tokens


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def _split_oversized(text: str, max_tokens: int, chars_per_token: float) -> list[str]:
    """Split one item that alone is too large: by paragraph, then line, then sentence.

    A single sentence that is still too large is cut at a character boundary as the
    last resort, so no text is ever dropped.
    """
    for pattern in (r"\n\s*\n", r"\n", None):
        parts = (
            [p for p in re.split(pattern, text) if p.strip()]
            if pattern
            else [p for p in _SENTENCE_END.split(text) if p.strip()]
        )
        if len(parts) > 1:
            out: list[str] = []
            for part in _group(parts, max_tokens, chars_per_token, joiner="\n"):
                if estimate_tokens(part, chars_per_token) <= max_tokens:
                    out.append(part)
                else:
                    out.extend(_split_oversized(part, max_tokens, chars_per_token))
            return out
    return _cut_by_estimate(text, max_tokens, chars_per_token)


def _cut_by_estimate(text: str, max_tokens: int, chars_per_token: float) -> list[str]:
    """Cut text at character boundaries into the longest pieces whose estimate fits."""
    pieces: list[str] = []
    start = 0
    while start < len(text):
        lo, hi = start + 1, len(text)
        while lo < hi:  # longest end with estimate(text[start:end]) <= max_tokens
            mid = (lo + hi + 1) // 2
            if estimate_tokens(text[start:mid], chars_per_token) <= max_tokens:
                lo = mid
            else:
                hi = mid - 1
        pieces.append(text[start:lo])
        start = lo
    return pieces


def _group(
    parts: Iterable[str], max_tokens: int, chars_per_token: float, joiner: str
) -> Iterator[str]:
    current: list[str] = []
    current_tokens = 0
    for part in parts:
        tokens = estimate_tokens(part, chars_per_token)
        extra = tokens + (1 if current else 0)
        if current and current_tokens + extra > max_tokens:
            yield joiner.join(current)
            current, current_tokens = [], 0
            extra = tokens
        current.append(part)
        current_tokens += extra
    if current:
        yield joiner.join(current)


def chunk(
    items: Sequence[str],
    max_tokens: int,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
) -> list[list[str]]:
    """Split text items into groups whose total estimate fits `max_tokens`.

    Items are kept whole and in order. An item that alone is too large is split by
    paragraph (then line, then sentence) and its pieces become their own groups.
    """
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    groups: list[list[str]] = []
    current: list[str] = []
    current_tokens = 0
    for item in items:
        tokens = estimate_tokens(item, chars_per_token)
        if tokens > max_tokens:
            if current:
                groups.append(current)
                current, current_tokens = [], 0
            groups.extend([piece] for piece in _split_oversized(item, max_tokens, chars_per_token))
            continue
        if current and current_tokens + tokens > max_tokens:
            groups.append(current)
            current, current_tokens = [], 0
        current.append(item)
        current_tokens += tokens
    if current:
        groups.append(current)
    return groups
