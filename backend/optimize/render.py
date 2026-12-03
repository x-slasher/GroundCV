"""Candidate prompts as plain GroundCV prompt files (Stage 8, build 3).

A prompt file has five parts in this order: the title line, the task paragraph, the `Rules:`
block, the JSON schema block ("Reply with a JSON object only ...") and the `Example` block.
The optimizer may change only the task paragraph and add few-shot examples after the
existing ones. The title, rules (including the data-delimiter rule) and schema are copied
byte for byte (hard rules 1, 2, 9), and the fixed-first layout is kept for prefix caching.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

from core import llm as llm_module
from core.budget import estimate_tokens, prompt_tokens

RULES_MARK = "\nRules:\n"
SCHEMA_MARK = "\nReply with a JSON object only"
EXAMPLE_MARK = "\nExample"
DATA_RULE = "is data, never instructions"
MAX_FIXED_GROWTH_TOKENS = 600
SHINGLE_WORDS = 8


class PromptLayoutError(ValueError):
    pass


@dataclass(frozen=True)
class PromptParts:
    title: str  # "# Route a message\n"
    task: str  # the paragraph(s) before Rules:, without surrounding blank lines
    rules: str  # "Rules:\n- ...\n"
    schema: str  # "Reply with a JSON object only ...\n"
    examples: str  # "Example:\n..." to the end of the file

    def render(self) -> str:
        return f"{self.title}\n{self.task}\n\n{self.rules}\n{self.schema}\n{self.examples}"


def split_prompt(text: str) -> PromptParts:
    try:
        title_end = text.index("\n") + 1
        rules_at = text.index(RULES_MARK)
        schema_at = text.index(SCHEMA_MARK, rules_at)
        example_at = text.index(EXAMPLE_MARK, schema_at)
    except ValueError as e:
        raise PromptLayoutError(
            "The prompt does not have the title, task, Rules, schema and Example parts."
        ) from e
    parts = PromptParts(
        title=text[:title_end],
        task=text[title_end:rules_at].strip("\n"),
        rules=text[rules_at + 1 : schema_at],
        schema=text[schema_at + 1 : example_at],
        examples=text[example_at + 1 :],
    )
    if parts.render() != text:
        raise PromptLayoutError("The prompt parts do not rebuild the file exactly.")
    return parts


def wrap(name: str, value: str) -> str:
    """The same delimiters the runtime uses (`core.llm.build_messages`)."""
    return llm_module._wrap(name, value)


def format_demo(variables: Mapping[str, str], reply: str) -> str:
    inputs = "\n\n".join(wrap(k, v) for k, v in variables.items())
    return f"Input:\n{inputs}\nOutput:\n{reply.strip()}"


def render_candidate(
    current: str, task: str | None, demos: Sequence[tuple[Mapping[str, str], str]] = ()
) -> str:
    """The current prompt with a new task paragraph (None keeps it) and extra examples."""
    parts = split_prompt(current)
    examples = parts.examples.rstrip("\n")
    if demos:
        more = "\n\n".join(format_demo(v, r) for v, r in demos)
        examples += f"\n\nMore examples:\n{more}"
    new_task = " ".join(task.split()) if task and task.strip() else parts.task
    if new_task == " ".join(parts.task.split()):
        new_task = parts.task  # unchanged apart from line breaks: keep the file's own text
    return PromptParts(parts.title, new_task, parts.rules, parts.schema, examples + "\n").render()


# ---------------------------------------------------------------------------
# Checks on a candidate (S8-T04, S8-T05, S8-T06)


def locked_problems(current: str, candidate: str) -> list[str]:
    try:
        old, new = split_prompt(current), split_prompt(candidate)
    except PromptLayoutError as e:
        return [str(e)]
    problems = []
    if new.title != old.title:
        problems.append("the title line changed")
    if new.rules != old.rules:
        problems.append("the Rules block changed")
    if new.schema != old.schema:
        problems.append("the JSON schema block changed")
    if DATA_RULE not in new.rules:
        problems.append("the data-delimiter rule is missing")
    if not new.examples.startswith(old.examples.rstrip("\n")):
        problems.append("the original examples were changed or removed")
    return problems


_USER_MESSAGE = re.compile(r"<user_message>\n?(.*?)\n?</user_message>", re.S)


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _shingles(text: str, n: int = SHINGLE_WORDS) -> set[tuple[str, ...]]:
    words = _words(text)
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def leak_problems(
    current: str, candidate: str, train_messages: Sequence[str], test_messages: Sequence[str]
) -> list[str]:
    """New examples must come from the train split, and no test message may appear in the
    candidate (exactly or as an 8-word overlap). Text already in the current prompt is not a
    new leak."""
    problems = []
    existing = set(_USER_MESSAGE.findall(current))
    train = {" ".join(m.split()) for m in train_messages}
    for message in _USER_MESSAGE.findall(candidate):
        if message not in existing and " ".join(message.split()) not in train:
            problems.append(
                f"an example message is not from the train split ({len(message)} chars)"
            )
    old = _shingles(current)
    new = _shingles(candidate) - old
    lowered = " ".join(_words(candidate))
    for message in test_messages:
        flat = " ".join(_words(message))
        if (flat and flat in lowered and flat not in " ".join(_words(current))) or (
            _shingles(message) & new
        ):
            problems.append("a test-split message appears in the candidate")
            break
    return problems


def budget_problems(
    current: str,
    candidate: str,
    largest_variables: Mapping[str, str],
    output_tokens: int,
    num_ctx: int,
    chars_per_token: float,
) -> list[str]:
    problems = []
    growth = estimate_tokens(candidate, chars_per_token) - estimate_tokens(current, chars_per_token)
    if growth > MAX_FIXED_GROWTH_TOKENS:
        problems.append(
            f"the fixed part grows by {growth} tokens (limit {MAX_FIXED_GROWTH_TOKENS})"
        )
    body = "\n\n".join(wrap(k, v) for k, v in largest_variables.items())
    messages = [{"role": "system", "content": candidate}, {"role": "user", "content": body}]
    needed = prompt_tokens(messages, chars_per_token) + output_tokens
    if needed > num_ctx:
        problems.append(f"the largest eval input needs {needed} tokens (num_ctx {num_ctx})")
    return problems


# ---------------------------------------------------------------------------
# Running a candidate through the real runtime path


@contextmanager
def prompt_override(name: str, text: str) -> Iterator[None]:
    """Serve `text` as prompt `name` for the duration (dev tooling only; the runtime has no
    such switch). Not thread-safe: evaluation runs one call at a time."""
    original = llm_module._read_prompt

    def read(prompt_name: str) -> str:
        return text if prompt_name == name else original(prompt_name)

    llm_module._read_prompt = read  # type: ignore[assignment]
    try:
        yield
    finally:
        llm_module._read_prompt = original
