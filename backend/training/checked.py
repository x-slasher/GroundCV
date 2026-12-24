"""Checked replies from saved chats, as chat examples (after Stage 14).

    uv run python -m training.checked FILE [--local-only]

Reads the web app's "Download checked replies" file and writes chat-format JSON lines to
training/out/checked/examples.jsonl (gitignored, owner-only): the conversation before the
reply, then the reply marked good, or the user's better answer. A wrong reply without a better
answer has no target, so it is only counted. An example over `num_ctx` is dropped and counted,
never cut (hard rule 11).

These are whole conversations. They are not the inputs of `route`, `parse_answers` or
`extract_jd`, so training/dataset.py does not take them and nothing trains on them by itself.
They hold real CV and job text: only counts are printed, and they stay on this machine.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from core.budget import estimate_messages
from core.config import get_settings
from core.store.history import Rating
from core.store.private import private_dir, private_file
from training.config import OUT_DIR
from training.dataset import PrivatePathRefused, check_include

CHECKED_DIR = OUT_DIR / "checked"


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str


class CheckedReply(BaseModel):
    """One line of the export (core/store/history.py, `checked`)."""

    model_config = ConfigDict(extra="forbid")

    chat: str
    kind: str
    messages: list[Message]
    reply: str = Field(min_length=1)
    rating: Rating
    better: str


def build(text: str, out_dir: Path) -> Counter[str]:
    """Write the usable examples; the count of each outcome."""
    settings = get_settings()
    counts: Counter[str] = Counter()
    lines: dict[str, None] = {}  # ordered, without duplicates
    # Not splitlines(): the export leaves U+2028 and similar inside its strings.
    for row in text.split("\n"):
        if not row.strip():
            continue
        try:
            checked = CheckedReply.model_validate_json(row)
        except ValidationError:
            counts["invalid"] += 1
            continue
        if not checked.rating:
            counts["unmarked"] += 1
            continue
        better = checked.better.strip()
        if checked.rating == "wrong" and not better:
            counts["wrong_without_better"] += 1
            continue
        target = better if checked.rating == "wrong" else checked.reply
        messages = [m.model_dump() for m in checked.messages]
        messages.append({"role": "assistant", "content": target})
        line = json.dumps({"messages": messages}, ensure_ascii=False)
        if line in lines:
            counts["duplicate"] += 1
        elif estimate_messages(messages, settings.chars_per_token) > settings.num_ctx:
            counts["too_long"] += 1
        else:
            lines[line] = None
            counts["better" if checked.rating == "wrong" else "good"] += 1
    if lines:
        path = private_file(private_dir(out_dir) / "examples.jsonl")
        path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Turn checked replies into chat examples.")
    parser.add_argument("file", type=Path)
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        check_include(args.file, args.local_only)
        text = args.file.read_text(encoding="utf-8")
    except PrivatePathRefused as e:
        sys.stdout.write(f"{e}\n")
        return 2
    except (OSError, UnicodeDecodeError) as e:
        sys.stdout.write(f"The file could not be read ({type(e).__name__}).\n")
        return 1
    counts = build(text, CHECKED_DIR)
    written = counts["good"] + counts["better"]
    sys.stdout.write(
        f"Checked replies: {written} written ({counts['good']} good, {counts['better']} with a "
        f"better answer); wrong without a better answer {counts['wrong_without_better']}; "
        f"dropped: {counts['duplicate']} duplicate, {counts['unmarked']} unmarked, "
        f"{counts['too_long']} too long, {counts['invalid']} invalid.\n"
    )
    if not written:
        sys.stdout.write("Nothing was written; an earlier result is unchanged.\n")
        return 1
    sys.stdout.write(f"Saved in {CHECKED_DIR}. It holds your chats: keep it on this machine.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
