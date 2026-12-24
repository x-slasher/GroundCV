"""Training dataset (Stage 9, build 5).

    uv run python -m training.dataset [--include FILE ...] [--local-only]

Turns the reviewed teacher examples into chat-format JSON lines under training/out/dataset/
(gitignored): system = the prompt file, user = the wrapped variables, assistant = the JSON
reply, split into train and validation by a stable hash. Only tasks whose review is
accepted are used. Every example must still match the current prompt file byte for byte,
parse against its schema and fit `num_ctx` (hard rule 11); others are dropped and counted.
The prompt-file hashes are stored, so a later prompt edit marks the dataset stale.

Captured real sessions (the R13 developer flag) can be added with `--include`, but any path
under private/ is refused unless `--local-only` says training runs on this machine (owner
decision 4: off by default; real data never goes to a rented machine).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ValidationError

from conversation.router import RouteReply
from core.budget import estimate_messages
from core.config import get_settings
from core.gaps import ParseReply
from core.jd import JDReply
from core.llm import load_prompt
from training.config import OUT_DIR, ROOT, load_config
from training.review import TEACHER_DIR, file_hash, load_outcomes, load_state, status
from training.tasks import TASKS, Example

PRIVATE_DIR = ROOT.parent / "private"  # next to backend/, as in core/capture.py
DATASET_DIR = OUT_DIR / "dataset"
SCHEMAS: dict[str, type[BaseModel]] = {
    "route": RouteReply,
    "parse_answers": ParseReply,
    "extract_jd": JDReply,
}


class PrivatePathRefused(PermissionError):
    pass


def prompt_hashes(prompts: Sequence[str]) -> dict[str, str]:
    return {p: hashlib.sha256(load_prompt(p).encode("utf-8")).hexdigest()[:16] for p in prompts}


def is_stale(meta: dict) -> bool:
    """True when any prompt file changed since the dataset was built."""
    stored = meta.get("prompt_hashes", {})
    return stored != prompt_hashes(sorted(stored))


def check_include(path: Path, local_only: bool) -> None:
    resolved = path.resolve()
    if (
        resolved == PRIVATE_DIR.resolve() or PRIVATE_DIR.resolve() in resolved.parents
    ) and not local_only:
        raise PrivatePathRefused(
            f"{path.name}: files under private/ stay on this machine. Use --local-only and train "
            "here, or leave them out (owner decision 4)."
        )


def chat_line(example: Example) -> dict:
    return {"messages": [*example.messages, {"role": "assistant", "content": example.reply}]}


def example_problem(example: Example, num_ctx: int, chars_per_token: float) -> str:
    """'' if the example is usable, else the drop reason."""
    if example.prompt not in SCHEMAS:
        return "other_prompt"
    system = next((m["content"] for m in example.messages if m["role"] == "system"), None)
    if system != load_prompt(example.prompt):
        return "stale_prompt"
    try:
        SCHEMAS[example.prompt].model_validate_json(example.reply)
    except ValidationError:
        return "schema"
    if estimate_messages(chat_line(example)["messages"], chars_per_token) > num_ctx:
        return "too_long"
    return ""


def _is_val(line: dict, fraction: float) -> bool:
    digest = hashlib.sha256(json.dumps(line, sort_keys=True).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") / 2**32 < fraction


@dataclass
class BuildResult:
    train: int = 0
    val: int = 0
    dropped: Counter = field(default_factory=Counter)
    held_tasks: dict[str, str] = field(default_factory=dict)


def collect(
    tasks: Sequence[str],
    teacher_dir: Path = TEACHER_DIR,
    review_dir: Path | None = None,
) -> tuple[list[Example], dict[str, str]]:
    """Examples from tasks whose review is accepted, and the status of the others."""
    config = load_config()
    examples: list[Example] = []
    held: dict[str, str] = {}
    check_path = teacher_dir.parent / "teacher_check.json"
    check = json.loads(check_path.read_text())["tasks"] if check_path.is_file() else {}
    for task in tasks:
        if task in check and not check[task]["use"]:
            held[task] = "teacher not better than the base (S9-L01)"
            continue
        teacher_file = teacher_dir / f"{task}.jsonl"
        if not teacher_file.is_file():
            held[task] = "no teacher file"
            continue
        state = load_state(task, review_dir) if review_dir else load_state(task)
        result = status(state, config.review, file_hash(teacher_file)) if state else "incomplete"
        if result != "accepted":
            held[task] = f"review {result}"
            continue
        for outcome in load_outcomes(task, teacher_dir):
            if outcome.reason == "kept":
                examples += outcome.examples
    return examples, held


def load_included(paths: Sequence[Path], local_only: bool) -> list[Example]:
    out: list[Example] = []
    for path in paths:
        check_include(path, local_only)
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(Example.model_validate_json(line))
    return out


def build(
    examples: Sequence[Example], out_dir: Path = DATASET_DIR, *, held: dict | None = None
) -> BuildResult:
    settings = get_settings()
    config = load_config()
    result = BuildResult(held_tasks=dict(held or {}))
    out_dir.mkdir(parents=True, exist_ok=True)
    train, val = [], []
    for example in examples:
        problem = example_problem(example, settings.num_ctx, settings.chars_per_token)
        if problem:
            result.dropped[problem] += 1
            continue
        line = chat_line(example)
        (val if _is_val(line, config.train.val_fraction) else train).append(line)
    for name, rows in (("train", train), ("val", val)):
        (out_dir / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
        )
    result.train, result.val = len(train), len(val)
    meta = {
        "prompt_hashes": prompt_hashes(sorted(SCHEMAS)),
        "train": result.train,
        "val": result.val,
        "dropped": dict(result.dropped),
        "held_tasks": result.held_tasks,
    }
    body = (out_dir / "train.jsonl").read_bytes() + (out_dir / "val.jsonl").read_bytes()
    meta["dataset_hash"] = hashlib.sha256(body).hexdigest()[:12]
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the chat dataset from reviewed examples.")
    parser.add_argument("--include", type=Path, action="append", default=[])
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args(argv)
    config = load_config()
    try:
        included = load_included(args.include, args.local_only)
    except PrivatePathRefused as e:
        sys.stdout.write(f"{e}\n")
        return 2
    examples, held = collect([t for t in config.tasks if t in TASKS])
    result = build([*examples, *included], held=held)
    sys.stdout.write(
        f"Dataset: {result.train} train, {result.val} validation; dropped {dict(result.dropped)}; "
        f"held tasks {result.held_tasks or 'none'}.\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
