"""Owner review of teacher examples (Stage 9, build 3).

    uv run python -m training.review --task route

Shows a random sample of the kept teacher examples (max(10%, 30) per task, fixed seed) and
records accept or reject for each in training/data/review/<task>.json. If more than 5% of the
sample is rejected, the whole task's set is held: fix the filters and rerun the teacher. Only
a task whose review is complete and not held reaches the dataset (training/dataset.py).
Everything shown is synthetic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from training.config import DATA_DIR, Review, load_config
from training.tasks import TASKS, Outcome

TEACHER_DIR = DATA_DIR / "teacher"
REVIEW_DIR = DATA_DIR / "review"
Status = Literal["accepted", "held", "incomplete", "stale"]


def load_outcomes(task: str, directory: Path = TEACHER_DIR) -> list[Outcome]:
    path = directory / f"{task}.jsonl"
    return [
        Outcome.model_validate_json(x) for x in path.read_text(encoding="utf-8").splitlines() if x
    ]


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def sample_size(kept: int, review: Review) -> int:
    return min(kept, max(math.ceil(kept * review.fraction), review.minimum))


def sample_ids(outcomes: Sequence[Outcome], review: Review, seed: int) -> list[str]:
    kept = sorted(o.input_id for o in outcomes if o.reason == "kept")
    rng = random.Random(f"review:{seed}")
    return sorted(rng.sample(kept, sample_size(len(kept), review)))


@dataclass
class ReviewState:
    task: str
    teacher_hash: str
    sampled: list[str]
    decisions: dict[str, str]

    def to_json(self) -> str:
        return json.dumps(self.__dict__, indent=1, sort_keys=True)


def status(state: ReviewState, review: Review, teacher_hash: str) -> Status:
    if state.teacher_hash != teacher_hash:
        return "stale"  # the teacher was rerun after this review
    decided = [state.decisions.get(i) for i in state.sampled]
    if any(d not in ("accept", "reject") for d in decided):
        return "incomplete"
    rejected = sum(d == "reject" for d in decided)
    return "held" if rejected > review.max_reject * len(decided) else "accepted"


def load_state(task: str, directory: Path = REVIEW_DIR) -> ReviewState | None:
    path = directory / f"{task}.json"
    if not path.is_file():
        return None
    return ReviewState(**json.loads(path.read_text(encoding="utf-8")))


def save_state(state: ReviewState, directory: Path = REVIEW_DIR) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{state.task}.json").write_text(state.to_json() + "\n", encoding="utf-8")


def show(outcome: Outcome) -> str:
    parts = []
    for example in outcome.examples:
        user = next((m["content"] for m in example.messages if m["role"] == "user"), "")
        parts.append(f"--- {outcome.input_id} ({example.prompt})\n{user}\n=> {example.reply}")
    return "\n".join(parts)


def main(argv: list[str] | None = None, *, ask: Callable[[str], str] = input) -> int:
    parser = argparse.ArgumentParser(description="Review a sample of teacher examples.")
    parser.add_argument("--task", choices=TASKS, required=True)
    args = parser.parse_args(argv)
    config = load_config()
    teacher_file = TEACHER_DIR / f"{args.task}.jsonl"
    outcomes = load_outcomes(args.task)
    by_id = {o.input_id: o for o in outcomes}
    current = file_hash(teacher_file)
    state = load_state(args.task)
    if state is None or state.teacher_hash != current:
        state = ReviewState(
            args.task, current, sample_ids(outcomes, config.review, config.seed), {}
        )
    for input_id in state.sampled:
        if input_id in state.decisions:
            continue
        sys.stdout.write(show(by_id[input_id]) + "\n")
        answer = ask("Accept? [a]ccept / [r]eject / [q]uit: ").strip().lower()
        if answer.startswith("q"):
            break
        state.decisions[input_id] = "reject" if answer.startswith("r") else "accept"
        save_state(state)
    save_state(state)
    sys.stdout.write(f"{args.task}: review {status(state, config.review, current)}.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
