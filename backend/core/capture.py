"""Developer capture flag for Stage 9 training data (R13, the one exception to hard rule 6).

Off by default. With GROUNDCV_TRAINING_CAPTURE=1, each successful model call (prompt name,
messages, reply) is appended as one JSON line to private/training/<date>.jsonl, and only
when GroundCV runs from a source checkout: the repository's private/ folder (gitignored,
next to backend/) must already exist. An installed copy has no such folder and ignores
the flag, so a release never captures anything. Logs say only that capture is on and how
many calls were written, never the content.
"""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from core.config import Settings

log = logging.getLogger(__name__)

SOURCE_ROOT = Path(__file__).resolve().parents[2]  # the repository root (backend/..)
_written = 0


def capture_dir(settings: Settings, root: Path | None = None) -> Path | None:
    """private/training/ when the flag is on in a source checkout, else None."""
    if not settings.training_capture:
        return None
    private = (root or SOURCE_ROOT) / "private"
    if not private.is_dir():
        return None
    return private / "training"


def record(
    settings: Settings,
    prompt_name: str,
    messages: list[dict],
    result: Any,
    root: Path | None = None,
) -> bool:
    """Append one call; True if it was written."""
    global _written
    folder = capture_dir(settings, root)
    if folder is None:
        return False
    if isinstance(result, BaseModel):
        reply = result.model_dump_json()
    elif isinstance(result, dict):
        reply = json.dumps(result, ensure_ascii=False)
    else:
        reply = str(result)
    line = {
        "prompt": prompt_name,
        "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
        "reply": reply,
    }
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{date.today().isoformat()}.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(line, ensure_ascii=False) + "\n")
    _written += 1
    if _written == 1 or _written % 50 == 0:
        log.info("training capture on calls_written=%d", _written)
    return True
