"""CI: fail when a test that must run on this system was skipped.

Usage: uv run python scripts/check_skips.py needs_windows FOLDER
FOLDER holds the summary-*.json files written through GROUNDCV_GATE_SUMMARY (tests/conftest.py).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PARTS = ("fast", "libreoffice", "models")


def main(marker: str, folder: str) -> int:
    ran, skipped = 0, []
    for part in PARTS:
        data = json.loads((Path(folder) / f"summary-{part}.json").read_text(encoding="utf-8"))
        ran += data["outcomes"].get(marker, {}).get("passed", 0)
        for name in (marker, "needs_lo", "needs_models", "needs_mcp"):
            skipped += data["skipped"].get(name, [])
    print(f"{marker} tests passed: {ran}; skipped tests that must run here: {skipped}")
    return 1 if skipped or not ran else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
