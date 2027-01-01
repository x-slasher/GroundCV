"""License check (R31, R50, hard rule 8): no GPL or AGPL Python dependency; LGPL only as an
unmodified library listed under "Third-party licences" in docs/ARCHITECTURE.md.

Reads every installed distribution's metadata (License, License-Expression and classifiers);
`licenses_override.yaml` fills in packages whose metadata is missing or unclear.

Usage: uv run python scripts/check_licenses.py   (exit 1 on a problem)
"""

from __future__ import annotations

import re
import sys
from importlib.metadata import distributions
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
OVERRIDES = ROOT / "licenses_override.yaml"
# Tools that are separate programs or dev-only wrappers, never imported by GroundCV.
SEPARATE_PROGRAMS = {"shellcheck-py"}


def license_of(dist: object) -> str:
    meta = dist.metadata  # type: ignore[attr-defined]
    parts = [meta.get("License-Expression") or "", meta.get("License") or ""]
    parts += [c for c in meta.get_all("Classifier") or [] if c.startswith("License ::")]
    text = " | ".join(p for p in parts if p)
    return text[:300]


def classify(text: str) -> str:
    """agpl, gpl, lgpl or ok."""
    t = text.upper()
    if re.search(r"\bAGPL|AFFERO", t):
        return "agpl"
    if re.search(r"\bLGPL|LESSER GENERAL PUBLIC", t):
        return "lgpl"
    if re.search(r"\bGPL\b|GPL-[23]|GNU GENERAL PUBLIC", t):
        return "gpl"
    return "ok"


def licence_notes() -> str:
    """The "Third-party licences" section of docs/ARCHITECTURE.md; empty when it is missing."""
    text = (ROOT.parent / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    found = re.search(r"^## Third-party licences\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    return found[1] if found else ""


def check() -> list[str]:
    overrides = {}
    if OVERRIDES.is_file():
        overrides = yaml.safe_load(OVERRIDES.read_text(encoding="utf-8")) or {}
    notes = licence_notes().lower()
    problems = []
    for dist in distributions():
        name = (dist.metadata["Name"] or "").lower()
        if not name or name == "groundcv" or name in SEPARATE_PROGRAMS:
            continue
        text = str(overrides.get(name, "")) or license_of(dist)
        kind = classify(text)
        if kind in ("agpl", "gpl"):
            problems.append(f"{name}: {kind.upper()} ({text[:80]})")
        elif kind == "lgpl" and name not in notes:
            problems.append(f"{name}: LGPL but not listed in docs/ARCHITECTURE.md (R50)")
    return problems


def main() -> int:
    problems = check()
    for problem in problems:
        print(problem)
    print("License check: " + ("FAILED" if problems else "OK"))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
