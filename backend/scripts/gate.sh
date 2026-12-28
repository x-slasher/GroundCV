#!/usr/bin/env bash
# Stage gate: lint plus every test from stage 0 to N. Usage: scripts/gate.sh N [--live]
set -euo pipefail

usage() { echo "Usage: scripts/gate.sh N [--live]" >&2; exit 2; }
[[ $# -ge 1 && "$1" =~ ^[0-9]+$ ]] || usage
N="$1"
LIVE=0
if [[ $# -ge 2 ]]; then
  [[ "$2" == "--live" ]] || usage
  LIVE=1
fi

cd "$(dirname "$0")/.."

DIRS=()
for ((i = 0; i <= N; i++)); do
  if [[ ! -d "tests/stage$i" ]]; then
    echo "Gate $N: tests/stage$i does not exist." >&2
    exit 1
  fi
  DIRS+=("tests/stage$i")
done

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
FAIL=0

echo "== Lint"
uv run ruff check . || FAIL=1
uv run ruff format --check . || FAIL=1

run_pytest() {
  local name="$1"; shift
  local rc=0
  echo "== Tests ($name)"
  GROUNDCV_GATE_SUMMARY="$TMP/$name.json" uv run pytest "${DIRS[@]}" -q -rs "$@" || rc=$?
  # Exit code 5 means no tests were collected for this selection, which is not a failure.
  if [[ $rc -ne 0 && $rc -ne 5 ]]; then FAIL=1; fi
}

run_pytest fast -m "not live"
if [[ $LIVE -eq 1 ]]; then
  run_pytest live -m live --live
fi

echo "== Summary (gate $N$([[ $LIVE -eq 1 ]] && echo ' --live'))"
# Skips allowed in a gate: needs_lo (no LibreOffice), needs_models (models not downloaded),
# needs_training (the optional Stage 9 training extra is not installed), needs_mcp (the
# optional Stage 10 MCP extra is not installed), needs_mac and needs_windows (the Mac and Windows
# CI jobs run them), live tests in the fast run, and S0-T11 until tests/stage0/token_refs.json exists (R63).
# Any other skip fails the gate: a test that silently skips is not a passing test.
uv run python - "$TMP" <<'PY' || FAIL=1
import json, sys
from pathlib import Path

ALLOWED_MARKERS = {"needs_lo", "needs_models", "needs_training", "needs_mcp", "needs_mac", "needs_windows", "live"}
ALLOWED_TESTS = ("test_s0_t11_",)
bad = []
for path in sorted(Path(sys.argv[1]).glob("*.json")):
    data = json.loads(path.read_text())
    print(f"{path.stem}:")
    for marker, counts in sorted(data["outcomes"].items()):
        parts = ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
        print(f"  {marker:<13} {parts}")
    for marker, nodes in data["skipped"].items():
        if marker in ALLOWED_MARKERS:
            continue
        bad += [n for n in nodes if not any(a in n for a in ALLOWED_TESTS)]
if bad:
    print("Skipped tests that the gate does not allow:")
    for node in bad:
        print(f"  {node}")
    sys.exit(1)
PY

if [[ $FAIL -ne 0 ]]; then
  echo "GATE $N FAILED"
  exit 1
fi
echo "GATE $N PASSED"
