#!/usr/bin/env bash
# S17-T06 to T10: build the image, start it as compose.yaml says and check it from outside.
# Uses its own project name, port and data volume, and removes only those, so a GroundCV that
# is already in use is not touched. Needs Docker Engine on Linux; Ollama is not needed.
#
#   scripts/docker_smoke.sh            compose.yaml
#   scripts/docker_smoke.sh --desktop  compose.desktop.yaml, with a stand-in for Ollama (S17-T13)
set -euo pipefail
cd "$(dirname "$0")/../.."

FILE=compose.yaml
PROJECT=groundcv-smoke
case "${1:-}" in
  "") ;;
  --desktop) FILE=compose.desktop.yaml; PROJECT=groundcv-smoke-desktop ;;
  *) echo "Usage: scripts/docker_smoke.sh [--desktop]" >&2; exit 2 ;;
esac

export GROUNDCV_API_PORT="${GROUNDCV_SMOKE_PORT:-18080}"
URL="http://127.0.0.1:$GROUNDCV_API_PORT"
compose() { docker compose -f "$FILE" -p "$PROJECT" "$@"; }
inside() { compose exec -T groundcv "$@"; }
fail() { echo "FAILED: $1" >&2; exit 1; }
cleanup() {
  local rc=$?
  if [[ $rc -ne 0 ]]; then compose logs --tail 30 >&2 || true; fi
  if [[ -n "${STAND_IN:-}" ]]; then kill "$STAND_IN" 2>/dev/null || true; fi
  compose down -v >/dev/null 2>&1 || true
  exit "$rc"
}

if ss -Hltn "sport = :$GROUNDCV_API_PORT" | grep -q .; then
  fail "port $GROUNDCV_API_PORT is in use; set GROUNDCV_SMOKE_PORT"
fi
trap cleanup EXIT
compose build
compose up -d --wait --wait-timeout 90

echo "S17-T06: page and API answer on this computer only"
page="$(curl -fsS "$URL/")"
[[ "$page" == *"<html"* ]] || fail "no web page"
curl -fsS "$URL/api/health" >/dev/null || fail "no API"
listening="$(ss -Hltn "sport = :$GROUNDCV_API_PORT" | awk '{print $4}')"
[[ "$listening" == "127.0.0.1:$GROUNDCV_API_PORT" ]] || fail "listens on: $listening"
code="$(curl -s -o /dev/null -w '%{http_code}' -H 'Host: example.com' "$URL/")"
[[ "$code" == 403 ]] || fail "another host name got $code"

if [[ "$FILE" == compose.desktop.yaml ]]; then
  echo "S17-T13: Ollama on the computer is reached, and noticed when it is not there"
  health="$(curl -fsS "$URL/api/health")"
  [[ "$health" == *'"ollama":false'* ]] || fail "Ollama reported without one: $health"
  # Docker Engine gives host.docker.internal this address; on Docker Desktop it is the computer.
  gateway="$(inside python -c 'import socket; print(socket.gethostbyname("host.docker.internal"))')"
  python3 - "$gateway" <<'PY' &
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

class Tags(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"models": [{"name": "gemma4:e4b"}]}')

    def log_message(self, *args):
        pass

HTTPServer((sys.argv[1], 11434), Tags).serve_forever()
PY
  STAND_IN=$!
  for _ in {1..10}; do
    health="$(curl -fsS "$URL/api/health")"
    [[ "$health" == *'"ollama":true'* ]] && break
    sleep 0.5
  done
  [[ "$health" == *'"ollama":true'* ]] || fail "Ollama not reached: $health"
  # An upload carries an Origin header; the app must see the address the browser used.
  code="$(curl -s -o /dev/null -w '%{http_code}' -X POST -H "Origin: $URL" "$URL/api/sessions")"
  [[ "$code" == 200 ]] || fail "the page may not use the API: $code"
fi

echo "S17-T07: normal user, no rights, read-only"
[[ "$(inside id -u)" == 1000 ]] || fail "runs as root"
inside grep -q '^CapEff:[[:space:]]*0*$' /proc/self/status || fail "has capabilities"
[[ "$(inside stat -c '%a %U' /data)" == "700 groundcv" ]] || fail "/data is open to others"
if inside touch /app/x 2>/dev/null; then fail "the app folder is writable"; fi

echo "S17-T08: nothing personal or unneeded in the image"
extra="$(inside sh -c 'cd /app && ls -A . backend/scripts && find . -path ./backend/.venv -prune \
  -o \( -name "*.docx" -o -name "*.pdf" -o -name .env -o -name private -o -name tests \) -print')"
expected="$(printf '%s\n' .: backend frontend '' backend/scripts: __init__.py container_forward.py \
  download_models.py)"
[[ "$extra" == "$expected" ]] || fail "unexpected files: $extra"

echo "S17-T09: DOCX to PDF with the right fonts"
inside python - <<'PY' || fail "PDF"
import asyncio, tempfile
from pathlib import Path

import pdfplumber
from docx import Document
from core.render import page_images, to_pdf

FONTS = {"Calibri": "Carlito", "Cambria": "Caladea", "Arial": "LiberationSans"}

async def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        doc = Document()
        for font in FONTS:
            doc.add_paragraph().add_run(f"Made-up line in {font}").font.name = font
        doc.save(folder / "cv.docx")
        pdf = await to_pdf(folder / "cv.docx", folder)
        with pdfplumber.open(pdf) as opened:
            used = {char["fontname"].split("+")[-1] for char in opened.pages[0].chars}
        for font, stand_in in FONTS.items():
            assert any(name.startswith(stand_in) for name in used), (font, used)
        assert len(await page_images(pdf, folder)) == 1

asyncio.run(main())
PY

echo "S17-T10: data survives a new container"
inside sh -c 'echo kept >/data/smoke'
compose up -d --force-recreate --wait --wait-timeout 90
[[ "$(inside cat /data/smoke)" == kept ]] || fail "data was lost"
models="$(inside python scripts/download_models.py --dry-run)"
[[ "$models" == *"Would download"* ]] || fail "model step"

echo "DOCKER SMOKE TEST PASSED"
