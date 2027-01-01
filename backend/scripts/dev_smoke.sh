#!/usr/bin/env bash
# DECISIONS 65: build the development container (service "dev"), start it and check it from
# outside. Uses its own project name and data volume and removes only those. It needs ports 5173
# and 8090, so stop your own development container first. Needs Docker Engine on Linux; Ollama is
# not needed.
#
#   scripts/dev_smoke.sh            compose.yaml
#   scripts/dev_smoke.sh --desktop  compose.desktop.yaml
set -euo pipefail
cd "$(dirname "$0")/../.."

FILE=compose.yaml
PROJECT=groundcv-dev-smoke
PORTS=(5173 8090)
case "${1:-}" in
  "") ;;
  --desktop) FILE=compose.desktop.yaml; PROJECT=groundcv-dev-smoke-desktop; PORTS=(5173) ;;
  *) echo "Usage: scripts/dev_smoke.sh [--desktop]" >&2; exit 2 ;;
esac

GROUNDCV_UID="$(id -u)"
GROUNDCV_GID="$(id -g)"
export GROUNDCV_UID GROUNDCV_GID COMPOSE_PROFILES=dev
URL="http://127.0.0.1:5173"
MARK="backend/.dev-smoke-$$"
compose() { docker compose -f "$FILE" -p "$PROJECT" "$@"; }
fail() { echo "FAILED: $1" >&2; exit 1; }
listeners() { ss -Hltn "sport = :$1" | awk '{print $4}'; }
cleanup() {
  local rc=$?
  if [[ $rc -ne 0 ]]; then compose logs --tail 30 dev >&2 || true; fi
  rm -f "$MARK"
  compose down -v >/dev/null 2>&1 || true
  exit "$rc"
}

for port in "${PORTS[@]}"; do
  [[ -z "$(listeners "$port")" ]] || fail "port $port is in use; stop the program that uses it"
done
trap cleanup EXIT
compose build dev
compose up -d dev

echo "The page and the API answer, on this computer only"
for _ in {1..90}; do
  curl -fsS "$URL/api/health" >/dev/null 2>&1 && break
  [[ -n "$(compose ps -q dev)" ]] || fail "the container ended"
  sleep 1
done
curl -fsS "$URL/api/health" >/dev/null || fail "no API behind the page"
page="$(curl -fsS "$URL/")"
[[ "$page" == *"<html"* ]] || fail "no web page"
[[ "$page" == *"/@vite/client"* ]] || fail "the page does not reload by itself"
for port in "${PORTS[@]}"; do
  listening="$(listeners "$port")"
  [[ "$listening" == "127.0.0.1:$port" ]] || fail "listens on: $listening"
done
code="$(curl -s -o /dev/null -w '%{http_code}' -H 'Host: example.com' "$URL/api/health")"
[[ "$code" == 403 ]] || fail "another host name got $code"
code="$(curl -s -o /dev/null -w '%{http_code}' -X POST -H "Origin: $URL" "$URL/api/sessions")"
[[ "$code" == 200 ]] || fail "the page may not use the API: $code"

echo "New files in the project folder belong to you; no special rights"
compose exec -T dev sh -c "echo made-up >/work/groundcv/$MARK"
[[ "$(stat -c '%u:%g' "$MARK")" == "$GROUNDCV_UID:$GROUNDCV_GID" ]] || fail "wrong owner"
rm -f "$MARK"
compose exec -T dev grep -q '^CapEff:[[:space:]]*0*$' /proc/self/status || fail "has capabilities"

echo "Stops cleanly"
compose stop dev
code="$(compose ps -a --format '{{.ExitCode}}' dev)"
[[ "$code" == 0 ]] || fail "ended with $code"

echo "Python and web tests run inside"
compose run --rm -T dev pytest tests/stage17 -q -p no:cacheprovider || fail "Python tests"
compose run --rm -T dev npm --prefix ../frontend test || fail "web tests"

echo "DEV CONTAINER SMOKE TEST PASSED"
