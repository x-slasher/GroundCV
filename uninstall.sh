#!/usr/bin/env bash
# Remove GroundCV's service, launcher and built files. Asks before deleting your profile
# (stored CV, facts, answers). Leaves Ollama and its models in place.
#
#   ./uninstall.sh            remove, asking before deleting the profile
#   ./uninstall.sh --dry-run  print what would be removed
set -euo pipefail

DRY=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY=1 ;;
    -h|--help) sed -n '2,7p' "$0"; exit 0 ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done

ROOT="$(cd "$(dirname "$0")" && pwd)"
HOME_DIR="${GROUNDCV_HOME:-$HOME/.groundcv}"
SERVICE="$HOME/.config/systemd/user/groundcv.service"
LAUNCHER="$HOME/.local/bin/groundcv-app"
AGENT="com.groundcv.app"
AGENT_FILE="$HOME/Library/LaunchAgents/$AGENT.plist"

run() {
  printf '  $ %s\n' "$*"
  if [[ $DRY -eq 0 ]]; then "$@"; fi
}

echo "== Service and launcher"
if [[ "$(uname -s)" == "Darwin" ]]; then
  if launchctl print "gui/$(id -u)/$AGENT" >/dev/null 2>&1; then
    run launchctl bootout "gui/$(id -u)/$AGENT" || true
    # Wait until the app has stopped, so that it writes nothing after its files are removed.
    waited=0
    while [[ $DRY -eq 0 && $waited -lt 30 ]] \
      && launchctl print "gui/$(id -u)/$AGENT" >/dev/null 2>&1; do
      sleep 1
      waited=$((waited + 1))
    done
  fi
  [[ -f "$AGENT_FILE" ]] && run rm -f "$AGENT_FILE"
  [[ -f "$HOME_DIR/server.log" ]] && run rm -f "$HOME_DIR/server.log"
elif [[ -f "$SERVICE" ]]; then
  if command -v systemctl >/dev/null 2>&1; then
    run systemctl --user disable --now groundcv.service || true
  fi
  run rm -f "$SERVICE"
fi
[[ -f "$LAUNCHER" ]] && run rm -f "$LAUNCHER"

echo "== Built files"
run rm -rf "$ROOT/frontend/dist" "$ROOT/frontend/node_modules" "$ROOT/backend/.venv"

echo "== Your profile ($HOME_DIR)"
if [[ -d "$HOME_DIR" ]]; then
  reply=""
  printf '  Delete your stored CV, facts, answers and downloaded ONNX models? [y/N] '
  read -r reply || true
  echo
  if [[ "$reply" =~ ^[Yy]([Ee][Ss])?$ ]]; then
    run rm -rf "$HOME_DIR"
  else
    echo "  Kept. Delete it later with: rm -rf \"$HOME_DIR\""
  fi
fi

echo "== Ollama"
echo "  Ollama and its models were left in place. To remove the models:"
echo "    ollama rm gemma4:e4b qwen3-embedding:0.6b"
if [[ "$(uname -s)" == "Darwin" ]]; then
  echo "== Homebrew"
  echo "  LibreOffice, Node.js and uv (with the Python it downloaded) were left in place too."
fi
