#!/usr/bin/env bash
# GroundCV installer for Ubuntu and Debian (PLAN 9, DECISIONS 25 to 27).
#
#   ./install.sh            install, asking before every download
#   ./install.sh --yes      answer yes to every download question
#   ./install.sh --dry-run  print every step without changing anything (safe to run twice)
#
# Ollama must already be installed; if it is missing this script prints the official install
# command and stops. Models are downloaded only after asking (shows the size first).
set -euo pipefail

YES=0
DRY=0
for arg in "$@"; do
  case "$arg" in
    --yes) YES=1 ;;
    --dry-run) DRY=1 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done

ROOT="$(cd "$(dirname "$0")" && pwd)"
BACKEND="$ROOT/backend"    # Python project (uv)
FRONTEND="$ROOT/frontend"  # web app (npm)
HOME_DIR="${GROUNDCV_HOME:-$HOME/.groundcv}"
CHAT_MODEL="${GROUNDCV_MODEL:-gemma4:e4b}"
EMBED_MODEL="${GROUNDCV_EMBED_MODEL:-qwen3-embedding:0.6b}"
APT_PACKAGES=(libreoffice-writer poppler-utils fonts-crosextra-carlito fonts-crosextra-caladea
  fonts-liberation fontconfig nodejs npm curl)
MIN_FREE_GB=12
MIN_NODE=20

step() { printf '\n== %s\n' "$1"; }
run() {
  # Print the command; run it unless this is a dry run.
  printf '  $ %s\n' "$*"
  if [[ $DRY -eq 0 ]]; then "$@"; fi
}
ask() {
  # ask "question" -> 0 for yes. --yes answers yes without reading stdin.
  if [[ $YES -eq 1 ]]; then return 0; fi
  local reply=""
  printf '  %s [y/N] ' "$1"  # printed even when input is not a terminal
  read -r reply || true
  echo
  [[ "$reply" =~ ^[Yy]([Ee][Ss])?$ ]]
}
model_size() {
  case "$1" in
    gemma4:e4b) echo "6.6 GB" ;;
    qwen3.5:4b) echo "3.3 GB" ;;
    qwen3-embedding:0.6b) echo "0.6 GB" ;;
    *) echo "unknown size" ;;
  esac
}

step "Checking the system"
if [[ -r /etc/os-release ]]; then
  # shellcheck disable=SC1091
  . /etc/os-release
fi
if [[ "${ID:-}" != "ubuntu" && "${ID:-}" != "debian" && "${ID_LIKE:-}" != *debian* ]]; then
  echo "GroundCV v1 supports Ubuntu and Debian only (found: ${ID:-unknown})." >&2
  exit 1
fi
echo "  OS: ${PRETTY_NAME:-$ID}"
SUDO=""
if [[ $EUID -ne 0 ]]; then
  if command -v sudo >/dev/null 2>&1; then SUDO="sudo"; else
    echo "sudo is needed to install system packages." >&2; exit 1
  fi
fi
free_gb=$(df -Pk "$HOME" | awk 'NR==2 {print int($4 / 1024 / 1024)}')
echo "  Free disk space: ${free_gb} GB"
if (( free_gb < MIN_FREE_GB )); then
  echo "GroundCV needs about ${MIN_FREE_GB} GB free (models included)." >&2
  exit 1
fi

step "Ollama"
if ! command -v ollama >/dev/null 2>&1; then
  echo "  Ollama is not installed. Install it first with the official command:"
  echo "    curl -fsSL https://ollama.com/install.sh | sh"
  echo "  Then run this installer again."
  exit 1
fi
echo "  Found: $(ollama --version 2>/dev/null | head -1)"

step "System packages"
present() {
  # What each package provides, checked directly (the same tool may come from another package).
  case "$1" in
    libreoffice-writer) command -v soffice >/dev/null 2>&1 || command -v libreoffice >/dev/null 2>&1 ;;
    poppler-utils) command -v pdftoppm >/dev/null 2>&1 ;;
    fonts-crosextra-carlito) fc-list 2>/dev/null | grep -i carlito >/dev/null ;;
    fonts-crosextra-caladea) fc-list 2>/dev/null | grep -i caladea >/dev/null ;;
    fonts-liberation) fc-list 2>/dev/null | grep -i liberation >/dev/null ;;
    fontconfig) command -v fc-match >/dev/null 2>&1 ;;
    nodejs) command -v node >/dev/null 2>&1 ;;
    *) command -v "$1" >/dev/null 2>&1 || dpkg -s "$1" >/dev/null 2>&1 ;;
  esac
}
missing_pkgs=()
for pkg in "${APT_PACKAGES[@]}"; do
  present "$pkg" || missing_pkgs+=("$pkg")
done
if (( ${#missing_pkgs[@]} )); then
  run $SUDO apt-get update
  run $SUDO apt-get install -y "${missing_pkgs[@]}"
else
  echo "  All present."
fi

step "uv (Python package manager)"
if command -v uv >/dev/null 2>&1; then
  echo "  Found: $(uv --version)"
else
  echo "  uv is missing; installing it with the official installer."
  if [[ $DRY -eq 0 ]]; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  else
    echo '  $ curl -LsSf https://astral.sh/uv/install.sh | sh'
  fi
fi

step "Language models (Ollama)"
installed="$(ollama list 2>/dev/null | awk 'NR>1 {print $1}')"
for model in "$CHAT_MODEL" "$EMBED_MODEL"; do
  if grep -qx "$model" <<<"$installed"; then
    echo "  $model: installed."
    continue
  fi
  size="$(model_size "$model")"
  if [[ $DRY -eq 1 && $YES -eq 1 ]]; then
    echo "  Would download $model ($size)."
  elif ask "Download $model ($size)?"; then
    run ollama pull "$model"
  else
    echo "  Skipped $model. GroundCV needs it before it can analyse a CV."
  fi
done

step "Python dependencies"
sync_args=(--project "$BACKEND" --no-dev)
echo "  Optional: the MCP server lets an MCP assistant use GroundCV (groundcv mcp)."
echo "  Results it returns go to that assistant, which may run in the cloud."
if [[ $YES -eq 0 ]] && ask "Install the optional MCP server?"; then
  sync_args+=(--extra mcp)
fi
run uv sync "${sync_args[@]}"

step "ONNX models (reranker and grounding check)"
download_args=()
[[ $YES -eq 1 ]] && download_args+=(--yes)
[[ $DRY -eq 1 ]] && download_args+=(--dry-run)
run uv run --project "$BACKEND" python "$BACKEND/scripts/download_models.py" "${download_args[@]}"

step "Web app"
node_major=0
if command -v node >/dev/null 2>&1; then node_major=$(node -p 'process.versions.node.split(".")[0]'); fi
if (( node_major >= MIN_NODE )); then
  run npm --prefix "$FRONTEND" ci --no-audit --no-fund
  run npm --prefix "$FRONTEND" run build
else
  echo "  Node.js $MIN_NODE or newer is needed to build the web app (found: ${node_major})."
  echo "  Install a newer Node.js (for example from https://nodejs.org) and run this again."
  [[ $DRY -eq 1 ]] || exit 1
fi

step "App folder and service"
run mkdir -p "$HOME_DIR"
run chmod 700 "$HOME_DIR"  # your CV and answers: readable by you only
SERVICE_DIR="$HOME/.config/systemd/user"
SERVICE="$SERVICE_DIR/groundcv.service"
LAUNCHER="$HOME/.local/bin/groundcv-app"
echo "  Service file: $SERVICE"
echo "  Launcher: $LAUNCHER"
if [[ $DRY -eq 0 ]]; then
  mkdir -p "$SERVICE_DIR" "$(dirname "$LAUNCHER")"
  cat >"$SERVICE" <<UNIT
[Unit]
Description=GroundCV (local CV tailoring assistant)
After=network.target

[Service]
WorkingDirectory=$BACKEND
ExecStart=$(command -v uv) run --project $BACKEND groundcv serve
Restart=on-failure

[Install]
WantedBy=default.target
UNIT
  cat >"$LAUNCHER" <<LAUNCH
#!/usr/bin/env bash
exec $(command -v uv) run --project "$BACKEND" groundcv serve
LAUNCH
  chmod +x "$LAUNCHER"
fi
if command -v systemctl >/dev/null 2>&1 && systemctl --user show-environment >/dev/null 2>&1; then
  run systemctl --user daemon-reload
  run systemctl --user enable --now groundcv.service
  echo "  GroundCV starts with your session."
else
  echo "  No user systemd here; start GroundCV with: $LAUNCHER"
fi

step "Done"
echo "  Open http://127.0.0.1:8080 in your browser."
if [[ $DRY -eq 0 ]] && command -v xdg-open >/dev/null 2>&1; then
  (sleep 2 && xdg-open "http://127.0.0.1:8080" >/dev/null 2>&1) &
fi
exit 0
