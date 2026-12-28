#!/usr/bin/env bash
# GroundCV installer: Ubuntu, Debian and Macs with Apple silicon (DECISIONS 25 to 27, 50, 51).
#
#   ./install.sh            install, asking before every download
#   ./install.sh --yes      answer yes to every download question
#   ./install.sh --dry-run  print every step without changing anything (safe to run twice)
#
# Ollama must already be installed; if it is missing this script prints the official install
# command and stops. Models are downloaded only after asking (shows the size first).
# Keep this file working in bash 3.2, the version that comes with macOS.
set -euo pipefail

YES=0
DRY=0
for arg in "$@"; do
  case "$arg" in
    --yes) YES=1 ;;
    --dry-run) DRY=1 ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done

SYSTEM="$(uname -s)"
ROOT="$(cd "$(dirname "$0")" && pwd)"
BACKEND="$ROOT/backend"    # Python project (uv)
FRONTEND="$ROOT/frontend"  # web app (npm)
HOME_DIR="${GROUNDCV_HOME:-$HOME/.groundcv}"
CHAT_MODEL="${GROUNDCV_MODEL:-gemma4:e4b}"
EMBED_MODEL="${GROUNDCV_EMBED_MODEL:-qwen3-embedding:0.6b}"
APT_PACKAGES=(libreoffice-writer fonts-crosextra-carlito fonts-crosextra-caladea
  fonts-liberation fontconfig nodejs npm curl)
MIN_FREE_GB=12
NODE_NEEDED="20.19 or newer in version 20, or 22.12 or newer,"  # as the locked Vite; see node_ok
MIN_MACOS=14
GOOD_MEMORY_GB=16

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

real_folder() {
  # The folder behind any links. The part of the path that does not exist yet stays as it is.
  local path="${1%/}" rest=""
  while [[ -n "$path" && ! -d "$path" ]]; do
    rest="/${path##*/}$rest"
    path="${path%/*}"
  done
  printf '%s%s' "$(cd "${path:-/}" && pwd -P)" "$rest"
}
lower() { printf '%s' "$1" | tr '[:upper:]' '[:lower:]'; }
check_mac_folder() {
  # macOS keeps programs started in the background out of these folders. Names are compared
  # without upper and lower case, because the Mac's disk does not tell them apart.
  local path home entry
  path="$(lower "$1")/"
  home="$(lower "$(cd "$HOME" && pwd -P)")"
  for entry in Desktop Documents Downloads "Library/Mobile Documents"; do
    if [[ "$path" == "$home/$(lower "$entry")/"* ]]; then
      [[ "$entry" == Library/* ]] && entry="iCloud Drive"
      echo "$2 is inside $entry. macOS does not let GroundCV read that folder when it" >&2
      echo "starts with your session. Move it, for example to $HOME/groundcv, and run this again." >&2
      exit 1
    fi
  done
}
check_mac() {
  local chip version memory
  chip="$(uname -m)"
  if [[ "$chip" != "arm64" ]]; then
    if [[ "$(sysctl -n hw.optional.arm64 2>/dev/null || true)" == "1" ]]; then
      echo "This terminal runs in Intel mode (Rosetta). Turn that off for the terminal app" >&2
      echo "(Get Info in Finder), open it again and run this again." >&2
    else
      echo "GroundCV needs a Mac with Apple silicon, M1 or newer (found: $chip)." >&2
    fi
    exit 1
  fi
  version="$(sw_vers -productVersion)"
  if (( ${version%%.*} < MIN_MACOS )); then
    echo "GroundCV needs macOS $MIN_MACOS or newer (found: $version)." >&2
    exit 1
  fi
  echo "  OS: macOS $version ($chip)"
  if [[ $EUID -eq 0 ]]; then
    echo "Run this as your normal user, without sudo." >&2
    exit 1
  fi
  [[ "$HOME_DIR" == /* ]] || HOME_DIR="$PWD/$HOME_DIR"  # launchd needs a full path
  check_mac_folder "$(real_folder "$ROOT")" "The project folder"
  check_mac_folder "$(real_folder "$HOME_DIR")" "The GroundCV data folder"
  memory="$(sysctl -n hw.memsize 2>/dev/null || true)"
  memory=$(( ${memory:-0} / 1024 / 1024 / 1024 ))
  if (( memory > 0 )); then
    echo "  Memory: ${memory} GB"
    if (( memory < GOOD_MEMORY_GB )); then
      echo "  Note: ${GOOD_MEMORY_GB} GB or more is recommended. With less, GroundCV may be slow or"
      echo "  the language model may not start."
    fi
  fi
}
check_linux() {
  if [[ -r /etc/os-release ]]; then
    # shellcheck disable=SC1091
    . /etc/os-release
  fi
  if [[ "${ID:-}" != "ubuntu" && "${ID:-}" != "debian" && "${ID_LIKE:-}" != *debian* ]]; then
    echo "GroundCV supports Ubuntu, Debian and macOS only (found: ${ID:-unknown})." >&2
    exit 1
  fi
  echo "  OS: ${PRETTY_NAME:-$ID}"
  SUDO=""
  if [[ $EUID -ne 0 ]]; then
    if command -v sudo >/dev/null 2>&1; then SUDO="sudo"; else
      echo "sudo is needed to install system packages." >&2; exit 1
    fi
  fi
}

step "Checking the system"
if [[ "$SYSTEM" == "Darwin" ]]; then check_mac; else check_linux; fi
free_gb=$(df -Pk "$HOME" | awk 'NR==2 {print int($4 / 1024 / 1024)}')
echo "  Free disk space: ${free_gb} GB"
if (( free_gb < MIN_FREE_GB )); then
  echo "GroundCV needs about ${MIN_FREE_GB} GB free (models included)." >&2
  exit 1
fi

if [[ "$SYSTEM" == "Darwin" ]]; then
  step "Homebrew"
  if ! command -v brew >/dev/null 2>&1 && [[ -x /opt/homebrew/bin/brew ]]; then
    export PATH="$PATH:/opt/homebrew/bin"
  fi
  if ! command -v brew >/dev/null 2>&1; then
    echo "  Homebrew is not installed. Follow the steps on its official page:"
    echo "    https://brew.sh"
    echo "  Then run this installer again."
    exit 1
  fi
  echo "  Found: $(brew --version 2>/dev/null | head -1)"
  export HOMEBREW_NO_ASK=1  # this script asks before each package, so brew need not ask again
fi

step "Ollama"
if [[ "$SYSTEM" == "Darwin" ]]; then
  # The app adds the ollama command to the PATH only if the user allows it.
  for app in /Applications/Ollama.app "$HOME/Applications/Ollama.app"; do
    if ! command -v ollama >/dev/null 2>&1 && [[ -x "$app/Contents/Resources/ollama" ]]; then
      export PATH="$PATH:$app/Contents/Resources"
    fi
  done
  if ! command -v ollama >/dev/null 2>&1; then
    echo "  Ollama is not installed. Get it from its official page and open it once:"
    echo "    https://ollama.com/download"
    echo "  Then run this installer again."
    exit 1
  fi
  if ! ollama list >/dev/null 2>&1; then
    echo "  Ollama is not running. Open the Ollama app, then run this installer again."
    echo "  (If Ollama came from Homebrew: brew services start ollama)"
    exit 1
  fi
fi
if ! command -v ollama >/dev/null 2>&1; then
  echo "  Ollama is not installed. Install it first with the official command:"
  echo "    curl -fsSL https://ollama.com/install.sh | sh"
  echo "  Then run this installer again."
  exit 1
fi
echo "  Found: $(ollama --version 2>/dev/null | head -1)"

node_version() { node -p 'process.versions.node' 2>/dev/null || echo 0; }
node_ok() {
  # node_ok 22.12.0 -> 0 if this Node.js can build the web app.
  local major minor
  IFS=. read -r major minor _ <<<"$1"
  minor="${minor:-0}"
  (( (major == 20 && minor >= 19) || (major == 22 && minor >= 12) || major > 22 ))
}
node_unusable() {
  # node_unusable "how to update it": explain and stop (a dry run goes on).
  echo "  Your Node.js is too old or does not start."
  echo "  Node.js $NODE_NEEDED is needed."
  echo "  $1 and run this again."
  [[ $DRY -eq 1 ]] || exit 1
}

step "System packages"
present() {
  # What each package provides, checked directly (the same tool may come from another package).
  case "$1" in
    libreoffice-writer) command -v soffice >/dev/null 2>&1 || command -v libreoffice >/dev/null 2>&1 ;;
    fonts-crosextra-carlito) fc-list 2>/dev/null | grep -i carlito >/dev/null ;;
    fonts-crosextra-caladea) fc-list 2>/dev/null | grep -i caladea >/dev/null ;;
    fonts-liberation) fc-list 2>/dev/null | grep -i liberation >/dev/null ;;
    fontconfig) command -v fc-match >/dev/null 2>&1 ;;
    nodejs) command -v node >/dev/null 2>&1 ;;
    *) command -v "$1" >/dev/null 2>&1 || dpkg -s "$1" >/dev/null 2>&1 ;;
  esac
}
apt_packages() {
  # Node.js is checked before anything large is downloaded: first the one that is here, then
  # the one apt installed, which is too old on some releases.
  local pkg missing_pkgs newer="Install a newer one (for example from https://nodejs.org)"
  if command -v node >/dev/null 2>&1 && ! node_ok "$(node_version)"; then node_unusable "$newer"; fi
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
  if [[ $DRY -eq 0 ]] && ! node_ok "$(node_version)"; then node_unusable "$newer"; fi
}
mac_packages() {
  # Node.js first: without it the install stops here, before anything large is downloaded.
  if command -v node >/dev/null 2>&1; then
    if node_ok "$(node_version)"; then
      echo "  Node.js: installed."
    else
      node_unusable "Update it (from Homebrew: brew upgrade node)"
    fi
  elif ask "Install Node.js with Homebrew? It builds the web app."; then
    run brew install node
    [[ $DRY -eq 1 ]] && NODE_PLANNED=1
  else
    echo "  GroundCV cannot be installed without Node.js."
    [[ $DRY -eq 1 ]] || exit 1
  fi
  if command -v soffice >/dev/null 2>&1 || [[ -d /Applications/LibreOffice.app ]] \
    || [[ -d "$HOME/Applications/LibreOffice.app" ]]; then
    echo "  LibreOffice: installed."
  elif ask "Install LibreOffice with Homebrew?"; then
    run brew install --cask libreoffice
  else
    echo "  Skipped LibreOffice. Without it GroundCV cannot make PDFs or check the layout."
  fi
  return 0
}
NODE_PLANNED=0  # a dry run that would have installed Node.js
if [[ "$SYSTEM" == "Darwin" ]]; then mac_packages; else apt_packages; fi

step "uv (Python package manager)"
if command -v uv >/dev/null 2>&1; then
  echo "  Found: $(uv --version)"
elif [[ "$SYSTEM" == "Darwin" ]]; then
  if ask "Install uv with Homebrew?"; then
    run brew install uv
  else
    echo "  GroundCV cannot be installed without uv."
    exit 1
  fi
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
if [[ "$SYSTEM" == "Darwin" ]]; then
  echo "  uv downloads its own copy of Python if this Mac has none from 3.12 to 3.14."
fi
echo "  Optional: the MCP server lets an MCP assistant use GroundCV (groundcv mcp)."
echo "  Results it returns go to that assistant, which may run in the cloud."
if [[ $YES -eq 0 ]] && ask "Install the optional MCP server?"; then
  sync_args+=(--extra mcp)
fi
run uv sync "${sync_args[@]}"

step "ONNX models (reranker and grounding check)"
download=(uv run --project "$BACKEND" python "$BACKEND/scripts/download_models.py")
[[ $YES -eq 1 ]] && download+=(--yes)
[[ $DRY -eq 1 ]] && download+=(--dry-run)
run "${download[@]}"

step "Web app"
node_found="$(node_version)"
if node_ok "$node_found" || (( NODE_PLANNED == 1 )); then
  run npm --prefix "$FRONTEND" ci --no-audit --no-fund
  run npm --prefix "$FRONTEND" run build
else
  echo "  Node.js $NODE_NEEDED is needed to build the web app (found: ${node_found})."
  echo "  Install a newer Node.js (for example from https://nodejs.org) and run this again."
  [[ $DRY -eq 1 ]] || exit 1
fi

step "App folder and service"
run mkdir -p "$HOME_DIR"
run chmod 700 "$HOME_DIR"  # your CV and answers: readable by you only
LAUNCHER="$HOME/.local/bin/groundcv-app"
AGENT="com.groundcv.app"

write_launcher() {
  mkdir -p "$(dirname "$LAUNCHER")"
  cat >"$LAUNCHER" <<LAUNCH
#!/usr/bin/env bash
exec "$(command -v uv)" run --no-sync --project "$BACKEND" groundcv serve
LAUNCH
  chmod +x "$LAUNCHER"
}
xml() { printf '%s' "$1" | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g'; }
write_agent() {
  # --no-sync: starting the app never looks for packages on the network.
  local backend data log uv
  uv="$(command -v uv)"
  uv="$(xml "$uv")"
  backend="$(xml "$BACKEND")"
  data="$(xml "$HOME_DIR")"
  log="$data/server.log"
  mkdir -p "$(dirname "$1")"
  cat >"$1" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$AGENT</string>
  <key>ProgramArguments</key>
  <array>
    <string>$uv</string>
    <string>run</string>
    <string>--no-sync</string>
    <string>--project</string>
    <string>$backend</string>
    <string>groundcv</string>
    <string>serve</string>
  </array>
  <key>WorkingDirectory</key><string>$backend</string>
  <key>EnvironmentVariables</key>
  <dict><key>GROUNDCV_HOME</key><string>$data</string></dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key>
  <dict><key>SuccessfulExit</key><false/></dict>
  <key>ProcessType</key><string>Interactive</string>
  <key>StandardOutPath</key><string>$log</string>
  <key>StandardErrorPath</key><string>$log</string>
</dict>
</plist>
PLIST
}
mac_service() {
  local plist domain waited
  plist="$HOME/Library/LaunchAgents/$AGENT.plist"
  domain="gui/$(id -u)"
  echo "  Agent file: $plist"
  echo "  Launcher: $LAUNCHER"
  if launchctl print "$domain/$AGENT" >/dev/null 2>&1; then
    run launchctl bootout "$domain/$AGENT" || true
    # The old one may need a moment to stop; loading the new one before that fails.
    waited=0
    while [[ $DRY -eq 0 && $waited -lt 30 ]] \
      && launchctl print "$domain/$AGENT" >/dev/null 2>&1; do
      sleep 1
      waited=$((waited + 1))
    done
  fi
  if [[ $DRY -eq 0 ]]; then
    write_launcher
    write_agent "$plist"
    : >"$HOME_DIR/server.log"
    chmod 600 "$HOME_DIR/server.log"
  fi
  if launchctl print "$domain" >/dev/null 2>&1; then
    run launchctl enable "$domain/$AGENT"
    if ! run launchctl bootstrap "$domain" "$plist"; then
      echo "  macOS did not start GroundCV. Restart the Mac, or start it with: $LAUNCHER" >&2
      exit 1
    fi
    echo "  GroundCV starts with your session."
  else
    echo "  No desktop session here; start GroundCV with: $LAUNCHER"
  fi
}
linux_service() {
  SERVICE_DIR="$HOME/.config/systemd/user"
  SERVICE="$SERVICE_DIR/groundcv.service"
  echo "  Service file: $SERVICE"
  echo "  Launcher: $LAUNCHER"
  if [[ $DRY -eq 0 ]]; then
    write_launcher
    mkdir -p "$SERVICE_DIR"
    cat >"$SERVICE" <<UNIT
[Unit]
Description=GroundCV (local CV tailoring assistant)
After=network.target

[Service]
WorkingDirectory=$BACKEND
ExecStart=$(command -v uv) run --no-sync --project $BACKEND groundcv serve
Restart=on-failure

[Install]
WantedBy=default.target
UNIT
  fi
  if command -v systemctl >/dev/null 2>&1 && systemctl --user show-environment >/dev/null 2>&1; then
    run systemctl --user daemon-reload
    run systemctl --user enable groundcv.service
    run systemctl --user restart groundcv.service  # an update replaces the running one
    echo "  GroundCV starts with your session."
  else
    echo "  No user systemd here; start GroundCV with: $LAUNCHER"
  fi
}
if [[ "$SYSTEM" == "Darwin" ]]; then mac_service; else linux_service; fi

step "Done"
echo "  Open http://127.0.0.1:8080 in your browser."
OPEN="xdg-open"
if [[ $DRY -eq 0 && "$SYSTEM" == "Darwin" ]]; then
  # The first start can take longer than two seconds: wait until the page answers.
  (
    for ((i = 0; i < 30; i++)); do
      curl -s -o /dev/null http://127.0.0.1:8080 && break
      sleep 1
    done
    open "http://127.0.0.1:8080" >/dev/null 2>&1
  ) &
elif [[ $DRY -eq 0 ]] && command -v "$OPEN" >/dev/null 2>&1; then
  (sleep 2 && "$OPEN" "http://127.0.0.1:8080" >/dev/null 2>&1) &
fi
exit 0
