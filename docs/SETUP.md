# Setup

GroundCV runs on Ubuntu and Debian, and as an experiment on Macs with an Apple chip and macOS 14
or newer and on Windows 11. `install.sh` (Windows: `install.ps1`) does all of this for you; this page explains what it installs and why.
You can also run it in a container: see [Docker](#docker).

## Linux packages (apt)

| Package | Why |
|---|---|
| `libreoffice-writer` | Converts the tailored DOCX to PDF and renders pages for the layout check |
| `fonts-crosextra-carlito` | Metric-compatible Calibri, so Calibri CVs keep their line breaks in the PDF |
| `fonts-crosextra-caladea` | Metric-compatible Cambria |
| `fonts-liberation` | Metric-compatible Arial, Times New Roman and Courier New |
| `fontconfig` | `fc-match`, used to warn when a CV uses a font with no installed match |
| `nodejs`, `npm` (Node.js 20.19+ or 22.12+) | Builds the web app once at install time |
| `curl` | Downloads uv if it is missing |

The Node.js package of some Ubuntu and Debian releases is too old. The installer then stops before it
downloads any model. Install a newer one from <https://nodejs.org> and run `./install.sh` again.

### Start, stop, update and remove on Linux

GroundCV starts when you log in and starts again after a crash.

| To | Run |
|---|---|
| Stop it until your next login | `systemctl --user stop groundcv` |
| Start it again | `systemctl --user start groundcv` |
| See whether it is running | `systemctl --user status groundcv` |
| Read its log | `journalctl --user -u groundcv` (never holds text from your CV or a job post) |
| Update | `git pull`, then `./install.sh` in the project folder |
| Remove | `./uninstall.sh`. It asks before deleting your profile and saved chats, and leaves Ollama and the apt packages in place |

Without a systemd user session, start it with `~/.local/bin/groundcv-app`.

## Mac

Mac support is experimental: it has not been checked on a real Mac yet. You need an Apple chip (M1
or newer), macOS 14 or newer and 12 GB of free disk space. 16 GB of memory is recommended, because
the chat model alone needs 6.6 GB; with less, the installer warns you and continues.

Install [Homebrew](https://brew.sh) and the [Ollama app](https://ollama.com/download) first, and open
Ollama once. The installer never installs these two; it stops and tells you if one is missing. The
rest it installs with Homebrew, only when missing and after asking:

| Package | Why |
|---|---|
| `libreoffice` (app) | Converts the tailored DOCX to PDF. It brings its own copies of Carlito, Caladea and the Liberation fonts |
| `node` | Builds the web app once at install time |
| `uv` | Installs the Python packages, and Python itself if you have none from 3.12 to 3.14 |

LibreOffice is found on your PATH, in `/Applications` or in `~/Applications`. You can say no to it, but
then GroundCV cannot make PDFs or check the layout.

Keep the project folder outside Desktop, Documents, Downloads and iCloud Drive. macOS stops
background programs from reading them, so GroundCV could not start with your session.

### Start, stop, update and remove on a Mac

GroundCV starts when you log in and starts again after a crash.

| To | Run |
|---|---|
| Stop it until your next login | `launchctl bootout gui/$(id -u)/com.groundcv.app` |
| Start it again | `launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.groundcv.app.plist` |
| See whether it is running | `launchctl print gui/$(id -u)/com.groundcv.app` |
| Read its log | `cat ~/.groundcv/server.log` (never holds text from your CV or a job post) |
| Update | `git pull`, then `./install.sh` in the project folder |
| Remove | `./uninstall.sh`. It asks before deleting your profile, and leaves LibreOffice, Node.js, uv and Ollama in place |

The GroundCV that starts with your session does not see settings from your terminal, apart from the
`GROUNDCV_HOME` it was installed with. To use others, stop it as above and run
`uv run --no-sync groundcv serve` in the `backend/` folder.

### Mac problems and fixes

| What you see | What to do |
|---|---|
| "GroundCV needs a Mac with Apple silicon" | Intel Macs are not supported |
| "This terminal runs in Intel mode (Rosetta)" | In Finder, select the terminal app, choose Get Info and turn off "Open using Rosetta". Open the terminal again |
| "Homebrew is not installed" | Follow the steps on <https://brew.sh>, including the ones it prints at the end, then open a new terminal |
| "Ollama is not running" | Open the Ollama app. If Ollama came from Homebrew: `brew services start ollama` |
| "The project folder is inside Desktop" (or Documents, Downloads, iCloud Drive) | Move the folder, for example to `~/groundcv`, and run `./install.sh` there |
| "Your Node.js is too old", or the web app does not build | Node.js 20.19 or newer in version 20, or 22.12 or newer, is needed. From Homebrew: `brew upgrade node` |
| <http://127.0.0.1:8080> does not open | Read the log (table above). If another program uses port 8080, `lsof -nP -iTCP:8080 -sTCP:LISTEN` names it; stop it, then start GroundCV again |
| It stopped working after you deleted `~/.groundcv` | Run `./install.sh` again. That folder also holds two models and the log |
| It is very slow, or the model does not start | Close other large programs. Less than 16 GB of memory may not be enough |

## Windows

Windows support is experimental: it has not been checked on a real computer yet. You need Windows 11
on an Intel or AMD processor and 12 GB of free disk space. 16 GB of memory is recommended.

Install the [Ollama app](https://ollama.com/download) first and open it once. The rest is installed
with `winget`, which comes with Windows 11, only when missing and after asking:

| Package | Why |
|---|---|
| `TheDocumentFoundation.LibreOffice` | Converts the tailored DOCX to PDF. It brings its own copies of Carlito, Caladea and the Liberation fonts |
| `OpenJS.NodeJS.LTS` | Builds the web app once at install time |
| `astral-sh.uv` | Installs the Python packages, and Python itself if you have none from 3.12 to 3.14 |

GroundCV starts when you sign in, through a shortcut in your Startup folder. It has no window. Your
data is in `%USERPROFILE%\.groundcv`; only your Windows account can open that folder. Keep it and
the project folder out of OneDrive.

### Start, stop, update and remove on Windows

Run these in PowerShell. The last two are run in the project folder.

| To | Run |
|---|---|
| Start it | `Start-Process shell:startup\GroundCV.lnk` |
| Stop it until you sign in again | Open Task Manager, Details, and end the `pythonw.exe` tasks (if you use other Python programs, check the command line first) |
| Read its log | `Get-Content ~\.groundcv\server.log` (never holds text from your CV or a job post; emptied at each start) |
| Update | `git pull`, then `powershell -ExecutionPolicy Bypass -File .\install.ps1` |
| Remove | `powershell -ExecutionPolicy Bypass -File .\uninstall.ps1`. It asks before deleting your profile, and leaves the other programs in place |

It does not start again by itself after a crash.

### Windows problems and fixes

| What you see | What to do |
|---|---|
| "running scripts is disabled on this system" | Use the full command with `-ExecutionPolicy Bypass` as shown above. It applies to that one run only |
| "GroundCV needs Windows 11" or "an Intel or AMD processor" | Older Windows and ARM computers are not supported |
| "Ollama is not running" | Open the Ollama app from the Start menu |
| "is inside OneDrive" | Move the folder, for example to `C:\Users\you\groundcv`. Desktop and Documents are often in OneDrive |
| "winget is missing" | Install "App Installer" from the Microsoft Store |
| "this window cannot see it yet" | Close PowerShell, open it again and run the installer again |
| "Your Node.js is missing, too old or does not start" | Node.js 20.19 or newer in version 20, or 22.12 or newer, is needed: `winget upgrade OpenJS.NodeJS.LTS` |
| "GroundCV did not start", or <http://127.0.0.1:8080> does not open | Read the log (table above). If another program uses port 8080, `Get-NetTCPConnection -LocalPort 8080` shows its process number |
| The PDF looks different from the one made on Linux | Windows has the real Calibri and Cambria, so lines can break in other places. The Word file is the same |

## Docker

| System | You need | File |
|---|---|---|
| Linux | [Docker Engine](https://docs.docker.com/engine/install/) 25 or newer with its Compose plugin, 2.24.4 or newer | `compose.yaml` |
| Mac, Windows (experimental) | [Docker Desktop](https://docs.docker.com/desktop/), a current version | `compose.desktop.yaml` |

The image holds GroundCV, LibreOffice and the fonts (about 1.2 GB), so you need no Node.js, uv or
Python on your computer. Ollama stays outside: install it as usual (see [Ollama](#ollama)).

**With Docker Desktop**, first create a file named `.env` in the project folder with this line. Every
`docker compose` command on this page then uses the right file:

```
COMPOSE_FILE=compose.desktop.yaml
```

Docker Desktop runs containers in a virtual machine, which needs memory next to Ollama's. The setup was tried
with Docker Desktop on Linux, not yet on a real Mac or Windows computer.

In the project folder:

```bash
ollama pull gemma4:e4b                # 6.6 GB, the chat model
ollama pull qwen3-embedding:0.6b      # 0.6 GB
docker compose build
docker compose run --rm groundcv python scripts/download_models.py   # 0.7 GB, asks first
docker compose up -d
```

If you already have the two small models from a normal install, copy them instead of downloading
them again (in place of the `docker compose run` line):

```bash
docker compose run --rm -v ~/.groundcv/models:/from:ro groundcv sh -c \
  'mkdir -p /data/models && cp -r /from/jina-reranker-v1-tiny-en /from/nli-deberta-v3-small /data/models/'
```

Then open <http://127.0.0.1:8080>. If you installed GroundCV with `install.sh` too, stop that one
first (`systemctl --user stop groundcv`), because both use port 8080. To use another port, set
`GROUNDCV_API_PORT`, for example with the line `GROUNDCV_API_PORT=8090` in `.env`.

| To | Run |
|---|---|
| Stop it / start it again | `docker compose stop` / `docker compose start`. Unless you stopped it, it also starts with the computer and after a crash |
| See whether it is running | `docker compose ps` |
| Read its log | `docker compose logs` (never holds text from your CV or a job post) |
| Update | `git pull`, then `docker compose up -d --build` |
| Remove it, keep your data | `docker compose down` |
| Remove it **and delete your profile, saved chats and the two small models** | `docker compose down -v` |

- **Your data** is in the Docker volume `groundcv_data`, apart from the `~/.groundcv` folder of a normal
  install; the two do not share a profile. Anyone who may use Docker on this computer can read it.
- **Network on Linux:** the container uses your computer's own network, so GroundCV still listens on
  127.0.0.1 only and reaches Ollama there. A published port (`docker run -p`) does not work.
- **Network with Docker Desktop:** the page is opened on your computer's 127.0.0.1 only. A small script in the
  container passes connections on to GroundCV, and from GroundCV to Ollama on your computer (port
  11434), nowhere else. `OLLAMA_HOST` is fixed there.
- **Rights:** it runs as a normal user on a read-only file system, without any special rights.
- **Settings** go in your terminal or in a `.env` file next to `compose.yaml`, which lists the ones that are
  passed on. Run `docker compose up -d` after a change.
- **Not included:** the MCP server. Use a normal install for that.

### Docker problems and fixes

- **The page does not open:** run `docker compose ps`. "Restarting" often means that port 8080 is in use;
  `docker compose logs` says so. Stop the other program or choose another port.
- **GroundCV says Ollama is not running:** check it with `ollama list`. Ollama must run on the same
  computer.
- **Linux, "failed to connect to the docker API" at `.docker/desktop/docker.sock`:** Docker is set to
  Docker Desktop, which is not running. Put `DOCKER_CONTEXT=default` before the command to use Docker
  Engine, or start Docker Desktop and use `compose.desktop.yaml`.

## Python packages

Python dependencies are installed with [uv](https://docs.astral.sh/uv/) from `pyproject.toml`. One of
them, `pypdfium2`, draws the page images for the preview and the layout check. Only the installer
downloads packages; the GroundCV that starts with your session never does. When you type a command
yourself, use `uv run --no-sync groundcv ...`: without `--no-sync`, uv may first download the developer
packages.

## Ollama

GroundCV does not install Ollama for you. On a Mac or Windows, get the app from <https://ollama.com/download>
and open it once. On Linux, use the official command:

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Models (pulled by `install.sh` after asking, showing the size):

| Model | Size | Use |
|---|---|---|
| `gemma4:e4b` | 6.6 GB | Chat model (chosen by the Stage 0 benchmark) |
| `qwen3-embedding:0.6b` | 0.6 GB | Embeddings for matching |

Recommended Ollama service settings on Linux (`sudo systemctl edit ollama`, then restart it):

```ini
[Service]
Environment="OLLAMA_KEEP_ALIVE=30m"
Environment="OLLAMA_MAX_LOADED_MODELS=2"
Environment="OLLAMA_FLASH_ATTENTION=1"
Environment="OLLAMA_KV_CACHE_TYPE=q8_0"
```

On Windows, set them as environment variables of your account and restart the Ollama app. On a Mac
the Ollama app does not read settings from your terminal. Set them with
`launchctl setenv`, for example `launchctl setenv OLLAMA_FLASH_ATTENTION 1`, and then restart the
app ([Ollama FAQ](https://docs.ollama.com/faq)). They are optional, and their effect on a Mac has not
been measured.

Optional GroundCV settings (environment variables):

| Variable | Default | Meaning |
|---|---|---|
| `GROUNDCV_LLM_PARALLEL` | `1` | Chat requests GroundCV sends at once. Reading the CV and the job post, and the matching batches, can then run together. This helps only if Ollama runs with `OLLAMA_NUM_PARALLEL=2` and the machine has spare compute (a GPU or many cores); on a 6-core CPU it was only 4% faster, so the default is 1 |
| `GROUNDCV_KEEP_ALIVE` | `30m` | How long Ollama keeps the model loaded after a request (sent with each chat request; empty leaves Ollama's own setting). Saves the load time on your next message |

`OLLAMA_HOST` must point to this machine (127.0.0.1); GroundCV refuses any other address.

## ONNX models

Downloaded once by `backend/scripts/download_models.py` (asks first, pinned revisions, SHA-256 checked)
into `~/.groundcv/models/`. At run time they load offline.

| Model | Size | License | Use |
|---|---|---|---|
| `jinaai/jina-reranker-v1-tiny-en` | 132 MB | Apache-2.0 | Reranks CV lines for each requirement |
| `cross-encoder/nli-deberta-v3-small` | 568 MB | Apache-2.0 | Checks each new line is supported by your facts |
| `BAAI/bge-reranker-base` | 1.1 GB | MIT | Optional; only compared in the Stage 2 evaluation |

## Settings

Environment variables: `GROUNDCV_MODEL`, `GROUNDCV_EMBED_MODEL`, `OLLAMA_HOST`,
`GROUNDCV_HOME` (default `~/.groundcv`), and `GROUNDCV_<SETTING>` for any setting in
`backend/core/config.py` (for example `GROUNDCV_NUM_CTX=8192`).

GroundCV lets Ollama choose how many processor threads to use. `GROUNDCV_NUM_THREAD=4` sets the number
yourself. Do not set more than your processor has: replies then become much slower and can time out.

Settings added after release:

| Variable | Default | What it does |
|---|---|---|
| `GROUNDCV_AGENT` | `on` | Free-form change requests after delivery go to the small capped helper (Stage 10). `off` gives a short fixed reply instead |
| `GROUNDCV_NATURAL_REPLIES` | off | `1` lets the model word the sentence that says what was noted; code checks it and falls back to the fixed sentence. Replies take longer |
| `GROUNDCV_HELPER_MODEL` | empty | Optional smaller model for routing, answer parsing and job-post reading only. Not recommended: the Stage 9 trial was faster but less accurate |
| `GROUNDCV_TRACE` | off | Developer timing traces (step names, counts and timings only) |

## Optional: MCP server

The installer asks whether to install it. By hand:

```bash
cd backend
uv sync --no-dev --extra mcp
uv run --no-sync groundcv mcp   # stdio only; your MCP assistant starts this command (from backend/)
```

It uses the `mcp` Python SDK (MIT). Read the privacy note in the README first: whatever the
tools return is sent to the connected assistant.
