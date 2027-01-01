# Setup

GroundCV runs in Docker. The [README](../README.md#quick-start) has the short version of these steps; this
page explains them, and how to update, remove, configure and repair it.

## Install

| System | You need | File |
|---|---|---|
| Linux | [Docker Engine](https://docs.docker.com/engine/install/) 25 or newer with its Compose plugin, 2.24.4 or newer | `compose.yaml` |
| Mac, Windows | [Docker Desktop](https://docs.docker.com/desktop/), a current version | `compose.desktop.yaml` |

The image holds GroundCV, LibreOffice and the fonts (about 1.2 GB), so you need no Node.js, uv or
Python on your computer. Ollama stays outside: install it first (see [Ollama](#ollama)).

**With Docker Desktop**, first run the line for your system in the project folder. It writes a file named
`.env`, which makes every `docker compose` command on this page use `compose.desktop.yaml`. If you already
have a `.env` file, add `COMPOSE_FILE=compose.desktop.yaml` to it instead, because these lines replace it.

```bash
echo "COMPOSE_FILE=compose.desktop.yaml" > .env             # Mac
```

```powershell
Set-Content .env "COMPOSE_FILE=compose.desktop.yaml"        # Windows (PowerShell)
```

Docker Desktop runs containers in a virtual machine. There, 127.0.0.1 is not your computer, so with
`compose.yaml` the page would not open and Ollama would not be found. The virtual machine also needs memory
next to Ollama's. The setup was tried
with Docker Desktop on Linux, not yet on a real Mac or Windows computer.

In the project folder:

```bash
ollama pull gemma4:e4b                # 6.6 GB, the chat model
ollama pull qwen3-embedding:0.6b      # 0.6 GB
docker compose build
docker compose run --rm groundcv python scripts/download_models.py   # 0.7 GB, asks first
docker compose up -d
```

Then open <http://127.0.0.1:8080>. To use another port, set
`GROUNDCV_API_PORT`, for example with the line `GROUNDCV_API_PORT=8090` in `.env`.

| To | Run |
|---|---|
| Stop it / start it again | `docker compose stop` / `docker compose start`. Unless you stopped it, it also starts with the computer and after a crash |
| See whether it is running | `docker compose ps` |
| Read its log | `docker compose logs` (never holds text from your CV or a job post) |
| Update | `git pull`, then `docker compose up -d --build` |
| Remove it, keep your data | `docker compose down` |
| Remove it **and delete your profile, saved chats and the two small models** | `docker compose down -v` |

- **Your data** is in the Docker volume `groundcv_data`. Anyone who may use Docker on this computer can read it.
- **Network on Linux:** the container uses your computer's own network, so GroundCV still listens on
  127.0.0.1 only and reaches Ollama there. A published port (`docker run -p`) does not work.
- **Network with Docker Desktop:** the page is opened on your computer's 127.0.0.1 only. A small script in the
  container passes connections on to GroundCV, and from GroundCV to Ollama on your computer (port
  11434), nowhere else. `OLLAMA_HOST` is fixed there.
- **Rights:** it runs as a normal user on a read-only file system, without any special rights.
- **Settings** go in your terminal or in a `.env` file next to `compose.yaml`, which lists the ones that are
  passed on. Run `docker compose up -d` after a change.
- **Not included:** the [MCP server](#optional-mcp-server). It is in the development container, which
  `docker compose up -d` does not start.

## Problems and fixes

- **The page does not open:** run `docker compose ps`. "Restarting" often means that port 8080 is in use;
  `docker compose logs` says so. Stop the other program or choose another port.
- **GroundCV says Ollama is not running:** check it with `ollama list`. Ollama must run on the same
  computer.
- **Linux, "docker-credential-desktop: executable file not found" during the build:** Docker still looks for a
  login helper of Docker Desktop, which is not installed. Remove the `"credsStore": "desktop"` line from
  `~/.docker/config.json`. GroundCV needs no Docker login.
- **Linux, "failed to connect to the docker API" at `.docker/desktop/docker.sock`:** Docker is set to
  Docker Desktop, which is not running. Put `DOCKER_CONTEXT=default` before the command to use Docker
  Engine, or start Docker Desktop and use `compose.desktop.yaml`.

## Coming from the old installer

Until December 2026 GroundCV could also be installed without Docker. That is no longer supported. The old
app keeps running and uses port 8080, so remove it first. In the project folder:

```bash
git checkout 5e75fd2 -- uninstall.sh     # Linux and Mac; Windows: uninstall.ps1
./uninstall.sh                           # Windows: powershell -ExecutionPolicy Bypass -File .\uninstall.ps1
git rm -f uninstall.sh                   # Windows: uninstall.ps1
```

It asks before it deletes your profile and saved chats in `~/.groundcv`. They are not moved to Docker:
download the files you want to keep first, and upload your CV again in the new app.

## Ollama

GroundCV does not install Ollama for you. On a Mac or Windows, get the app from <https://ollama.com/download>
and open it once. On Linux, use the official command:

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Models:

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
into the data volume. At run time they load offline.

| Model | Size | License | Use |
|---|---|---|---|
| `jinaai/jina-reranker-v1-tiny-en` | 132 MB | Apache-2.0 | Reranks CV lines for each requirement |
| `cross-encoder/nli-deberta-v3-small` | 568 MB | Apache-2.0 | Checks each new line is supported by your facts |
| `BAAI/bge-reranker-base` | 1.1 GB | MIT | Optional; only compared in the Stage 2 evaluation |

## Settings

Put settings in a `.env` file next to `compose.yaml`, one per line, for example `GROUNDCV_NUM_CTX=8192`, and
run `docker compose up -d`. `compose.yaml` lists the ones that are passed on; to use another setting from
`backend/core/config.py`, add its name (`GROUNDCV_<SETTING>`) to that list. If you change
`GROUNDCV_MODEL`, download that model with `ollama pull` first.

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

It is not in the app's image. It needs a development copy
([README](../README.md#1-set-up-a-development-copy)), whose data is apart from the app's. Your MCP assistant
starts this command from the project folder (stdio only):

```bash
docker compose run --rm -T dev groundcv mcp
```

It sees only the project folder: put your CV in `private/` and give its path as `/work/groundcv/private/CV.docx`.

It uses the `mcp` Python SDK (MIT). Read the privacy note in the README first: whatever the
tools return is sent to the connected assistant.
