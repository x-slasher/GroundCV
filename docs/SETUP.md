# Setup

GroundCV runs on Ubuntu and Debian. `install.sh` does all of this for you; this page explains
what it installs and why.

## System packages (apt)

| Package | Why |
|---|---|
| `libreoffice-writer` | Converts the tailored DOCX to PDF and renders pages for the layout check |
| `poppler-utils` | `pdftoppm` page images for the layout check |
| `fonts-crosextra-carlito` | Metric-compatible Calibri, so Calibri CVs keep their line breaks in the PDF |
| `fonts-crosextra-caladea` | Metric-compatible Cambria |
| `fonts-liberation` | Metric-compatible Arial, Times New Roman and Courier New |
| `fontconfig` | `fc-match`, used to warn when a CV uses a font with no installed match |
| `nodejs`, `npm` (Node.js 20+) | Builds the web app once at install time |
| `curl` | Downloads uv if it is missing |

Python dependencies are installed with [uv](https://docs.astral.sh/uv/) from `pyproject.toml`.

## Ollama

Install Ollama first with the official command (GroundCV does not install it for you):

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Models (pulled by `install.sh` after asking, showing the size):

| Model | Size | Use |
|---|---|---|
| `gemma4:e4b` | 6.6 GB | Chat model (chosen by the Stage 0 benchmark) |
| `qwen3-embedding:0.6b` | 0.6 GB | Embeddings for matching |

Recommended Ollama service settings (`sudo systemctl edit ollama`, then restart it):

```ini
[Service]
Environment="OLLAMA_KEEP_ALIVE=30m"
Environment="OLLAMA_MAX_LOADED_MODELS=2"
Environment="OLLAMA_FLASH_ATTENTION=1"
Environment="OLLAMA_KV_CACHE_TYPE=q8_0"
```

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
`backend/core/config.py` (for example `GROUNDCV_NUM_THREAD=12`).

Settings added after release:

| Variable | Default | What it does |
|---|---|---|
| `GROUNDCV_AGENT` | `on` | Free-form change requests after delivery go to the small capped helper (Stage 10). `off` gives a short fixed reply instead |
| `GROUNDCV_NATURAL_REPLIES` | off | `1` lets the model word the sentence that says what was noted; code checks it and falls back to the fixed sentence. Replies take longer |
| `GROUNDCV_HELPER_MODEL` | empty | Optional smaller model for routing, answer parsing and job-post reading only. Not recommended: the Stage 9 trial was faster but less accurate |
| `GROUNDCV_TRACE` | off | Developer timing traces (step names, counts and timings only) |

## Optional: MCP server

`install.sh` asks whether to install it. By hand:

```bash
cd backend
uv sync --extra mcp
uv run groundcv mcp   # stdio only; your MCP assistant starts this command (from backend/)
```

It uses the `mcp` Python SDK (MIT). Read the privacy note in the README first: whatever the
tools return is sent to the connected assistant.
