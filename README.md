# GroundCV

GroundCV tailors your CV to a job post on your own computer, without inventing anything about
you.

You upload your CV as a Word file and paste a job post into a chat window. GroundCV scores how
well you fit, shows what matches and what is missing, and asks you about the gaps. Then it
shows the exact lines it wants to add and waits for your approval. You get back the same CV,
with the same design, tailored to that job, as DOCX or PDF. It can also write a cover letter
and a job email.

![GroundCV scoring a synthetic CV against a sample job post: a 7.2 out of 10 score ring, matched, partial and missing items with the CV lines behind them, and the list of saved chats](docs/screenshot.png)

*Synthetic CV and job post; no real personal data.*

## Why GroundCV exists

Tailoring a CV for every application takes a long time. AI tools can do it in seconds, but they
bring three problems:

1. **They make things up.** A chatbot asked to "match this job" often adds skills you never
   mentioned, inflates your level or quietly changes your job titles. One invented claim can
   cost you the job in an interview.
2. **They break your layout.** Most tools give you plain text or a new template. Your fonts,
   columns, spacing and page count are lost.
3. **They need your personal data.** Your CV holds your name, phone number, address and work
   history. Cloud tools send all of it to someone else's server.

GroundCV solves each of these:

| Problem | What GroundCV does |
|---|---|
| Invented experience | Every line it writes must trace back to your CV or to an answer you gave. Each new line is checked before it goes into the file. Job titles are never changed. If it does not know, it asks you. |
| Broken layout | It edits only the lines that change, directly inside your Word file. Everything else stays byte-for-byte the same. It renders the result and checks that nothing moved. |
| Privacy | Everything runs on your computer through [Ollama](https://ollama.com). There is no account, no cloud and no telemetry. Your chats stay on your computer until you delete them, and you can turn saving off. |

## What it does

- **Fit score out of 10**, with a list of matched, partial and missing requirements and a
  one-line reason. Personal qualities such as "passion" are listed but never lower your score.
- **Plain gap questions.** Answer several at once, in your own words: "10 yes, at Company B for
  order events. 12 no".
- **Lines for your approval.** Every proposed line is shown with its number and where it goes.
  Approve, edit or remove each one.
- **Tailored CV as DOCX or PDF**, with your original design and page count kept.
- **Cover letter and job email**, using only facts from your CV and your answers.
- **Changes after delivery** in plain words: "make the Kafka line shorter", "keep it to one
  page".
- **It remembers your answers.** If the next job asks for the same skill, it does not ask again.
  The **My data** screen shows what it knows, and you can forget one answer or delete it all.
- **Saved chats.** Find, reread, rename or delete earlier chats and download their files again.
  Mark a reply as good or wrong to collect examples for improving GroundCV yourself.

## How it works

```mermaid
flowchart LR
    A["Upload your CV (.docx)<br/>and paste a job post"] --> B["Fit score<br/>matched and missing items"]
    B --> C["You answer the gap<br/>questions in your own words"]
    C --> D["GroundCV proposes lines<br/>you approve, edit or remove"]
    D --> E["Every line is checked<br/>against your CV and answers"]
    E --> F["Download the tailored CV<br/>DOCX or PDF"]
    F --> G["Optional: cover letter<br/>and job email"]
```

A small language model reads and writes the text. But the decisions are made in plain code:
the score, which lines change, where they go and whether a line is supported. That is how
GroundCV stays honest even with a small model. The full design, with diagrams, is in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start

### Requirements

| | Linux | Mac (experimental) | Windows (experimental) |
|---|---|---|---|
| System | Ubuntu or Debian | macOS 14 or newer on an Apple chip (M1 or newer). Intel Macs are not supported | Windows 11 on an Intel or AMD processor |
| Free disk space | 12 GB, models included | 12 GB, models included | 12 GB, models included |
| Memory | 16 GB (what it was built and tested on) | 16 GB recommended; with less it may be slow or the model may not start | 16 GB recommended |
| Install first | [Ollama](https://ollama.com), and a newer [Node.js](https://nodejs.org) if your system offers one older than 20.19 | [Homebrew](https://brew.sh) and the [Ollama app](https://ollama.com/download) | [Git](https://git-scm.com/download/win) and the [Ollama app](https://ollama.com/download) |

No GPU is needed. GroundCV was built and tested on a 6-core laptop CPU. The automated tests also run on
Mac and Windows, but nobody has reported using it on a real Mac or Windows computer yet, so support there
is still called experimental. If you have one, this [checklist](docs/TESTING-ON-MAC-AND-WINDOWS.md) helps
to change that.

### Install on Linux

```bash
curl -fsSL https://ollama.com/install.sh | sh    # only if you don't have Ollama yet
git clone https://github.com/x-slasher/groundcv.git
cd groundcv
./install.sh
```

### Install on a Mac

1. Install [Homebrew](https://brew.sh).
2. Install the [Ollama app](https://ollama.com/download), open it once and leave it running.
3. Open Terminal and run:

   ```bash
   cd ~
   git clone https://github.com/x-slasher/groundcv.git
   cd groundcv
   ./install.sh
   ```

Keep the folder out of Desktop, Documents, Downloads and iCloud Drive: macOS stops background
programs from reading them, so the installer refuses to continue there. If something goes wrong,
see [Mac problems and fixes](docs/SETUP.md#mac-problems-and-fixes).

Do you have a Mac? Reports on how the install went are very welcome: see
[CONTRIBUTING.md](CONTRIBUTING.md#testing-on-a-mac).

### Install on Windows

1. Install [Git](https://git-scm.com/download/win) and the [Ollama app](https://ollama.com/download).
   Open Ollama once and leave it running.
2. Open **PowerShell** from the Start menu (not as administrator) and run:

   ```powershell
   cd ~
   git clone https://github.com/x-slasher/groundcv.git
   cd groundcv
   powershell -ExecutionPolicy Bypass -File .\install.ps1
   ```

Keep the folder out of OneDrive, which copies files to the cloud; the installer refuses to continue
there. Windows may ask for permission when LibreOffice or Node.js is installed. If something goes
wrong, see [Windows problems and fixes](docs/SETUP.md#windows-problems-and-fixes).

### Run with Docker

Use this instead of the installer if you prefer a container. LibreOffice, the fonts, Python and
the web app are inside it; Ollama and its models stay on your computer. You need
[Ollama](https://ollama.com) and:

- **Linux:** [Docker Engine](https://docs.docker.com/engine/install/) 25 or newer.
- **Mac or Windows (experimental):** [Docker Desktop](https://docs.docker.com/desktop/). It has not been
  checked on a real Mac or Windows computer yet. After `cd groundcv`, create a file named `.env` with
  this line, so that every command below uses the right setup:

  ```
  COMPOSE_FILE=compose.desktop.yaml
  ```

```bash
git clone https://github.com/x-slasher/groundcv.git
cd groundcv
ollama pull gemma4:e4b                # 6.6 GB
ollama pull qwen3-embedding:0.6b      # 0.6 GB
docker compose build                  # an image of about 1.2 GB
docker compose run --rm groundcv python scripts/download_models.py   # 0.7 GB, asks first
docker compose up -d
```

Then open <http://127.0.0.1:8080>. GroundCV still listens on your computer only. It starts again
after a restart until you run `docker compose stop`. How to update or remove it, change settings and fix
problems is in [docs/SETUP.md](docs/SETUP.md#docker).

### What the installer does

It checks your system and installs LibreOffice and the other packages, with apt on Linux, and with
Homebrew on a Mac or `winget` on Windows (after asking). It asks before each model download and shows its size; the
models are about 8 GB in total. Then it builds the web app and starts GroundCV at
<http://127.0.0.1:8080>, now and each time you log in. Run `./install.sh --dry-run` (Windows:
add `-DryRun` to the command above) first to see every step without changing anything. Details are in [docs/SETUP.md](docs/SETUP.md).

To update, run `git pull` and then the install command again.

## Using GroundCV

1. Open <http://127.0.0.1:8080>.
2. Attach your CV (.docx) and paste a job post.
3. Read the score and answer the gap questions you can. Say "no" for the ones you don't have.
4. Say "go ahead" when you are done. Approve, edit or remove the proposed lines.
5. Download the tailored CV. Ask for a cover letter or an email if you want one.

On a 6-core laptop CPU, the first score for a sample CV takes about 40 to 60 seconds. A full
session, from upload to download, takes about 2 minutes plus your reading time. A job post that
describes skills ("understanding of concurrency") instead of naming tools takes longer: about 30
seconds more for every eight such items. A very long post can take a few minutes. These times are
from Linux; none have been measured on a Mac or on Windows yet.

GroundCV also works from a terminal. In the `backend/` folder, run `uv run --no-sync groundcv chat`
for the chat, or `uv run --no-sync groundcv analyze CV.docx JD.txt` for a quick score. Without
`--no-sync`, uv may first download the developer packages.

### Change requests after delivery

Requests in your own words ("make the Kafka line shorter", "take out the line you added about
Docker and keep it to one page") go to a small helper with strict limits. It can remove or
reword a line it added, drop a bullet, keep or drop an extra page, change the file format, fix
a date or company, or note a new fact you describe. You approve that fact before anything is
added. It never changes job titles, never adds sections and never approves anything for you.

It is on by default because it measured better than fixed replies (0.79 against 0.37 on 30 test
requests, with no rule broken). Set `GROUNDCV_AGENT=off` to get a short fixed reply instead.

### Use from an MCP assistant (optional)

GroundCV can also serve its tools to an assistant that speaks the Model Context Protocol
(MCP). It uses stdio only, so no network port is opened.

```bash
cd backend
uv sync --no-dev --extra mcp      # or answer yes to the MCP question in the installer
uv run --no-sync groundcv mcp     # the command your assistant starts (from backend/)
```

Tools: `analyze` (a job post and the path of your .docx CV; GroundCV copies the file and never
changes it), `record_answers`, `correct_fact`, `propose_additions`, `approve_additions`,
`revise_addition`, `build_cv`, `cover_letter`, `email`, `career`, `profile_view` and `forget`
(needs `confirm: true`). Deleting the whole profile is not available over MCP. The same checks
run as in the web app. The assistant is told to show you the proposed lines and to approve only
with your words, but GroundCV cannot check who wrote an approval.

**Privacy:** whatever a tool returns (your score, items, proposed lines, letters and emails) is
sent to the connected assistant. If that assistant runs in the cloud, that information leaves
your computer, and GroundCV cannot control what happens to it. Using MCP is your choice. The
web app and the terminal chat keep everything on your machine.

## Privacy: what is stored, where, and how to delete it

GroundCV makes no network calls at run time except to Ollama on your own machine (127.0.0.1).
There is no telemetry.

| What | Where | How long |
|---|---|---|
| Your profile: a copy of your CV, the facts read from it, your answers (including "no"), settings | `~/.groundcv/profile.db` and `~/.groundcv/profile/` | Until you delete it |
| Your chats: messages, job posts, results and the files you got | `~/.groundcv/history.db` and `~/.groundcv/history/` | Until you delete them. Turn saving off under **My data** |
| The working data of the current job: the job post, drafts, generated files | `~/.groundcv/sessions/` | Deleted after 24 hours of inactivity, or as soon as you paste a new job post |
| Logs | Your terminal or service log; on a Mac and on Windows `server.log` in the `.groundcv` folder | IDs, counts and timings only; never CV or job text |
| Developer timing traces (only with `--trace` or `GROUNDCV_TRACE=1`; off by default) | `~/.groundcv/sessions/<id>/trace.jsonl` | Step names, counts and timings only; deleted with the job |

With Docker, the same files are in the Docker volume `groundcv_data` instead of `~/.groundcv`, and
the log is in `docker compose logs`. Anyone who may use Docker on your computer can read that volume.
`docker compose down -v` deletes it with everything in it.

Your uploaded file is never modified. GroundCV works on a copy. The `~/.groundcv` folder can be
opened only by your user account, and the app refuses requests that come from any other web page.

To see or delete your data, open **My data** at the top of the page: it lists your answers and
everything read from your CV, with a Forget button for each answer and a Delete everything
button. You can also say "what do you know about me?", "forget Kafka" or "delete my profile" in
the chat, or remove the folder with `rm -rf ~/.groundcv` (Windows:
`Remove-Item -Recurse -Force ~\.groundcv`). That folder also holds two small models
GroundCV uses, and on a Mac it must exist for GroundCV to start. So to keep using the app, run
the installer again afterwards. `./uninstall.sh` (Windows: `uninstall.ps1`) removes the app and
asks before deleting your profile and saved chats.

## Limitations (v1)

- DOCX CVs only. A PDF gets a request for the DOCX. Job posts must be in English.
- CVs exported from design tools (every line a positioned shape) get analysis only: score, gap
  questions, cover letter and email, but no tailored file.
- No new sections are ever created, not even a summary.
- Answers to career questions keep only statements your profile supports, so they can be brief.

## Improve GroundCV on your own computer

GroundCV is open source, and you can change any part of it locally. The project has two parts:
`backend/` (Python, managed with [uv](https://docs.astral.sh/uv/)) and `frontend/` (React,
Vite and TypeScript).

### 1. Set up a development copy

```bash
git clone https://github.com/x-slasher/groundcv.git
cd groundcv/backend
uv sync --all-extras                       # Python 3.12 to 3.14 and every dependency
ollama pull gemma4:e4b                     # chat model
ollama pull qwen3-embedding:0.6b           # embedding model
uv run python scripts/download_models.py   # reranker and NLI models (asks first)
cd ../frontend && npm ci                   # web app dependencies
```

LibreOffice is needed for rendering: `sudo apt install libreoffice-writer`, or
`brew install --cask libreoffice` on a Mac, or
`winget install TheDocumentFoundation.LibreOffice` on Windows. [docs/SETUP.md](docs/SETUP.md) has the full list,
including fonts and Ollama settings that make it faster.

### 2. Run it from source

```bash
cd backend && uv run groundcv serve        # API and built web app on http://127.0.0.1:8080
cd frontend && npm run dev                 # optional: live-reloading web app on http://127.0.0.1:5173
```

The dev server forwards `/api` calls to the backend, so run both while you work on the web app.
For backend work, `uv run groundcv chat` is often quicker than the browser.

### 3. Run the tests

```bash
cd backend
uv run pytest -m "not live and not needs_lo"   # fast tests: no Ollama, no LibreOffice (seconds)
uv run pytest -m needs_lo                      # rendering tests: need LibreOffice
uv run pytest -m live --live                   # end-to-end tests: need Ollama and the models
uv run ruff check . && uv run ruff format --check .
scripts/gate.sh 17                             # lint + every test from every stage
cd ../frontend && npm test && npm run build
```

The fast tests replace the language model with a fake one, so they run in seconds and need no
GPU or Ollama.

### 4. Find the right place to change

| If you want to... | Start here |
|---|---|
| Change how the model is asked to do something | `backend/core/prompts/*.md` (one file per prompt) |
| Add a skill synonym ("k8s" means "Kubernetes") | `backend/core/synonyms.yaml` |
| Change how the score is calculated | `backend/core/score.py` |
| Improve matching between the CV and the job post | `backend/core/match.py` and `backend/core/retrieval/` |
| Change how gap answers are read | `backend/core/gaps.py` and `backend/core/questions.py` |
| Change how messages are understood | `backend/conversation/router.py` |
| Change the conversation flow or replies | `backend/conversation/engine.py` and `backend/conversation/rules.py` |
| Support a new CV layout | `backend/core/ingest/` and a synthetic fixture in `backend/tests/fixtures/build_fixtures.py` |
| Change how the DOCX is written | `backend/core/writer/` |
| Fix something that differs between Linux, Mac and Windows | `backend/core/programs.py`, `backend/core/files.py`, `backend/core/fonts.py`, `install.sh`, `install.ps1` |
| Change the web app | `frontend/src/` |
| Try a different model | `GROUNDCV_MODEL=<ollama tag>` (see [docs/SETUP.md](docs/SETUP.md)) |

### 5. Measure before you claim

If your change touches matching, answer reading, routing, wording or verification, measure it.
The eval sets in `backend/tests/eval/` are synthetic and labelled.

```bash
cd backend
uv run python scripts/ci_evals.py              # evals on recorded model replies, no Ollama needed;
                                               # fails if a metric is worse than evals/baseline.json
uv run pytest -m live --live                   # live evals with Ollama; reports go to evals/reports/
uv run python -m evals.conversations           # whole made-up chats with Ollama; prints a pass rate
uv run python scripts/rerecord.py              # after a prompt change: record fresh replies
uv run python -m evals.accept --reason "why"   # accept the new numbers as the baseline
```

Run the evals before and after your change, and keep the change only if the numbers improve.
A changed prompt has no recorded replies yet, so rerecord before you run the replay evals.
[docs/PERFORMANCE.md](docs/PERFORMANCE.md), [docs/PROMPT-OPTIMIZATION.md](docs/PROMPT-OPTIMIZATION.md)
and [docs/FINETUNE.md](docs/FINETUNE.md) show how earlier experiments were measured, including
the ones that were not adopted.

### 6. Rules to keep

- Never commit real personal data. Test CVs and job posts must be synthetic. Real files go in
  `private/`, which is gitignored.
- Every line GroundCV writes must trace back to the CV or to the user's answer.
- No network calls at run time except to Ollama on 127.0.0.1.
- Code decides; the model writes. Keep scoring, edits and verification in code.
- MIT-compatible dependencies only (no GPL or AGPL Python libraries).

[CONTRIBUTING.md](CONTRIBUTING.md) has the full guide and the pull request checklist.

## Repository layout

- `backend/`: the Python project. App code is in `core/`, `conversation/`, `api/` and
  `mcp_server/`, next to tests, evals and developer tools. Run `uv` commands from here.
- `frontend/`: the web app. The installer builds it into `frontend/dist/`, which the server
  serves.
- `docs/`: architecture, setup, performance, prompt-tuning and fine-tuning notes.
- `install.sh`, `uninstall.sh`: install and remove GroundCV on Linux and a Mac; `install.ps1` and
  `uninstall.ps1` do it on Windows.
- `Dockerfile`, `compose.yaml`, `compose.desktop.yaml`: run GroundCV in a container, on Linux and
  with Docker Desktop.

## Third-party components

All Python dependencies are MIT, BSD or Apache-2.0 licensed (checked by
`backend/scripts/check_licenses.py`); there are no LGPL Python dependencies. Developer timing
traces use `opentelemetry-api` and `opentelemetry-sdk` (Apache-2.0, local file output only).
The optional `openvino` extra (`openvino-genai`, Apache-2.0) is used only by the developer
benchmark `backend/scripts/bench_openvino.py`. The optional `optimize` extra (`dspy` and
`optuna`, MIT) is used only for developer prompt tuning in `backend/optimize/` and is never
installed by `install.sh`; it pulls in `orjson` (MPL-2.0 parts, used unmodified) and `regex`
(Apache-2.0 and CNRI-Python). The optional `training` extra (`torch`, CPU build, BSD;
`transformers`, `peft`, `sentencepiece`, Apache-2.0) is used only for developer fine-tuning
in `backend/training/` ([docs/FINETUNE.md](docs/FINETUNE.md)) and is never installed by
`install.sh`. Page images are made with `pypdfium2` (Apache-2.0 or BSD-3-Clause; it includes
PDFium). LibreOffice, Ollama and the ONNX models run as separate programs or data files (see
[docs/SETUP.md](docs/SETUP.md)).

## License

MIT, see [LICENSE](LICENSE).
