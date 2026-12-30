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
| Broken layout | It edits only the lines that change, directly inside your Word file. Everything else stays byte-for-byte the same. It renders the result and checks the layout. In a CV made of positioned shapes, the lines below a new one move down to make room. |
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

GroundCV runs in [Docker](https://www.docker.com). LibreOffice, the fonts, Python and the web app are
inside the container, so they are the same on every computer. Only [Ollama](https://ollama.com) and its
models are installed on your computer itself.

### Requirements

| | Linux | Mac | Windows |
|---|---|---|---|
| Docker | [Docker Engine](https://docs.docker.com/engine/install/) 25 or newer | [Docker Desktop](https://docs.docker.com/desktop/) | [Docker Desktop](https://docs.docker.com/desktop/) |
| Also needed | [Ollama](https://ollama.com), Git | [Ollama](https://ollama.com/download), Git | [Ollama](https://ollama.com/download), [Git](https://git-scm.com/download/win) |

You need about 12 GB of free disk space, models included, and 16 GB of memory is recommended. Docker
Desktop needs some memory of its own next to Ollama's. No GPU is needed.

GroundCV was built and tested on Linux with a 6-core laptop CPU. The Docker Desktop setup was tried on
Linux only; nobody has reported using it on a real Mac or Windows computer yet. If you do,
[tell us how it went](CONTRIBUTING.md#testing-the-container).

### Install and start

Start Ollama and Docker, then open a terminal (PowerShell on Windows):

```bash
git clone https://github.com/x-slasher/groundcv.git
cd groundcv
```

**Mac and Windows only:** Docker Desktop runs in a virtual machine, so it needs a different network setup.
Run the line for your system once, and every command below uses that setup:

```bash
echo "COMPOSE_FILE=compose.desktop.yaml" > .env             # Mac
```

```powershell
Set-Content .env "COMPOSE_FILE=compose.desktop.yaml"        # Windows (PowerShell)
```

Then, on every system:

```bash
ollama pull gemma4:e4b                # 6.6 GB
ollama pull qwen3-embedding:0.6b      # 0.6 GB
docker compose build                  # an image of about 1.2 GB
docker compose run --rm groundcv python scripts/download_models.py   # 0.7 GB, asks first
docker compose up -d
```

Open <http://127.0.0.1:8080>. GroundCV listens on your computer only. It starts again after a restart
until you run `docker compose stop`.

To update, run `git pull` and then `docker compose up -d --build`. How to remove it, change settings and
fix problems is in [docs/SETUP.md](docs/SETUP.md). If you used the old installer, see
[Coming from the old installer](docs/SETUP.md#coming-from-the-old-installer).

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
from Linux without Docker. In the container, two sample CVs took 76 and 92 seconds to the first score;
nothing has been measured on a Mac or on Windows yet.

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
(MCP). It uses stdio only, so no network port is opened. It is not in the Docker image: it needs a
[development copy](#1-set-up-a-development-copy) on Linux.

```bash
cd backend
uv sync --no-dev --extra mcp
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
| Your profile: a copy of your CV, the facts read from it, your answers (including "no"), settings | `profile.db` and `profile/` | Until you delete it |
| Your chats: messages, job posts, results and the files you got | `history.db` and `history/` | Until you delete them. Turn saving off under **My data** |
| The working data of the current job: the job post, drafts, generated files | `sessions/` | Deleted after 24 hours of inactivity, or as soon as you paste a new job post |
| Logs | `docker compose logs` | IDs, counts and timings only; never CV or job text |
| Developer timing traces (only with `--trace` or `GROUNDCV_TRACE=1`; off by default) | `sessions/<id>/trace.jsonl` | Step names, counts and timings only; deleted with the job |

These files are in the Docker volume `groundcv_data`, together with two small models GroundCV uses.
Anyone who may use Docker on your computer can read that volume. The app refuses requests that come
from any other web page, and it never modifies your uploaded file: it works on a copy.

To see or delete your data, open **My data** at the top of the page: it lists your answers and
everything read from your CV, with a Forget button for each answer and a Delete everything
button. You can also say "what do you know about me?", "forget Kafka" or "delete my profile" in
the chat. `docker compose down -v` removes the app and deletes the volume with everything in it.

## Limitations (v1)

- DOCX CVs only. A PDF gets a request for the DOCX. Job posts must be in English.
- In a CV from a design tool (every line a positioned shape), a new line is added only if the page
  has room for it, and bullets keep their order. If the shapes are grouped or locked, you get the
  score, gap questions, cover letter and email, but no tailored file.
- No new sections are ever created, not even a summary.
- Answers to career questions keep only statements your profile supports, so they can be brief.

## Improve GroundCV on your own computer

GroundCV is open source, and you can change any part of it locally. The project has two parts:
`backend/` (Python, managed with [uv](https://docs.astral.sh/uv/)) and `frontend/` (React,
Vite and TypeScript).

### 1. Set up a development copy

To use GroundCV, follow the [Quick start](#quick-start). To change its code, you need this copy on Linux
(on Windows, inside WSL); it runs without Docker, and other systems are not supported.

```bash
git clone https://github.com/x-slasher/groundcv.git
cd groundcv/backend
uv sync --all-extras                       # Python 3.12 to 3.14 and every dependency
ollama pull gemma4:e4b                     # chat model
ollama pull qwen3-embedding:0.6b           # embedding model
uv run python scripts/download_models.py   # reranker and NLI models (asks first)
cd ../frontend && npm ci && npm run build  # web app: dependencies, then the page itself
```

You also need [Node.js](https://nodejs.org) 20.19 or newer in version 20, or 22.12 or newer, and for
rendering LibreOffice and the fonts:

```bash
sudo apt install libreoffice-writer fonts-crosextra-carlito fonts-crosextra-caladea fonts-liberation fontconfig
```

[docs/SETUP.md](docs/SETUP.md#ollama) has Ollama settings that make it faster. A development copy keeps its
data in `~/.groundcv`, apart from the Docker volume.

### 2. Run it from source

Stop the container first (`docker compose stop`), because both use port 8080. Then, from the `groundcv`
folder:

```bash
cd backend && uv run groundcv serve        # API and built web app on http://127.0.0.1:8080
```

To work on the web app, keep that running and open a second terminal in the `groundcv` folder:

```bash
cd frontend && npm run dev                 # live-reloading web app on http://127.0.0.1:5173
```

The dev server forwards `/api` calls to the backend. The page on port 8080 shows your web changes only
after `npm run build` in `frontend/`. For backend work,
`uv run groundcv chat` is often quicker than the browser, and `uv run groundcv analyze CV.docx JD.txt`
gives a quick score.

To try your change in the container, run `docker compose up -d --build`.

### 3. Run the tests

```bash
cd backend
uv run pytest -m "not live and not needs_lo"   # fast tests: no Ollama, no LibreOffice (minutes)
uv run pytest -m needs_lo                      # rendering tests: need LibreOffice
uv run pytest -m live --live                   # end-to-end tests: need Ollama and the models
uv run ruff check . && uv run ruff format --check .
scripts/gate.sh 18                             # lint + every test from every stage
cd ../frontend && npm test && npm run build
```

The fast tests replace the language model with a fake one, so they need no GPU or Ollama. All of
them take about 6 minutes on a laptop; while you work, run one folder, such as `tests/stage4`.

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
| Change the container | `Dockerfile`, `compose.yaml`, `compose.desktop.yaml` and `backend/scripts/container_forward.py` |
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
- `frontend/`: the web app. It is built into `frontend/dist/`, which the server serves.
- `docs/`: architecture, setup, performance, prompt-tuning and fine-tuning notes.
- `Dockerfile`, `compose.yaml`, `compose.desktop.yaml`: run GroundCV in a container, on Linux and
  with Docker Desktop.

## Third-party components

All Python dependencies are MIT, BSD or Apache-2.0 licensed (checked by
`backend/scripts/check_licenses.py`); there are no LGPL Python dependencies. Developer timing
traces use `opentelemetry-api` and `opentelemetry-sdk` (Apache-2.0, local file output only).
The optional `openvino` extra (`openvino-genai`, Apache-2.0) is used only by the developer
benchmark `backend/scripts/bench_openvino.py`. The optional `optimize` extra (`dspy` and
`optuna`, MIT) is used only for developer prompt tuning in `backend/optimize/` and is not in
the Docker image; it pulls in `orjson` (MPL-2.0 parts, used unmodified) and `regex`
(Apache-2.0 and CNRI-Python). The optional `training` extra (`torch`, CPU build, BSD;
`transformers`, `peft`, `sentencepiece`, Apache-2.0) is used only for developer fine-tuning
in `backend/training/` ([docs/FINETUNE.md](docs/FINETUNE.md)) and is not in the Docker
image. Page images are made with `pypdfium2` (Apache-2.0 or BSD-3-Clause; it includes
PDFium). LibreOffice, Ollama and the ONNX models run as separate programs or data files (see
[docs/SETUP.md](docs/SETUP.md)).

## License

MIT, see [LICENSE](LICENSE).
