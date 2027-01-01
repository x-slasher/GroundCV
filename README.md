# GroundCV

GroundCV tailors your CV to a job post on your own computer, without inventing anything about
you.

You upload your CV as a Word file or a PDF and paste a job post into a chat window. GroundCV
scores how well you fit, shows what matches and what is missing, and asks you about the gaps.
Then it shows the exact lines it wants to add and waits for your approval. You get back your CV,
tailored to that job, as DOCX or PDF. A Word file keeps its design; a PDF gets a simpler one. It
can also write a cover letter and a job email.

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
- **Tailored CV as DOCX or PDF**, with the design and page count of your Word file kept.
  Only the sections you already have are edited; no new ones are created.
- **PDF CVs too.** GroundCV makes a clean Word copy of the PDF, and you check it before it is used.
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
    A["Upload your CV (.docx or .pdf)<br/>and paste a job post"] --> B["Fit score<br/>matched and missing items"]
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

GroundCV runs on Linux, Mac and Windows. Install these first:

- **Docker:** [Docker Engine](https://docs.docker.com/engine/install/) 25 or newer on Linux,
  [Docker Desktop](https://docs.docker.com/desktop/) on Mac and Windows.
- **[Ollama](https://ollama.com/download)**, which runs the AI models on your computer.
- **[Git](https://git-scm.com/downloads)**, to download GroundCV.

Your computer needs:

- **Disk:** about 12 GB free, models included.
- **Memory:** 16 GB is recommended. Docker Desktop needs some of its own next to Ollama's.
- **Graphics card:** not needed.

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
fix problems is in [docs/SETUP.md](docs/SETUP.md).

## Using GroundCV

1. Open <http://127.0.0.1:8080>.
2. Attach your CV and paste a job post. A .docx gives the best result. For a PDF, GroundCV first shows
   you the Word copy it made; compare it with your PDF and say if it is right.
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
requests, with no rule broken). Put `GROUNDCV_AGENT=off` in `.env` and run `docker compose up -d` to
get a short fixed reply instead.

### Use from an MCP assistant (optional)

GroundCV can also serve its tools to an assistant that speaks the Model Context Protocol
(MCP). It uses stdio only, so no network port is opened. It is not in the app's image: it needs a
[development copy](#1-set-up-a-development-copy).

```bash
docker compose run --rm -T dev groundcv mcp     # the command your assistant starts (from the groundcv folder)
```

It sees only the project folder, so put your CV in `private/` and give its path as
`/work/groundcv/private/CV.docx`. Its data is apart from the app's.

Tools: `analyze` (a job post and the path of your CV; GroundCV copies the file and never changes
it; for a PDF it first returns the path of a Word copy for you to check), `record_answers`,
`correct_fact`, `propose_additions`, `approve_additions`, `revise_addition`, `build_cv`,
`cover_letter`, `email`, `career`, `profile_view` and `forget` (needs `confirm: true`). Deleting
the whole profile is not available over MCP. The same checks run as in the web app. The assistant
is told to show you the proposed lines and to approve only with your words, but GroundCV cannot
check who wrote an approval.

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

- **PDF CVs:** you get a simpler design in one column. Scans and files with a password can't be read.
  A .docx gives the best result.
- **Job posts** must be in English.
- **Word CVs from design tools** (every line a positioned shape): a new line is added only if the page
  has room for it. If the shapes are grouped or locked, you get the score, gap questions, cover letter
  and email, but no tailored file.

## Improve GroundCV on your own computer

GroundCV is open source, and you can change any part of it locally. The project has two parts:
`backend/` (Python, managed with [uv](https://docs.astral.sh/uv/)) and `frontend/` (React,
Vite and TypeScript).

### 1. Set up a development copy

Development runs in Docker too, with the same LibreOffice and fonts as the app, so these commands are
the same on Linux, Mac and Windows. You need Docker, Git and Ollama, as in the
[Quick start](#quick-start). On a Mac or Windows, write the `.env` line from there first.

```bash
git clone https://github.com/x-slasher/groundcv.git
cd groundcv
docker compose build dev                   # an image of about 1.8 GB, with Python, Node.js, LibreOffice and the fonts
ollama pull gemma4:e4b                     # chat model, if you don't have it yet
ollama pull qwen3-embedding:0.6b           # embedding model, if you don't have it yet
docker compose run --rm dev python scripts/download_models.py --all   # 1.8 GB, asks first
```

`--all` also gets a model that only the tests use; without it, those tests are skipped.

On Linux, if `id -u` does not print 1000, first put your own numbers from `id -u` and `id -g` in `.env`,
so that new files belong to you:

```bash
GROUNDCV_UID=1001
GROUNDCV_GID=1001
```

Tried on Linux only, with the setup for Docker Desktop as well, but not on a real Mac or Windows computer.
On Windows, a project folder inside WSL is faster.

### 2. Run your copy

```bash
docker compose up dev                      # Ctrl+C stops it
```

Open <http://127.0.0.1:5173>. Edit the files with your usual editor: the page reloads when you change the
web app. After a change in the Python code, run `docker compose restart dev`. The app on port 8080 can keep
running, because the development copy has its own port and its own data (the Docker volume
`groundcv_dev-data`; `docker compose down -v` deletes both).

For backend work, the terminal is often quicker than the browser:

```bash
docker compose run --rm dev groundcv chat
docker compose run --rm dev groundcv analyze /work/groundcv/private/CV.docx /work/groundcv/private/JD.txt
```

The container sees only the project folder. Put a real CV in `private/`, which Git ignores.

To try your change in the app itself, run `docker compose up -d --build`.

### 3. Run the tests

```bash
docker compose run --rm dev pytest -m "not live and not needs_lo"   # fast tests: no Ollama, no LibreOffice (minutes)
docker compose run --rm dev pytest -m needs_lo                      # rendering tests: use LibreOffice
docker compose run --rm dev pytest -m live --live                   # end-to-end tests: need Ollama and the models
docker compose run --rm dev ruff check .
docker compose run --rm dev ruff format --check .
docker compose run --rm dev scripts/gate.sh 19                      # lint + every test from every stage
docker compose run --rm -w /work/groundcv/frontend dev npm test     # web app
docker compose run --rm -w /work/groundcv/frontend dev npm run build
```

The fast tests replace the language model with a fake one, so they need no GPU or Ollama. All of
them take about 6 minutes on a laptop; while you work, run one folder, such as `tests/stage4`.
Commands start in `backend/`.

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
| Change how a PDF CV is read | `backend/core/ingest/pdf_read.py` and a synthetic PDF in `backend/tests/stage19/pdfs.py` |
| Change how the DOCX is written | `backend/core/writer/` |
| Change the container | `Dockerfile`, `compose.yaml`, `compose.desktop.yaml` and `backend/scripts/container_forward.py` |
| Change the web app | `frontend/src/` |
| Try a different model | `GROUNDCV_MODEL=<ollama tag>` (see [docs/SETUP.md](docs/SETUP.md)) |

### 5. Measure before you claim

If your change touches matching, answer reading, routing, wording or verification, measure it.
The eval sets in `backend/tests/eval/` are synthetic and labelled.

```bash
docker compose run --rm dev python scripts/ci_evals.py              # recorded model replies, no Ollama; compares with evals/baseline.json
docker compose run --rm dev pytest -m live --live                   # live evals with Ollama; reports go to evals/reports/
docker compose run --rm dev python -m evals.conversations           # whole made-up chats with Ollama; prints a pass rate
docker compose run --rm dev python scripts/rerecord.py              # after a prompt change: record fresh replies
docker compose run --rm dev python -m evals.accept --reason "why"   # accept the new numbers as the baseline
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

## Project structure

```text
groundcv/
├── backend/              Python: the server and everything that works on a CV
│   ├── core/             reads the CV and job post, scores, checks lines, writes the files
│   ├── conversation/     the chat: understands messages and decides the next step
│   ├── api/              the local web server
│   ├── mcp_server/       optional connection for AI assistants
│   ├── tests/            tests, with made-up CVs and job posts
│   ├── evals/            measures how good the results are
│   ├── optimize/         experiments with prompts
│   ├── training/         experiments with a smaller model
│   └── scripts/          model downloads, test runner and other tools
├── frontend/             React and TypeScript: the chat page and the "My data" page
├── docs/                 setup, architecture and performance guides
├── Dockerfile            builds the app, and the development container
├── compose.yaml          starts it on Linux
└── compose.desktop.yaml  starts it with Docker Desktop (Mac and Windows)
```

The page in `frontend/` sends your messages to `backend/api/`. `conversation/` decides what to do and
calls the tools in `core/`, which do the work and hold the safety checks. The AI models run outside the
project, in Ollama. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) explains each part in detail.

## License

MIT, see [LICENSE](LICENSE).
