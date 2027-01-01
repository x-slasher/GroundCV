# GroundCV architecture

GroundCV is a local chat assistant built from three parts: a web app, a conversation engine
that tracks where the user is, and a set of tools that do the real work on the CV. A small
language model runs on the same computer through Ollama. It reads and writes text. But every
decision (the score, which lines change, whether a line is true) is made in plain Python code.

This page explains how the parts fit together. Paths are relative to `backend/` unless they
start with `frontend/` or `docs/`.

## Contents

- [Design rules that shape the code](#design-rules-that-shape-the-code)
- [The big picture](#the-big-picture)
- [Layers](#layers)
- [Repository map](#repository-map)
- [A conversation, step by step](#a-conversation-step-by-step)
- [How a message is understood](#how-a-message-is-understood)
- [Analysis: from a CV and a job post to a score](#analysis-from-a-cv-and-a-job-post-to-a-score)
- [Gap questions and answers](#gap-questions-and-answers)
- [Proposed lines](#proposed-lines)
- [Building the tailored CV](#building-the-tailored-cv)
- [Reading a DOCX safely](#reading-a-docx-safely)
- [Reading a PDF](#reading-a-pdf)
- [Checking every new line](#checking-every-new-line)
- [Cover letters and emails](#cover-letters-and-emails)
- [Change requests after delivery](#change-requests-after-delivery)
- [Models and outside programs](#models-and-outside-programs)
- [Third-party licences](#third-party-licences)
- [Data and privacy](#data-and-privacy)
- [Staying inside the context window](#staying-inside-the-context-window)
- [Speed](#speed)
- [Quality: tests, evals and gates](#quality-tests-evals-and-gates)

## Design rules that shape the code

Six rules explain most of the design. If a part of the code looks unusual, one of these is
usually the reason.

| Rule | What it means in the code |
|---|---|
| **No invented information** | Every line GroundCV writes must trace back to a fact from the CV or an answer the user gave. A verifier checks each line before it reaches the file. Job titles are never changed. |
| **Code decides, the model writes** | Python controls the conversation state, scoring, which edits happen and verification. The model only extracts facts, classifies messages, reads answers and writes wording. |
| **Rules live inside tools** | Verification, render checks and preconditions run inside the tool that needs them. So the web app, the terminal chat, the agent loop and an MCP client all get the same checks, and none of them can skip one. |
| **Surgical DOCX edits** | Only the XML paragraphs on the edit list change. Every other part of the file stays byte-identical to the cleaned original. The user's upload is never touched; all work happens on a copy. |
| **Local only** | At run time the only network calls go to Ollama on `127.0.0.1`. The API binds to `127.0.0.1`. There is no telemetry. |
| **Fit the context window** | Every model call must fit `num_ctx` (4096 tokens by default). Long inputs are split into chunks, never cut silently. |

## The big picture

```mermaid
flowchart LR
    subgraph user["On the user's computer"]
        direction LR
        browser["Web app<br/>(React, in the browser)"]
        cli["Terminal chat<br/>groundcv chat"]
        mcpc["MCP assistant<br/>(optional, stdio)"]

        subgraph app["GroundCV (Python)"]
            api["FastAPI server<br/>127.0.0.1:8080"]
            mcps["MCP server<br/>stdio only"]
            engine["Conversation engine"]
            tools["Tool registry"]
            core["Core pipeline<br/>ingest, extract, match,<br/>score, edit, verify, render"]
        end

        ollama["Ollama<br/>127.0.0.1:11434<br/>chat + embedding models"]
        onnx["ONNX models<br/>reranker + NLI"]
        lo["LibreOffice<br/>DOCX to PDF"]
        store[("Data volume<br/>profile, saved chats, sessions")]
    end

    browser -- "HTTP + server-sent events" --> api
    cli --> engine
    mcpc -- "stdin / stdout" --> mcps
    api --> engine
    engine --> tools
    mcps --> tools
    tools --> core
    core --> ollama
    core --> onnx
    core --> lo
    core --> store
```

Everything in the diagram runs on one machine. Nothing leaves it unless the user connects a
cloud MCP assistant. The README explains that choice.

## Layers

```mermaid
flowchart TB
    subgraph L1["1. Ways in"]
        web["frontend/<br/>React + Vite + TypeScript"]
        apiL["api/app.py<br/>FastAPI, SSE stream"]
        cliL["core/cli.py<br/>Typer commands"]
        mcpL["mcp_server/<br/>MCP over stdio"]
    end
    subgraph L2["2. Conversation"]
        router["conversation/router.py<br/>message to intents"]
        eng["conversation/engine.py<br/>state machine, one step at a time"]
        agent["conversation/agent.py<br/>capped loop for free-form changes"]
    end
    subgraph L3["3. Tools"]
        reg["core/tools.py<br/>schemas, preconditions, run"]
    end
    subgraph L4["4. Pipeline"]
        direction LR
        ing["ingest/"]
        ext["extract.py"]
        jd["jd.py"]
        match["match.py + retrieval/"]
        score["score.py"]
        gaps["gaps.py"]
        add["additions.py + placement.py"]
        build["build.py, plan_edits.py,<br/>rewrite.py, verify.py"]
        writer["writer/ + render.py"]
        letters["letters.py"]
    end
    subgraph L5["5. Foundations"]
        direction LR
        llm["llm.py<br/>Ollama client"]
        budget["budget.py<br/>token estimates"]
        prompts["prompts/*.md"]
        models["models/<br/>ONNX loading"]
        docx["docx_package.py"]
        st["store/<br/>profile, history, session, cleanup"]
    end

    web --> apiL --> eng
    cliL --> eng
    mcpL --> reg
    router --> eng
    eng --> agent
    eng --> reg
    agent --> reg
    reg --> L4
    L4 --> L5
```

Each layer talks only to the one below it. The MCP server skips the conversation layer and
calls the tools directly, which is safe because the rules live inside the tools.

## Repository map

| Folder | What lives there |
|---|---|
| `backend/core/` | The pipeline: ingest, extraction, job post parsing, matching, scoring, gap answers, edits, verification, DOCX writing, rendering, letters, storage and the tool registry |
| `backend/core/prompts/` | One Markdown file per prompt. Each one states its rules and its JSON schema |
| `backend/conversation/` | Router, conversation engine, states, context and the agent loop |
| `backend/api/` | FastAPI app. It also serves the built web app from `frontend/dist/` |
| `backend/mcp_server/` | The optional MCP server |
| `backend/evals/` | Metrics, eval runners, `baseline.json` and `accept.py` |
| `backend/tests/` | Tests per stage (`stage0/` to `stage19/`), synthetic fixtures, eval sets and recorded model replies |
| `backend/scripts/` | `gate.sh`, `docker_smoke.sh`, benchmarks, model downloads, licence check |
| `backend/optimize/`, `backend/training/` | Developer experiments: prompt tuning with DSPy and helper-model fine-tuning |
| `frontend/` | The web app |
| `Dockerfile`, `compose.yaml`, `compose.desktop.yaml` (project folder) | The container, for Linux and for Docker Desktop |
| `docs/` | Setup, performance notes, prompt-tuning and fine-tuning notes, this page |

## A conversation, step by step

The engine (`conversation/engine.py`) is an explicit state machine. Allowed moves are listed in
`conversation/states.py`, and any other move raises an error. Only one step runs at a time per
session. A message that arrives meanwhile gets a short "busy" reply.

```mermaid
stateDiagram-v2
    [*] --> WAIT_INPUT
    WAIT_INPUT --> ANALYZING: CV and job post received
    ANALYZING --> SHOW_RESULT: score, matched and missing items
    SHOW_RESULT --> GAP_QA: user answers gap questions
    GAP_QA --> GAP_QA: more answers, follow-ups
    SHOW_RESULT --> PROPOSE_ADDITIONS: user says go ahead
    GAP_QA --> PROPOSE_ADDITIONS: user says go ahead
    PROPOSE_ADDITIONS --> PROPOSE_ADDITIONS: edit or remove a line
    PROPOSE_ADDITIONS --> BUILDING: user approves
    BUILDING --> BUILDING: over the page budget, user picks an option
    BUILDING --> DELIVERED: DOCX and/or PDF ready
    DELIVERED --> REVISING: change request
    REVISING --> DELIVERED: rebuilt file
    DELIVERED --> ANALYZING: new job post
    ANALYZING --> PAUSED: user presses stop
    BUILDING --> PAUSED: user presses stop
    PAUSED --> ANALYZING: try again
    PAUSED --> BUILDING: try again
```

Stopping cancels the running step and throws away its partial output. The inputs are kept, so
"try again" reruns the same step. Any other message is handled as if the stop never happened.

The engine sends events to the web app as a stream: `progress`, `reply`, `quick_replies`,
`file` and `preview`. The web app shows them as chat messages, buttons, download links and a
page preview.

## How a message is understood

The router (`conversation/router.py`) turns one message into a list of intents, such as
`answer`, `approve`, `edit_request`, `cover_letter` or `new_jd`. Code handles every case that
needs no judgement. The model handles the rest. Then code checks what the model said.

```mermaid
flowchart TD
    msg["User message + attachments"] --> att{"Attachment?"}
    att -- ".docx" --> cv["new_cv"]
    att -- ".pdf" --> copy["Word copy is made and shown:<br/>is this right?"]
    copy -- "the user says yes" --> cv
    copy -- "no, or not readable" --> refuse["Fixed reply:<br/>please upload a .docx"]
    att -- "other" --> refuse
    att -- "none / also text" --> clean["Strip invisible characters"]
    clean --> rules{"Decided in code?"}
    rules -- "stop, retry, yes/no to an open question,<br/>what did you change, delete my profile,<br/>greeting, bare link, long job post,<br/>short reply to a follow-up" --> intent["Intent(s)"]
    rules -- "anything else" --> model["Model: route.md<br/>(JSON schema, temperature 0)"]
    model --> post["Code checks:<br/>open page choice, short question<br/>taken for a job post,<br/>several answers merged into one"]
    post --> intent
    intent --> handlers["Engine handler per intent"]
```

The model never sees the session as instructions. The CV, the job post and the user's message
always sit inside clear tags such as `<user_message>`, under a rule that their content is data.

## Analysis: from a CV and a job post to a score

`core/analyze.py` runs the analysis. Independent model calls run at the same time
(`core/aio.py`), and an unchanged CV reuses its stored extraction instead of reading it again.

```mermaid
flowchart TD
    jdtext["Job post text"] --> check["JD check<br/>(is this one job post?)"]
    check -->|fails| stop1["Ask for a single job post"]
    check -->|passes| fork["Start the analysis"]
    cvfile["CV .docx (a copy)"] --> fork

    fork --> ingest["Ingest<br/>safe unzip, accept tracked changes,<br/>strip comments, region map"]
    ingest --> reuse{"Same CV as last time?"}
    reuse -- yes --> stored["Stored facts"]
    reuse -- no --> extract["Extract facts<br/>code for lists and tables,<br/>model per role and section"]
    fork --> parse["Parse the job post<br/>into requirements (must / nice)"]

    stored --> match
    extract --> match
    parse --> match

    subgraph match["Matching, cheapest first"]
        direction TB
        m1["1. Skill: exact or synonym match,<br/>or a member of the kind asked for"] --> m2["2. Years: computed from role dates"]
        m2 --> m3["3. Others: BM25 + embeddings,<br/>fused with RRF, top 10 reranked"]
        m3 --> m4{"Reranker score"}
        m4 -- "high" --> matched["matched"]
        m4 -- "low, names a tool" --> missing["missing"]
        m4 -- "low, describes a skill" --> judge["model judges<br/>(batches of 8)"]
        m4 -- "in between" --> judge
    end

    match --> score["Score in code<br/>S = 10 x sum(w x c) / sum(w)"]
    score --> view["Results view:<br/>score, reason, matched,<br/>partial and missing items"]
```

The score formula is simple on purpose: `w` is 2 for a must-have and 1 for a nice-to-have, and
`c` is 1 for matched, 0.5 for partial and 0 for missing. Years, degree, location and language
count only if the user says so for that item. Personal qualities ("passion", "attention to
detail") are listed but never scored or asked about, because a CV cannot show them
(`core/qualities.py`). A user can always see why the score is what it is.

Some job posts describe skills instead of naming tools. Two steps keep those fair. A kind of
tool is met by any member the CV names: PostgreSQL is a relational database
(`core/skill_kinds.yaml`). And the reranker, which compares wording, cannot call a described
skill missing on its own: the model judges it, and must quote a CV line. For broad areas such as
concurrency or networking, CV lines with a sign of the area ("Celery", "Nginx") are shown to the
model first (`core/skill_signs.yaml`). Signs only choose what it sees, and one indirect line is
never more than a partial match.

After the model has read the job post, code traces every requirement back to its line
(`core/jd_lines.py`): "A, B, or C" that was split becomes one requirement again, and a line of a
requirements section that led to nothing is added in the post's own words. Tools that only the
duties mention count as nice to have, and "tools such as A, B and C" is one requirement. Up to two
main duties that name no tool are also listed as nice to have and asked about.

## Gap questions and answers

Each partial or missing item gets a numbered question. The user can answer several at once, in
any order and in their own words: "10 yes, at Company B for order events. 12 no".

1. The model (`parse_answers.md`) sees the message together with the questions that are open. It
   maps the message to item numbers and pulls out status, company, what they did, scale, dates and
   level (`familiar`, `used`, `production`, `led`). It can also say "unclear", and then the app
   asks again.
2. Code then checks the result against the user's own words (`core/gaps.py`):
   - an item the message never mentions is dropped (no guessed answers);
   - the number the user wrote wins over the model's number;
   - a plain "6 no" or "GraphQL no" that the model left out is added;
   - a level the user stated ("I led", "in production", "only on my laptop") wins over an empty
     or weaker reading.
3. A missing detail gets one short follow-up question ("Where did you use Kafka?").
4. An answer that clashes with what is already known (an earlier "no", a different company,
   dates outside the role named) gets a question instead of being saved.
5. Answers, including an explicit "no", are stored in the profile by requirement, so the next
   job post that asks for the same skill does not ask again.
6. The score is recomputed after each batch of answers.

The sentence that says what was noted is fixed text. With `GROUNDCV_NATURAL_REPLIES=1` (off by
default) the model rewords it, and code falls back to the fixed sentence if a name, number or "no"
is not the same (`core/same_facts.py`).

## Proposed lines

`core/placement.py` decides where each answer goes. It never creates a section the CV lacks.

| Answer | Goes to |
|---|---|
| A skill with no context, or level familiar | The best-matching existing skills line |
| Work at a role, level used or higher | A new bullet under that role, plus the skills line if needed |
| A personal or side project | The projects section |
| A certification or course | The certifications section |
| The target section is missing | The closest existing section, or a question to the user |

`core/additions.py` then writes the line. Skill and certification items use the user's words
directly. Bullets are drafted by the model and checked in code. If a draft fails, it is
redrafted once with the problem stated. If it fails again, a template sentence built only from
the answer is used. If even that fails, the item is dropped and the user is told. Every
proposed line is shown with its number and location, and nothing goes into the file before the
user approves it.

## Building the tailored CV

`core/build.py` runs the build inside the `build_cv` tool, so every check below always runs.

```mermaid
flowchart TD
    approved["Approved lines + CV regions"] --> plan["Plan the edit list<br/>(plan_edits.py)"]
    plan --> ops["Edit operations:<br/>reorder bullets by relevance,<br/>swap in the job's term for the same thing,<br/>insert approved lines,<br/>rewrite an existing summary"]
    ops --> verify["Verify every new or changed line<br/>(code, NLI, model)"]
    verify -->|fails| skip["Leave it out and tell the user"]
    verify -->|passes| apply["Apply edits to a copy of the<br/>cleaned baseline (writer/)"]
    apply --> validate["Validate: zip opens, every part parses,<br/>python-docx opens it"]
    validate --> render["Render with LibreOffice<br/>(own profile, timeout)"]
    render --> layout{"Layout check:<br/>unedited text unchanged?<br/>headers, footers, boxes identical?"}
    layout -- no --> undo["Retry once without moves and drops;<br/>still failing: leave out the edits<br/>on the affected pages and say so"]
    undo --> render
    layout -- yes --> pages{"Page count within budget?"}
    pages -- "over" --> choose["Drop the least relevant bullet,<br/>or ask: keep the page or remove a new line"]
    choose --> render
    pages -- "ok" --> out["DOCX and/or PDF<br/>+ page preview"]
```

The writer edits only the paragraphs named in the edit list. Each operation carries the text it
expects to find. If that text has changed, the operation is skipped and logged. Text boxes have
two copies in a DOCX (a modern one and a fallback one), and both are changed together.

## Reading a DOCX safely

An uploaded file is untrusted, so ingest (`core/ingest/`) is careful:

```mermaid
flowchart LR
    up["Upload"] --> copy["Copy into the<br/>session folder"]
    copy --> unzip["safe_unzip<br/>no path traversal, no symlinks,<br/>size and ratio limits, no macros"]
    unzip --> xml["safe_xml<br/>no entities, no network,<br/>no huge trees"]
    xml --> tracked["Accept tracked changes"]
    tracked --> comments["Strip comments"]
    comments --> baseline[("Cleaned baseline")]
    baseline --> regions["Region map<br/>every paragraph gets an address,<br/>a type and a section"]
    baseline --> tables["Table check<br/>data table or layout table"]
```

The cleaned baseline is saved once. Every later comparison and every byte-identical check uses
it. Paragraph addresses look like `body/tbl[2]/tr[3]/tc[1]/p[0]`, so an edit always points to
one exact place in the XML. In a CV made of positioned
shapes (common in design-tool exports) nothing flows, so `core/writer/shapes.py` adds a line as a
copy of the shape above it and moves the shapes below down by the same distance; a check of every
word on the rendered page follows. If there is no room, or a position cannot be read, the line is
left out and the user is told why. Grouped or locked shapes get analysis only: score, questions,
cover letter and email.

## Reading a PDF

A PDF stores letters at positions, not paragraphs. GroundCV turns it once into a clean Word copy, and
from then on the copy is the uploaded CV. Code does this; no model is used.

```mermaid
flowchart LR
    pdf["Uploaded PDF<br/>never changed"] --> read["pdf_read.py, its own process<br/>limits on time, memory and pages"]
    read --> hidden["Leave out text<br/>nobody can see"]
    hidden --> layout["Find columns, lines, paragraphs,<br/>bullets, headings and tables"]
    layout --> write["pdf.py writes a<br/>one-column Word copy"]
    write --> check{"Every word there once?<br/>Second reader sees<br/>the same letters?"}
    check -- no --> ask["Ask for the .docx"]
    check -- yes --> user{"The user checks<br/>the copy"}
    user -- no --> ask
    user -- yes --> ingest["Ingest, as for<br/>any Word CV"]
```

The copy keeps the words, not the design: it has one column and plain styles. The check covers the
words, not their order, and the order of an unusual layout can be wrong. That is why the user checks the
copy. A .docx gives the best result.

These PDFs are refused with a reason: scans (there is no text recognition), files with a password,
damaged files, fonts that cannot be turned back into letters, and files over a limit. The limits are
10 MB, 15 pages, 40 seconds and 2 GB of memory, set by `max_upload_mb`, `pdf_max_pages`,
`pdf_timeout_s` and `pdf_memory_mb` in `core/config.py`.

## Checking every new line

`core/verify.py` checks lines in three layers, cheapest first:

```mermaid
flowchart LR
    line["New or changed line"] --> code{"Code check<br/>numbers, companies, level words,<br/>skills not in the sources"}
    code -- fail --> reject["Rejected"]
    code -- pass --> nli{"NLI model<br/>does the source support it?"}
    nli -- "clearly yes" --> accept["Accepted"]
    nli -- "clearly no" --> reject
    nli -- "unsure" --> llm{"Model check<br/>verify_line.md"}
    llm -- yes --> accept
    llm -- no --> reject
```

The sources for a line are the CV facts and the user's answers it is based on. A line that
claims "led a team of 6" when the answer said "4 devs" fails the code check before any model is
asked.

## Cover letters and emails

`core/letters.py` writes a cover letter (DOCX) and a job email (subject and body). The email is
never sent; there is no send action anywhere in the code. The job post may supply the company
name, the role title and what the employer needs. Every sentence about the user must cite
profile facts and pass the same verifier. A sentence in the first person counts as a claim
about the user, whatever the model labels it. A sentence that still fails after one redraft is
left out.

## Change requests after delivery

Most requests have a fixed path in code ("drop bullet 4", "PDF please"). A free-form request
("make the Kafka line shorter and keep it to one page") goes to a small agent loop
(`conversation/agent.py`).

```mermaid
sequenceDiagram
    participant U as User
    participant E as Engine
    participant A as Agent loop
    participant M as Model (agent_step.md)
    participant T as Tools

    U->>E: free-form change request
    E->>A: run_loop(request)
    loop at most 6 model calls, 4 tool calls
        A->>M: request + what happened so far
        M-->>A: one action (tool, question, decline or done)
        A->>A: code checks the action
        alt allowed tool with valid arguments
            A->>T: call_tool (same checks as everywhere)
            T-->>A: result
        else not allowed
            A->>A: refuse and record it
        end
    end
    A-->>E: outcome
    E-->>U: approval card, rebuilt file,<br/>a question or a fixed reply
```

The loop can only call six tools: `build_cv`, `revise_addition`, `record_answers`,
`propose_additions`, `correct_fact` and `profile_view`. It cannot approve lines, change job
titles or add sections. Anything new the user describes is recorded and shown for approval
first. The loop was adopted because it measured better than fixed replies: 0.79 against 0.37
on 30 held-out requests, with no rule broken. `GROUNDCV_AGENT=off` turns it off.

## Models and outside programs

| Part | Default | Runs in | Used for |
|---|---|---|---|
| Chat model | `gemma4:e4b` | Ollama | Fact extraction, job post parsing, routing, answer reading, drafting lines, letters, borderline match judgements |
| Embedding model | `qwen3-embedding:0.6b` | Ollama | Dense retrieval and bullet relevance |
| Reranker | `jina-reranker-v1-tiny-en` | ONNX Runtime | Scores the top 10 candidate facts per requirement |
| NLI model | `nli-deberta-v3-small` | ONNX Runtime | First check that a source supports a new line |
| `pdfplumber` | Python package | separate process | Reads the words of a PDF CV |
| LibreOffice | system package | separate process | DOCX to PDF, page count |
| `pypdfium2` (PDFium) | Python package | in process, worker thread | Page images for the preview and the layout check; second reader of a PDF CV, in the separate process |

`core/programs.py` finds LibreOffice, `core/fonts.py` asks `fc-match` whether the CV's fonts are installed, and
`core/files.py` holds the file locks and the deletion of stored files.

The app runs in a container. On Linux (`compose.yaml`) the
container uses the computer's own network, so "only 127.0.0.1" keeps its meaning, and
Ollama stays outside. Docker Desktop on a Mac or Windows has no such network, so with
`compose.desktop.yaml` the script `scripts/container_forward.py` starts the app and passes two
connections on: from the computer's 127.0.0.1 to the app, and from the app to Ollama on the
computer. In both cases the app runs as a normal user without special rights; only the data volume
(`/data`) and a temporary folder in memory are writable. `.dockerignore`
lists the files that may go into the image, so personal files cannot. The models are not in the
image, because they are downloaded only after the user agrees.

All model calls go through `core/llm.py`. JSON calls pass the schema in Ollama's `format`
field, with thinking turned off. Extraction, routing, answer reading and verification use
temperature 0 to 0.2. Writing uses 0.4 to 0.6. ONNX models are pinned by revision and
SHA-256 in `core/models/registry.yaml` and load offline from `/data/models`. Models
download only at install time, and only after the user agrees.

## Third-party licences

All Python dependencies are MIT, BSD or Apache-2.0 licensed, apart from the parts named below. CI
checks them with `scripts/check_licenses.py`: no GPL or AGPL package is allowed, and an LGPL package
must be listed here. There are no LGPL packages today.

| Package | Licence | Use |
|---|---|---|
| `pypdfium2` | Apache-2.0 or BSD-3-Clause; includes PDFium | Page images |
| `opentelemetry-api`, `opentelemetry-sdk` | Apache-2.0 | Developer timing traces, written to a local file only |
| `dspy`, `optuna` (`optimize` extra) | MIT | Developer prompt tuning in `optimize/`. In the development image, not in the app |
| `orjson`, `regex` (come with `dspy`) | MPL-2.0 parts, used unmodified; Apache-2.0 and CNRI-Python | As above |
| `torch` (CPU build), `transformers`, `peft`, `sentencepiece` (`training` extra) | BSD; the others Apache-2.0 | Developer fine-tuning in `training/` ([FINETUNE.md](FINETUNE.md)). In neither image |
| `openvino-genai` (`openvino` extra) | Apache-2.0 | The developer benchmark `scripts/bench_openvino.py`. In neither image |

LibreOffice, Ollama and the ONNX models are separate programs or data files. The licences of the ONNX
models are in [SETUP.md](SETUP.md#onnx-models).

## Data and privacy

```mermaid
flowchart LR
    subgraph keep["Kept until the user deletes it"]
        prof[("profile.db<br/>facts, answers incl. 'no',<br/>settings, embedding cache")]
        base["profile/<br/>cleaned base CV + region map"]
        hist[("history.db + history/<br/>saved chats, job posts,<br/>delivered files")]
    end
    subgraph job["About one job: deleted after 24 h idle<br/>or when a new job post arrives"]
        sess["sessions/&lt;id&gt;/<br/>job post, results, drafts,<br/>generated files, render folders"]
    end
    logs["Logs<br/>IDs, counts and timings only"]

    upload["User's file"] -.->|copied, never modified| sess
    sess -- "facts and answers" --> prof
    sess -- "messages, results, files<br/>(can be turned off)" --> hist
```

Chats are saved by the engine (`core/store/history.py`), so the web app and the terminal chat both save.
One chat is live at a time; older ones can be read, renamed, deleted or started again as a new chat.
Replies marked good or wrong can be downloaded as examples; nothing is sent or trained by itself.

`core/store/cleanup.py` deletes idle sessions at startup and every 30 minutes; saved chats stay. Logs never
contain CV or job text. The developer timing trace (`--trace`) is off by default and also
records step names, counts and timings only.

Other web pages open in the same browser can send requests to 127.0.0.1, so `api/guard.py`
answers only when the `Host` header is a local name and the `Origin`, if sent, is the app's own
address. `core/store/private.py` makes the app folder readable by its owner only. When that is not
possible (a folder of another account, a disk without permissions), the page shows a warning.

The "My data" screen reads the profile through `core/my_data.py` (`GET /api/my-data`). Its Forget
and Delete everything buttons run the same `forget` and `delete_profile` tools as the chat, under
the same lock as a chat message (`Engine.run_tool`), so they are refused while a step is running.

## Staying inside the context window

The default `num_ctx` is 4096 tokens, which is small. `core/budget.py` estimates tokens
conservatively and splits long inputs into chunks. For example, CV extraction makes one call
per role, and letters choose the most relevant facts within a budget (`core/retrieval/select.py`)
and log how many were left out. Prompts put the fixed parts first (rules, schema, example) and
the variable parts last, so Ollama can reuse its cache for the shared beginning.

## Speed

On a 6-core laptop CPU with no GPU, the first analysis of the synthetic reference CV took
about 40 seconds, down from 82. These changes made the difference:

- The JD check runs first; then CV extraction and job post parsing run at the same time.
- An unchanged CV reuses its stored facts (65 seconds down to 23 seconds in that step).
- Chat requests keep the model loaded for 30 minutes (`keep_alive`).
- Each CV section asks the model only for its own fields (26% faster on 13 synthetic CVs).
- A long job post is checked by its outline (up to 34 seconds down to 5 to 11).

Running two model requests at once was measured too, and it did not help on this CPU, so the
default stays at one. [PERFORMANCE.md](PERFORMANCE.md) has the model and quantization study,
and [SETUP.md](SETUP.md) lists the Ollama settings that make it faster still.

## Quality: tests, evals and gates

```mermaid
flowchart LR
    change["Code or prompt change"] --> fast["Fast tests<br/>FakeLLM, no Ollama"]
    fast --> replay["Replay evals<br/>recorded model replies<br/>on synthetic data"]
    replay --> live["Live evals<br/>real Ollama,<br/>3 runs for noisy sets"]
    live --> compare{"Better than<br/>baseline.json?"}
    compare -- yes --> accept["evals.accept --reason<br/>new baseline"]
    compare -- no --> drop["Not adopted"]
    accept --> gate["scripts/gate.sh N<br/>lint + every stage's tests"]
```

- **Fast tests** replace the model with `FakeLLM`, which returns queued replies and records
  every call, so a test can check prompts and call counts.
- **Recorded replies** (`tests/eval/replay/`) let CI run the evals on synthetic data without
  Ollama.
- **Eval sets** in `tests/eval/` are synthetic and labelled: tech and non-tech job posts, posts that
  describe skills, routing cases, gap answers, grounding pairs, change requests and whole
  conversations. Routing cases, gap answers and change requests are split: tuning never uses the
  test split, and adoption decisions use only that one. Some conversations are kept aside in the
  same way (`held.yaml`).
- **Measure before claiming.** A new AI component is adopted only if the evals show it helps.
  Two experiments were measured and not adopted: DSPy prompt tuning (no gain over the current
  prompts) and a fine-tuned 0.6B helper model (faster, but less accurate). The reports are in
  [PROMPT-OPTIMIZATION.md](PROMPT-OPTIMIZATION.md) and [FINETUNE.md](FINETUNE.md).
- **The container.** `scripts/docker_smoke.sh`, also run by CI, builds the image, starts it and checks its
  address, rights, contents, PDF fonts and stored data.
- **Stage gates.** `scripts/gate.sh N` runs lint and every test from stage 0 to N, so a change
  in one stage cannot quietly break an earlier one. `--live` adds the tests that need Ollama.
