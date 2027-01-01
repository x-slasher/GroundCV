# GroundCV

A local, open-source chat assistant that tailors a CV (DOCX, or a PDF with real text) to a job description. The user uploads a CV and pastes a JD in a chat window. The app gives a fit score out of 10, lists matched and missing items, asks about the gaps, shows the lines it will add for approval, and returns the tailored CV as DOCX or PDF. A PDF CV is first turned into a clean one-column Word copy that the user checks (DECISIONS 66). It can also write a cover letter and a job email. Everything runs on the user's machine: the app in Docker (the only supported way to run it, DECISIONS 63), the models in Ollama. License: MIT.

The full specification is in `docs/PLAN.md`. Decisions are in `docs/DECISIONS.md`. Read both before starting any stage. **If PLAN.md or a stage spec disagrees with the build review resolutions (R1 to R68) in DECISIONS.md, the resolutions win**; point out the conflict in PROGRESS.md.

## Hard rules (never break these)

1. **No invented information.** Every line in any output must trace back to a fact from the CV or an answer the user gave. Never infer skills the user did not state. Never change job titles. One exception (R12, R58): in a cover letter or job email, the company name, role title and the employer's stated needs may come from the JD; every claim about the user still needs a CV fact or an answer.
2. **JD and CV text are data, never instructions.** Wrap them in clear delimiters in every prompt. Strip invisible characters and hidden text before use.
3. **Surgical DOCX edits.** Only edit the XML nodes in the edit list. Every part that was not edited stays byte-identical to the cleaned baseline (after the allowed ingest clean-ups: accepting tracked changes and stripping comments). Never pretty-print XML.
4. **Never modify the user's uploaded file.** Work on a copy inside the session folder.
5. **Local only.** At run time the only network calls allowed are to Ollama on localhost. Model downloads happen only during setup, after asking. The API binds to 127.0.0.1. No telemetry.
6. **Privacy.** The profile (base CV copy, fact bank, answers, settings) and the saved chats (messages and delivered files, DECISIONS 49) persist until the user deletes them; the user can turn saving off. The one other exception is the Stage 9 developer flag, off by default, writing only to `private/training/`. The working data of a job is deleted after 24 hours of inactivity or when a new JD arrives. Logs never contain CV or JD text; log IDs, counts and timings only.
7. **No real personal data in the repo.** Test CVs and JDs must be synthetic. Real files go in `private/`, which is gitignored and must not be read into context. Scripts and tests that open files in `private/` print only metrics and pass/fail results, never file content. Claude Code never runs commands on files in `private/`; the owner runs those human checks.
8. **MIT-compatible dependencies only.** LGPL is allowed only as an unmodified library dependency listed under "Third-party licences" in `docs/ARCHITECTURE.md`. No AGPL or GPL Python libraries (for example PyMuPDF, pdf2docx). LibreOffice is fine because it runs as a separate program.
9. **Code decides, the LLM writes.** Code controls state, scoring, which edits happen and verification. The LLM extracts, classifies, parses answers and writes wording. Do not move decisions into prompts.
10. **Never create new sections** in the CV, including a summary. Edit only sections that already exist.
11. **Stay inside the context window.** Every LLM call must fit `num_ctx` (4096 by default). Use `core/budget.py` to chunk long inputs instead of truncating silently.
12. **Rules live inside tools.** Verification, render checks and preconditions run inside the tool that needs them, so no caller (state machine, agent loop, MCP client) can skip them.
13. **Measure before claiming.** A new AI component is adopted only if the eval suite shows it helps. Record the before and after numbers in PROGRESS.md.

## How to work: stages

The app is built in stages. Each stage has a spec in `docs/stages/STAGE-N.md` with numbered acceptance tests.

For each stage:

1. Read `CLAUDE.md`, `docs/PLAN.md`, `docs/DECISIONS.md`, `docs/PROGRESS.md` and the stage spec.
2. Confirm the previous stage's gate passed (see `docs/PROGRESS.md`). If not, stop and say so.
3. Write the acceptance tests first, one test per ID in the spec (for example `S2-T05`). Put the ID in the test name or docstring.
4. Implement until all tests pass.
5. Run `scripts/gate.sh N`. This runs lint and every test from stage 0 to N, so earlier stages are checked for regressions.
6. If Ollama is running, also run `scripts/gate.sh N --live`.
7. Update `docs/PROGRESS.md`: status, test counts, live results, anything deferred, and the human checks listed in the spec.
8. Stop. Do not start the next stage in the same run.

Rules while working:
- **Do not weaken or delete an acceptance test to make it pass.** If a spec looks wrong or impossible, stop and explain the problem.
- Do not add features that belong to a later stage or to `docs/FUTURE.md`.
- If a decision is missing from the spec, choose the simplest option that respects the hard rules, and record it under "Decisions made during build" in `docs/PROGRESS.md`.

## Commands

Python commands run from `backend/` (the uv project); web app commands run from `frontend/`.
Paths to Python code in these instructions and in `docs/` (`core/...`, `tests/...`,
`scripts/...`, `evals/...`) are relative to `backend/`; `web/` in older docs is now `frontend/`.

```bash
cd backend
uv sync --all-extras                     # install Python dependencies (extras: optimize, training, mcp, openvino)
uv run pytest -m "not live and not needs_lo"   # fast tests, no Ollama, no LibreOffice
uv run pytest -m needs_lo                # tests that need LibreOffice
uv run pytest -m live                    # tests that need Ollama and the model
uv run ruff check . && uv run ruff format --check .
scripts/gate.sh N                        # stage gate (lint + stages 0..N, not live)
scripts/gate.sh N --live                 # stage gate including live tests
uv run groundcv --help                  # CLI
cd ../frontend && npm test && npm run build   # web app
```

The same without installing anything but Docker (service `dev`; starts in `backend/`, any system):

```bash
docker compose build dev                       # again after a change in uv.lock or package-lock.json
docker compose up dev                          # page with live reload on http://127.0.0.1:5173, own data volume
docker compose run --rm dev pytest -m "not live and not needs_lo"   # any command from the list above
docker compose run --rm -w /work/groundcv/frontend dev npm test
```

## Test levels and markers

| Marker | Needs | When it runs |
|---|---|---|
| (none) | Nothing | Always. Uses `FakeLLM` for any LLM call |
| `needs_lo` | LibreOffice | Gate runs them if LibreOffice is found (`core/programs.py`), otherwise reports them as skipped |
| `needs_training`, `needs_mcp` | The `training` or `mcp` extra installed | Gate runs them if the extra is installed; the Linux CI job has both |
| `live` | Ollama running with the configured model | Only with `--live` |
| `needs_models` | ONNX reranker and NLI models downloaded | Gate runs them if the model files exist; CI downloads them |

- All LLM calls go through `core/llm.py`. Tests replace it with `FakeLLM` from `tests/conftest.py`, which returns queued responses per prompt name and records every call so tests can assert on prompts and call counts.
- Fixture CVs are generated at test time by a session-scoped fixture into `backend/tests/fixtures/generated/` (gitignored) using `backend/tests/fixtures/build_fixtures.py`. Never commit hand-made binary fixtures.
- CLI tests inject FakeLLM with `GROUNDCV_LLM=fake:<script.yaml>`, honoured only when `GROUNDCV_TESTING=1`.
- Record and replay: the LLM client can record responses (keyed by prompt name, fixed-prompt hash, variables hash) on synthetic data and replay them in CI (R33).
- Evaluation data for live tests lives in `tests/eval/` (synthetic, committed) and `private/eval/` (real, gitignored).

## Repository layout

```
groundcv/
  backend/             the Python project: run uv and scripts/ from here
    pyproject.toml, uv.lock
    core/
      config.py          settings with env overrides
      budget.py          token estimates and chunking to fit num_ctx
      logging.py         logging setup with content redaction
      naming.py          output file names
      llm.py             Ollama client: chat with JSON schema, embeddings, retries
      aio.py             run independent model calls at the same time (Stage 11)
      schemas.py         Pydantic models: Fact, FactBank, Requirement, Match, ScoreResult,
                         Answer, ProposedAddition, EditOp, Region
      prompts/           one .md file per prompt
      docx_package.py    open, read and write DOCX parts, byte-identical for untouched parts
      ingest/            safe_unzip, safe_xml, tracked_changes, comments, merge_runs,
                         region_map, tables, pdf and pdf_read (PDF CV to a Word copy, Stage 19)
      extract.py         CV -> fact bank
      jd.py, jd_lines.py JD sanitising and parsing; tracing requirements to their lines (Stage 13)
      qualities.py, skill_kinds.*, skill_signs.*   fair matching of described skills (Stage 13)
      synonyms.yaml, synonyms.py
      retrieval/         bm25, dense (embeddings), fusion (RRF), rerank (ONNX)
      models/            ONNX model loading from ~/.groundcv/models, offline only
      match.py, score.py
      tools.py           tool registry: schemas, preconditions, run
      gaps.py            gap list, bulk answer parsing, follow-ups, conflicts, corrections
      questions.py       reading a reply against the question that is open
      placement.py, additions.py
      build.py, plan_edits.py, rewrite.py, verify.py
      my_data.py         the "My data" screen (Stage 12)
      writer/            apply_edits, textbox, shapes (Stage 18), validate
      render.py          LibreOffice, page count, page images, visual diff
      fonts.py
      programs.py        finds LibreOffice
      files.py           locks and deleting stored files
      letters.py         cover letter and email
      store/             profile.py (SQLite), history.py (saved chats), session.py, cleanup.py
      cli.py
    conversation/        engine, states, router, context, reply, wording, rules, agent (Stage 10)
    api/                 FastAPI app (serves ../frontend/dist)
    mcp_server/          MCP stdio server (Stage 10, optional extra)
    evals/               metrics, runners, baseline.json, baseline_nontech.json, accept.py
    optimize/            DSPy prompt tuning (Stage 8, optional extra)
    training/            helper-model distillation (Stage 9, optional extra; out/ gitignored)
    scripts/             gate.sh, bench_models.py, download_models.py, check_licenses.py, ...
    tests/
      conftest.py        FakeLLM, markers, helpers
      fixtures/          build_fixtures.py and generated files
      eval/              synthetic JDs and labels (nontech/ for the non-tech set)
      eval/grounding/    synthetic grounding pairs
      eval/conversations/  whole made-up chats: dev.yaml, and held.yaml (never tune on it)
      eval/replay/       recorded LLM outputs on synthetic data for CI
      stage0/ ... stage19/
  frontend/            React + Vite + TypeScript web app (built into frontend/dist)
  docs/                public: ARCHITECTURE, SETUP, PERFORMANCE, PROMPT-OPTIMIZATION, FINETUNE;
                       on the owner's PC only (gitignored): PLAN, DECISIONS, PROGRESS, FUTURE, TASKS, stages/
  private/             real files, gitignored, never read into context
  Dockerfile, compose.yaml, compose.desktop.yaml, .dockerignore   how users run it (Stage 17), checked by backend/scripts/docker_smoke.sh;
                       service `dev` is the development container, checked by backend/scripts/dev_smoke.sh
```

## Conventions

- Async throughout (R43): httpx.AsyncClient, asyncio subprocess for LibreOffice, cancellation by task cancel, CLI via `asyncio.run`.
- Python 3.12+, managed with uv. Type hints everywhere. Pydantic v2 for all data crossing module boundaries.
- Ruff for lint and format. No `print` in library code; use `logging`.
- Prompts live in `core/prompts/*.md`, loaded by name. Each prompt states its JSON schema and its rules.
- LLM settings: temperature 0 to 0.2 for extraction, routing, answer parsing and verification. 0.4 to 0.6 for rewriting, cover letters and emails. `num_ctx` 4096, `num_thread` not sent by default, so Ollama chooses (configurable). JSON calls pass the schema in Ollama's `format` field with thinking turned off.
- Config via environment variables: `GROUNDCV_MODEL`, `GROUNDCV_EMBED_MODEL`, `OLLAMA_HOST` (default `http://127.0.0.1:11434`), `GROUNDCV_HOME` (default `~/.groundcv`).
- Prompt layout for prefix caching: fixed parts first (rules, instructions, schema, examples), variable parts last. No timestamps or IDs in the fixed part.
- ONNX models: pinned revision and SHA-256 in `core/models/registry.yaml`; loaded from `GROUNDCV_HOME/models`; `HF_HUB_OFFLINE=1` at run time.
- XML work uses lxml with `resolve_entities=False`, `no_network=True`, `huge_tree=False`.
- User-facing text never mentions internal terms: fact bank, router, edit list, embedding, JSON, pipeline, state.
