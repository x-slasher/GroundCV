# Contributing

Thanks for helping. A few rules keep GroundCV safe and honest.

## Ground rules

- Never commit real personal data. Test CVs and job posts must be synthetic; real files go in
  `private/` (gitignored). Use reserved values (`example.com`, `+44 7700 900xxx`).
- No invented facts: every line GroundCV writes must trace to the CV or to the user's answer.
- Local only: no network calls at run time except Ollama on 127.0.0.1. No telemetry.
- MIT-compatible dependencies only. No GPL or AGPL Python libraries.
- Code decides, the model writes: scoring, edits and verification stay in code.

The working agreement for building with Claude Code is in `CLAUDE.md`.

New to the code? Start with [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how the parts fit
together, with diagrams.

## Development

The Python project (app code, tests, evals and developer tools) is in `backend/`; every `uv`
and `scripts/` command and every Python path below is relative to it. The web app is in
`frontend/`.

```bash
cd backend
uv sync --all-extras                            # or only the ones you need: optimize, training, mcp, openvino
uv run pytest -m "not live and not needs_lo"   # fast tests, no Ollama, no LibreOffice
uv run pytest -m needs_lo                       # needs LibreOffice
uv run pytest -m live --live                    # needs Ollama and the models
uv run ruff check . && uv run ruff format --check .
scripts/gate.sh 18                              # lint + every stage's tests
cd ../frontend && npm ci && npm test && npm run build   # web app
```

GroundCV runs in Docker only, so the code and these tests are for Linux (on Windows, use WSL). CI runs
them there, and builds and checks the image on Intel/AMD and on ARM. Lock and delete stored files through
`core/files.py`, and always name the encoding of a text file.

### Testing the container

`scripts/docker_smoke.sh` (Linux with Docker Engine, no Ollama needed) builds the image and checks it;
`--desktop` does the same with the file for Docker Desktop. It
uses its own port and data volume, so a GroundCV you already use in Docker keeps its data. A new file or
folder that the app needs at run time must be added to `.dockerignore`, which lists what may go in.

Do you have Docker Desktop on a Mac or Windows? Follow "Run with Docker" in the
[README](README.md#run-with-docker), tailor a CV, and tell us in an issue what was unclear or failed, with your
system, memory and the seconds until the first score. Look at the DOCX in Word and at the PDF: are the fonts,
the sidebar and the page count right? Never attach your CV or a job post, and check screenshots for personal
details.

`uv run python scripts/installed_check.py --out FOLDER` tailors a made-up CV through a running GroundCV with
Ollama and checks both files. It replaces the CV stored there, so do not run it against one in use.

Performance work (Stage 7): `uv run groundcv --trace chat` (or `GROUNDCV_TRACE=1`) writes
step timings, never content, to the session folder; `uv run groundcv trace report` summarises
them. `scripts/quant_study.py` compares model quantizations and writes `docs/PERFORMANCE.md`;
`scripts/bench_openvino.py` (needs `uv sync --extra openvino`) benchmarks OpenVINO against
Ollama. Both download models only after asking.

Prompt tuning (Stage 8, needs the `optimize` extra): `uv run python -m optimize.run --prompt
route` tunes a prompt with DSPy against the train and dev splits of `tests/eval/routing/` or
`tests/eval/answers/`, using only the local Ollama (it shows the call estimate and asks first).
`uv run python -m optimize.evaluate --prompt route [--adopt]` compares the result with the
current prompt on the held-out test split and records the decision in
`docs/PROMPT-OPTIMIZATION.md`. A tuned prompt is adopted only if it clearly wins there and the
live gate still passes.

Fine-tuning (Stage 9, needs the `training` extra): see [docs/FINETUNE.md](docs/FINETUNE.md).
`python -m training.generate` writes the synthetic inputs; `training.teach`, `training.review`,
`training.dataset`, `training.train`, `training.export` and `training.evaluate` take them to an
adopted (or rejected) model. Teaching and training run on a rented GPU with synthetic data
only; the tuned model is adopted only if it clearly wins on held-out data and the live gate
passes with it. Without the extra, the one training test (`needs_training`) is skipped.

Real CVs (owner only, hard rule 7): `uv run python scripts/private_report.py [--patterns]`
reads every `.docx` and `.pdf` under `private/` and writes `private/cv_report.json` with counts
and fixed labels only (no CV text). A layout that breaks there becomes a synthetic fixture with
the same structure in `tests/fixtures/build_fixtures.py`, then a failing test, then a fix.

Adding an AI component? Measure it first: run the evals before and after (`evals/`), and
record both numbers. Changing the eval baseline needs a reason:
`uv run python -m evals.accept --reason "..."`.

## Pull requests

- Tests first: a new behaviour comes with a test.
- Keep the user-facing text plain; never mention internal terms.
- Describe what you measured if the change affects matching, wording or verification.
