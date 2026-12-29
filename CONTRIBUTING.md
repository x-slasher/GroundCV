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
scripts/gate.sh 17                              # lint + every stage's tests
cd ../frontend && npm ci && npm test && npm run build   # web app
```

CI runs these tests on Linux, on a Mac with an Apple chip and on Windows. Tests marked `needs_mac` or
`needs_windows` run only there and are skipped elsewhere; the installer tests for Windows also run
where PowerShell (`pwsh`) is installed. Look programs up through `core/programs.py`, never with a
fixed path, lock, replace and delete files through `core/files.py`, always name the encoding of a
text file,
and keep `install.sh` and `uninstall.sh` working in bash 3.2, the version that comes with macOS.

### Testing the container

`scripts/docker_smoke.sh` (Linux with Docker Engine, no Ollama needed) builds the image and checks it;
`--desktop` does the same with the file for Docker Desktop. It
uses its own port and data volume, so a GroundCV you already use in Docker keeps its data. A new file or
folder that the app needs at run time must be added to `.dockerignore`, which lists what may go in.

Do you have Docker Desktop on a Mac or Windows? Follow "Run with Docker" in the
[README](README.md#run-with-docker), tailor a CV, and tell us in an issue what was unclear or failed.

### Testing on a Mac or a Windows PC

[docs/TESTING-ON-MAC-AND-WINDOWS.md](docs/TESTING-ON-MAC-AND-WINDOWS.md) is a checklist with a form to
fill in. The GitHub check "Real install (Mac and Windows)" runs the same steps on GitHub's machines when
an installer changes: install, tailor a made-up CV in the running app (`backend/scripts/installed_check.py`),
start again, uninstall. It cannot show how the files look in Word, how fast a normal computer is, or that
Windows 11 itself behaves the same: its machine runs Windows Server, and its Mac uses a smaller model.

### Testing on a Mac

Mac support is experimental until someone has checked it on a real Mac (Apple chip, macOS 14 or
newer). If you have one, this helps most:

1. Follow "Install on a Mac" in the [README](README.md#install-on-a-mac) and note every step that was
   unclear or failed. `./install.sh --dry-run` shows the steps first without changing anything.
2. Tailor a CV and open the DOCX in Word or Pages and the PDF in Preview. Are the fonts, the sidebar
   and the page count right?
3. Restart the Mac. Is <http://127.0.0.1:8080> there again?
4. Note the seconds until the first score, your chip and your memory.
5. Run `./uninstall.sh`. Is anything left that it did not mention?

Open an issue with what went wrong, your macOS version (`sw_vers -productVersion`) and the message
you saw. Known problems are in [docs/SETUP.md](docs/SETUP.md#mac-problems-and-fixes). Never attach
your CV or a job post, and check screenshots for personal details.

To run the tests on a Mac, use `uv sync --extra optimize --extra mcp`, as CI does there; the
`training` extra is not tested on a Mac.

### Testing on Windows

The same five steps with `install.ps1` and `uninstall.ps1` ([README](README.md#install-on-windows)); for
step 3, sign out and in again. To run the tests there, in `backend`:

```powershell
$env:PYTHONUTF8 = "1"                              # only for the tests' own files
uv sync --extra optimize --extra mcp
uv run pytest -m "not live and not needs_lo"       # fast tests
uv run pytest -m needs_lo                          # needs LibreOffice
uv run pytest -m live --live                       # needs Ollama and the models; a few hours
```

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
