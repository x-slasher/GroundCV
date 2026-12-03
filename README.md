# GroundCV

GroundCV is a local chat assistant that tailors your DOCX CV to a job description. Paste a job
post and upload your CV: it scores the fit out of 10, lists what matches and what is missing,
asks about the gaps in plain language, shows every line it wants to add for your approval, and
returns the tailored CV as DOCX or PDF with your original design kept. It can also write a
cover letter and a job email.

It never invents experience: every line traces back to your CV or something you told it, and
job titles are never changed. Everything runs on your own computer through
[Ollama](https://ollama.com); nothing is sent anywhere else.

![GroundCV scoring a synthetic CV against a sample job post: a 6.4 out of 10 score ring, matched and missing items, and gap questions](docs/screenshot.png)

*Synthetic CV and job post; no real personal data.*

## Requirements

- Ubuntu or Debian (other systems are not supported in v1)
- About 12 GB of free disk space (models included)
- [Ollama](https://ollama.com) installed: `curl -fsSL https://ollama.com/install.sh | sh`

## Install

```bash
git clone https://github.com/x-slasher/groundcv.git
cd groundcv
./install.sh
```

The installer checks your system, installs LibreOffice and fonts with apt, asks before each
model download (showing its size), builds the web app and starts GroundCV at
<http://127.0.0.1:8080>. Run `./install.sh --dry-run` to see every step first. Details:
[docs/SETUP.md](docs/SETUP.md).

To update: `git pull`, then run `./install.sh` again.

## Use

Open <http://127.0.0.1:8080>, attach your CV (.docx) and paste a job post. Answer the gap
questions in your own words, several at once if you like ("10 yes, at Company B for order
events. 12 no"). Approve, edit or remove the proposed lines, and download the result.

Also available from a terminal, in the `backend/` folder: `uv run groundcv chat`,
`uv run groundcv analyze CV.docx JD.txt`.

### Change requests after delivery

Change requests in your own words ("make the Kafka line shorter",
"take out the line you added about Docker and keep it to one page") go to a small, capped
helper. It can only remove or reword a line it added, drop a bullet, keep or drop an extra
page, change the file format, fix a date or company, or note a new fact you describe (which
you approve before anything is added). It never changes job titles, never adds sections and
never approves anything for you. It is on by default because it measured better than the fixed
replies (0.79 against 0.37 on 30 test requests, with no rule broken). Set `GROUNDCV_AGENT=off`
to get a short fixed reply to such requests instead.

### Use from an MCP assistant

GroundCV can also serve its tools to an assistant that speaks the Model Context Protocol
(MCP), over stdio only (no network port). Install the optional extra and point your
assistant at the command:

```bash
cd backend
uv sync --extra mcp          # or answer yes to the MCP question in ./install.sh
uv run groundcv mcp          # the command your assistant starts (from backend/)
```

Tools: `analyze` (a job post and the path of your .docx CV; GroundCV copies the file and never
changes it), `record_answers`, `correct_fact`, `propose_additions`, `approve_additions`,
`revise_addition`, `build_cv`, `cover_letter`, `email`, `career`, `profile_view` and `forget`
(needs `confirm: true`). Deleting the whole profile is not available over MCP. The same
checks run as in the web app: every line is verified against your CV and answers, and the
layout checks run inside `build_cv`. The assistant is told to show you the proposed lines
and to approve only with your words; GroundCV cannot check who wrote an approval.

**Privacy:** whatever a tool returns (your score, matched and missing items, proposed lines,
letters and emails) is sent to the connected assistant. If that assistant runs in the cloud,
that information leaves your computer, and GroundCV cannot control what happens to it. Using
MCP is your choice; the web app and the terminal chat keep everything on your machine.

## Privacy: what is stored, where, and how to delete it

GroundCV makes no network calls at run time except to Ollama on your own machine
(127.0.0.1). There is no telemetry.

| What | Where | How long |
|---|---|---|
| Your profile: a copy of your CV, the facts read from it, your answers (including "no"), settings | `~/.groundcv/profile.db` and `~/.groundcv/profile/` | Until you delete it |
| Everything about a job: the job post, results, drafts, generated files | `~/.groundcv/sessions/` | Deleted after 24 hours of inactivity, or as soon as you paste a new job post |
| Logs | Your terminal or service log | IDs, counts and timings only; never CV or job text |
| Developer timing traces (only if you turn on `--trace` / `GROUNDCV_TRACE=1`; off by default) | `~/.groundcv/sessions/<id>/trace.jsonl` | Step names, counts and timings only; deleted with the job like everything above |

Your uploaded file is never modified; GroundCV works on a copy.

To delete your data: say "delete my profile" in the chat, or remove the folder:
`rm -rf ~/.groundcv`. `./uninstall.sh` removes the app and asks before deleting your profile.

## Limitations (v1)

- DOCX CVs only (a PDF gets a request for the DOCX); English job posts only.
- CVs exported from design tools (every line a positioned shape) get analysis only: score, gap
  questions, cover letter and email, but no tailored file.
- No new sections are ever created (not even a summary).
- On a typical 6-core laptop an analysis takes a few minutes; the first one is slowest.
- Answers to career questions keep only statements your profile supports, so they can be brief.

## Third-party components

All Python dependencies are MIT, BSD or Apache-2.0 licensed (checked by
`backend/scripts/check_licenses.py`); there are no LGPL Python dependencies. Developer timing traces
use `opentelemetry-api` and `opentelemetry-sdk` (Apache-2.0, local file output only). The
optional `openvino` extra (`openvino-genai`, Apache-2.0) is used only by the developer
benchmark `backend/scripts/bench_openvino.py`. The optional `optimize` extra (`dspy` and
`optuna`, MIT) is used only for developer prompt tuning in `backend/optimize/` and is never installed
by `install.sh`; it pulls in `orjson` (MPL-2.0 parts, used unmodified) and `regex`
(Apache-2.0 and CNRI-Python). The optional `training` extra (`torch`, CPU build, BSD;
`transformers`, `peft`, `trl`, `datasets`, Apache-2.0) is used only for developer
fine-tuning in `backend/training/` ([docs/FINETUNE.md](docs/FINETUNE.md)) and is never installed by
`install.sh`. LibreOffice, Poppler,
Ollama and the ONNX models run as separate programs or data files (see
[docs/SETUP.md](docs/SETUP.md)).

## Repository layout

- `backend/`: the Python project (app code in `core/`, `conversation/`, `api/`,
  `mcp_server/`; tests, evals, developer tools; `pyproject.toml` and `uv.lock`). Run `uv`
  commands from here.
- `frontend/`: the web app (React, Vite, TypeScript). The installer builds it into
  `frontend/dist/`, which the server serves.
- `docs/`: specification, decisions, progress and setup notes.
- `install.sh`, `uninstall.sh`: install and remove GroundCV.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT, see [LICENSE](LICENSE).
