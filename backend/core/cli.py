"""GroundCV command line."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import tempfile
from collections.abc import Callable, Iterator
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Annotated

import typer

from core import files
from core.app_context import build_app_context
from core.config import get_settings
from core.llm import LLMError, build_messages
from core.logging import setup_logging

app = typer.Typer(
    name="groundcv",
    help="Tailor a CV to a job description, locally and without invented facts.",
    no_args_is_help=True,
    add_completion=False,
)


@app.callback()
def main(
    trace: Annotated[
        bool,
        typer.Option(
            "--trace",
            help="developer mode: write step timings (no CV or job text) to the session folder",
        ),
    ] = False,
) -> None:
    setup_logging()
    if trace:
        os.environ["GROUNDCV_TRACE"] = "1"


trace_app = typer.Typer(
    help="Developer tracing: step timings without content.", no_args_is_help=True
)
app.add_typer(trace_app, name="trace")


@trace_app.command("report")
def trace_report(
    file: Annotated[
        Path | None,
        typer.Argument(dir_okay=False, help="trace file (default: the current session's)"),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="print the summary as JSON")] = False,
) -> None:
    """Count, total, median and p95 seconds per step, and tokens per prompt."""
    import json

    from core import tracing

    path = file or tracing.default_target()
    if not path.is_file():
        typer.echo(
            "No trace yet. Run with --trace (or GROUNDCV_TRACE=1), for example: "
            "groundcv --trace chat",
            err=True,
        )
        raise typer.Exit(1)
    summary = tracing.summarise(tracing.read_trace(path))
    typer.echo(json.dumps(summary, indent=1) if as_json else tracing.render_report(summary))


@app.command("version")
def show_version() -> None:
    """Show the installed GroundCV version."""
    try:
        typer.echo(version("groundcv"))
    except PackageNotFoundError:
        typer.echo("unknown")


@app.command("check")
def check() -> None:
    """Check that the language model answers (sends one short test request)."""

    async def run() -> bool:
        ctx = build_app_context()
        try:
            from pydantic import BaseModel

            class Ping(BaseModel):
                ok: bool
                word: str

            result = await ctx.llm.chat("ping", build_messages("ping", {"word": "ready"}), Ping)
            return isinstance(result, Ping) and result.ok
        except LLMError as exc:
            typer.echo(str(exc), err=True)
            return False
        finally:
            await ctx.aclose()

    ok = asyncio.run(run())
    typer.echo("The model is ready." if ok else "The model check failed.")
    raise typer.Exit(0 if ok else 1)


@app.command("inspect")
def inspect(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="DOCX file")],
    paragraphs: Annotated[
        bool, typer.Option("--paragraphs", help="list every paragraph (no text)")
    ] = False,
) -> None:
    """Debug: show how a CV is read (sections, region types, tables). Never prints CV text."""
    from collections import Counter

    from core.ingest.pipeline import ingest
    from core.ingest.safe_unzip import UnsafeDocument

    with tempfile.TemporaryDirectory(prefix="groundcv-inspect-") as tmp:
        try:
            result = ingest(path, Path(tmp))
        except UnsafeDocument as exc:
            typer.echo(f"Refused: {exc.reason}")
            raise typer.Exit(1) from None
        rmap = result.region_map
        typer.echo(f"Paragraphs: {len(rmap.regions)} ({len(rmap.non_empty())} with text)")
        typer.echo("Region types (paragraphs with text): " + ", ".join(
            f"{k} {v}" for k, v in rmap.counts().items()))  # fmt: skip
        typer.echo("Sections in order: " + ", ".join(rmap.sections()))
        per_section = Counter(r.section for r in rmap.non_empty())
        bullets = Counter(r.section for r in rmap.non_empty() if r.is_bullet)
        for section, count in per_section.items():
            typer.echo(
                f"  {section:<15} paragraphs {count:>3}, bullets {bullets.get(section, 0):>3}"
            )
        typer.echo(
            "Tables: "
            + (", ".join(f"{t.kind} {t.rows}x{t.columns}" for t in rmap.tables) or "none")
        )
        typer.echo(f"Text boxes: {rmap.textbox_count}")
        typer.echo(f"Hidden text ignored: {rmap.hidden_runs} runs, {rmap.hidden_chars} characters")
        typer.echo(f"Tracked changes accepted: {'yes' if result.had_tracked_changes else 'no'}")
        typer.echo(f"Comments removed: {'yes' if result.had_comments else 'no'}")
        typer.echo(
            f"Editable experience bullets: {result.editable_ratio:.0%}"
            + (" -> analysis only" if result.analysis_only else "")
        )
        if paragraphs:
            typer.echo("")
            for r in rmap.regions:
                flags = "".join(f for f, on in (("H", r.is_heading), ("B", r.is_bullet)) if on)
                typer.echo(
                    f"{r.address:<40} {r.region:<12} {r.section:<14} {flags:<2} "
                    f"{len(r.text):>4} chars  {r.style}"
                )


COUNT_CATEGORIES = ("years", "degree", "location", "language")


def parse_count_other(value: str) -> dict[str, bool]:
    """`all` or a comma-separated list of years, degree, location, language."""
    value = value.strip().lower()
    if not value:
        return {}
    if value == "all":
        return dict.fromkeys(COUNT_CATEGORIES, True)
    chosen = [v.strip() for v in value.split(",") if v.strip()]
    unknown = [v for v in chosen if v not in COUNT_CATEGORIES]
    if unknown:
        raise typer.BadParameter(
            f"unknown categories: {', '.join(unknown)}. Use all or {', '.join(COUNT_CATEGORIES)}."
        )
    return {c: c in chosen for c in COUNT_CATEGORIES}


async def _read_cv_file(cv: Path, folder: Path, name: str, avoid: tuple[Path, ...] = ()) -> Path:
    """The CV to work on: a Word file as it is, a PDF as a Word copy written to `folder` under a
    free name. Raises UnsafeDocument with the reason when the PDF can't be used."""
    from core.aio import in_thread
    from core.ingest import pdf as pdf_cv

    if not pdf_cv.is_pdf(cv):
        return cv
    typer.echo("Reading your PDF...", err=True)
    with tempfile.TemporaryDirectory(prefix="groundcv-pdf-") as tmp:
        made = await in_thread(pdf_cv.pdf_to_docx, cv, Path(tmp) / "copy.docx", get_settings())
        copy = files.keep_copy(made.docx, folder, name, avoid)
    hidden = f" I left out {made.hidden_chars} hidden characters." if made.hidden_chars else ""
    typer.echo(f"Working with a Word copy of your PDF.{hidden}", err=True)
    return copy


def _copy_is_right(copy: Path) -> bool:
    """Only the user's own yes lets the command go on with the Word copy of a PDF."""
    typer.echo(f"The Word copy: {copy}")
    typer.echo("Its layout is simpler than your PDF's. Open it and compare it with your PDF.")
    if typer.confirm("Is everything right?", default=False):
        return True
    typer.echo(
        "Stopped. Correct the Word copy, or use your own .docx, and run this again with that file.",
        err=True,
    )
    return False


@app.command("analyze")
def analyze_command(
    cv: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="CV (.docx or .pdf)")],
    jd: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="job post (.txt)")],
    count_other: Annotated[
        str,
        typer.Option(
            "--count-other",
            help="also count these in the score: all, or years,degree,location,language",
        ),
    ] = "",
    as_json: Annotated[bool, typer.Option("--json", help="print the results as JSON")] = False,
) -> None:
    """Score a CV against a job post and list matched, partial and missing items."""
    from core.analyze import analyze, check_message
    from core.ingest.safe_unzip import UnsafeDocument
    from core.results import render

    counts = parse_count_other(count_other)
    jd_text = jd.read_text(encoding="utf-8", errors="replace")

    async def run() -> int:
        ctx = build_app_context()
        try:
            with tempfile.TemporaryDirectory(prefix="groundcv-analyze-") as tmp:
                source = await _read_cv_file(cv, Path(tmp) / "copy", f"{cv.stem}.docx")
                typer.echo("Reading your CV and the job post...", err=True)
                result = await analyze(
                    source, jd_text, ctx.llm, work_dir=Path(tmp), settings=ctx.settings,
                    count_other=counts,
                )  # fmt: skip
        except UnsafeDocument as exc:
            typer.echo(f"Refused: {exc.reason}", err=True)
            return 1
        except LLMError as exc:
            typer.echo(str(exc), err=True)
            return 1
        finally:
            await ctx.aclose()
        if not result.ok or result.view is None:
            typer.echo(check_message(result.check), err=True)
            return 1
        if as_json:
            typer.echo(result.view.model_dump_json(indent=1))
        else:
            typer.echo(render(result.view))
        return 0

    raise typer.Exit(asyncio.run(run()))


DONE_WORDS = {"", "done", "go ahead", "that's enough", "thats enough", "enough"}


@app.command("gaps")
def gaps_command(
    cv: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="CV (.docx or .pdf)")],
    jd: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="job post (.txt)")],
    keep_profile: Annotated[
        bool, typer.Option("--keep-profile", help="use and update your real profile")
    ] = False,
) -> None:
    """Debug: a gap session in the terminal (temporary profile unless --keep-profile).

    Type answers in your own words. Start a line with "correct:" for a correction. An empty
    line or "done" moves on to the proposed lines.
    """
    from core.ingest.safe_unzip import UnsafeDocument
    from core.results import render
    from core.store.profile import Profile
    from core.store.session import MemorySessionStore
    from core.tools import PreconditionFailed, ToolContext, call_tool

    jd_text = jd.read_text(encoding="utf-8", errors="replace")

    async def run(home: Path | None) -> int:
        app_ctx = build_app_context()
        profile = Profile(app_ctx.settings, home=home)
        ctx = ToolContext(app_ctx.llm, app_ctx.settings, profile, MemorySessionStore())
        try:
            # With the real profile the copy goes to the app's own folder, not next to the PDF.
            kept = app_ctx.settings.home_dir / "sessions" / "default" / "uploads"
            source = await _read_cv_file(cv, home / "copy" if home else kept, f"{cv.stem}.docx")
            if keep_profile and source != cv and not _copy_is_right(source):
                return 1
            typer.echo("Reading your CV and the job post...")
            out = await call_tool("analyze", ctx, {"jd_text": jd_text, "cv_path": str(source)})
            if not out.ok or out.view is None:
                typer.echo(out.message)
                return 1
            typer.echo(render(out.view))
            for line in out.not_in_profile:
                typer.echo(line)
            for question in out.questions:
                typer.echo(question)
            while True:
                message = typer.prompt(">", default="", show_default=False).strip()
                if message.lower() in DONE_WORDS:
                    break
                if message.lower().startswith("correct:"):
                    fixed = await call_tool("correct_fact", ctx, {"message": message[8:].strip()})
                    typer.echo(fixed.declined or fixed.changed or "I didn't see a correction.")
                    continue
                got = await call_tool("record_answers", ctx, {"message": message})
                for line in (*got.conflicts, got.clarification, got.followup):
                    if line:
                        typer.echo(line)
                typer.echo(f"Score is now {got.score}/10.")
            proposal = await call_tool("propose_additions", ctx)
            if not proposal.items:
                typer.echo("Nothing to add.")
                return 0
            typer.echo("Here's what I'll add:")
            for item in proposal.items:
                typer.echo(f"  {item.number}. {item.location}: {item.text}")
            for line in (*proposal.dropped, *proposal.ask_where):
                typer.echo(line)
            while True:
                message = typer.prompt("approve, change N to ..., remove N").strip()
                result = await call_tool("approve_additions", ctx, {"message": message})
                for line in result.problems:
                    typer.echo(line)
                if result.approved:
                    typer.echo("Approved:")
                    for item in result.approved:
                        typer.echo(f"  {item.location}: {item.text}")
                    typer.echo(f"Score: {result.score}/10")
                    return 0
                for item in result.items:
                    typer.echo(f"  {item.number}. {item.location}: {item.text}")
        except UnsafeDocument as exc:
            typer.echo(f"Refused: {exc.reason}", err=True)
            return 1
        except (LLMError, PreconditionFailed) as exc:
            typer.echo(getattr(exc, "reason", str(exc)), err=True)
            return 1
        finally:
            profile.close()
            await app_ctx.aclose()

    if keep_profile:
        raise typer.Exit(asyncio.run(run(None)))
    with tempfile.TemporaryDirectory(prefix="groundcv-gaps-") as tmp:
        code = asyncio.run(run(Path(tmp)))
    raise typer.Exit(code)


@app.command("tailor")
def tailor_command(
    cv: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="CV (.docx or .pdf)")],
    jd: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="job post (.txt)")],
    out: Annotated[Path, typer.Option("--out", help="where to write the tailored .docx")],
    answers: Annotated[
        Path | None, typer.Option("--answers", exists=True, help="answers.yaml (see below)")
    ] = None,
    pdf: Annotated[bool, typer.Option("--pdf", help="also write a PDF next to it")] = False,
) -> None:
    """Testing: tailor a CV without the conversation (temporary profile, every line approved).

    answers.yaml: a list of {requirement, status (yes/no), kind, where, what, scale, level}.
    """
    import shutil

    import yaml

    from core.ingest.safe_unzip import UnsafeDocument
    from core.keys import skill_key
    from core.schemas import Answer
    from core.store.private import NOT_PRIVATE, is_private, private_dir
    from core.store.profile import Profile
    from core.store.session import MemorySessionStore
    from core.tools import PreconditionFailed, ToolContext, call_tool, rescore

    written = [out, out.with_suffix(".pdf")] if pdf else [out]
    if any(files.same_file(o, given) for o in written for given in (cv, jd, answers) if given):
        typer.echo("--out would overwrite one of your own files. Choose another name.", err=True)
        raise typer.Exit(1)
    scripted = yaml.safe_load(answers.read_text(encoding="utf-8")) if answers else []
    jd_text = jd.read_text(encoding="utf-8", errors="replace")

    async def run(home: Path) -> int:
        app_ctx = build_app_context()
        private_dir(app_ctx.settings.home_dir)  # the build writes there, not in `home`
        if not is_private(app_ctx.settings.home_dir):
            typer.echo(NOT_PRIVATE, err=True)
        profile = Profile(app_ctx.settings, home=home)
        ctx = ToolContext(app_ctx.llm, app_ctx.settings, profile, MemorySessionStore())
        try:
            source = await _read_cv_file(cv, out.parent, f"{cv.stem}_word_copy.docx", (out,))
            if source != cv and not _copy_is_right(source):
                return 1
            first = await call_tool("analyze", ctx, {"jd_text": jd_text, "cv_path": str(source)})
            if not first.ok:
                typer.echo(first.message, err=True)
                return 1
            state = ctx.sessions.get()
            state.cv_path = str(source)
            for item in scripted or []:
                answer = Answer(
                    key=skill_key(str(item["requirement"])),
                    requirement_text=str(item["requirement"]),
                    **{k: v for k, v in item.items() if k != "requirement"},
                )
                state.answers.append(answer)
                profile.save_answer(answer)
            rescore(ctx, state)
            proposal = await call_tool("propose_additions", ctx)
            if proposal.items:
                await call_tool("approve_additions", ctx, {"message": "approve"})
            built = await call_tool("build_cv", ctx, {"format": "both" if pdf else "docx"})
            for note in built.notes:
                typer.echo(note)
            if built.status != "ok" or not built.docx:
                typer.echo(f"No file written ({built.status}).", err=True)
                return 1
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(built.docx, out)
            if pdf and built.pdf:
                shutil.copyfile(built.pdf, out.with_suffix(".pdf"))
            typer.echo(f"Wrote {out}. Changes: {built.changes or 'none'}. Pages: {built.pages}.")
            return 0
        except UnsafeDocument as exc:
            typer.echo(f"Refused: {exc.reason}", err=True)
            return 1
        except (LLMError, PreconditionFailed) as exc:
            typer.echo(getattr(exc, "reason", str(exc)), err=True)
            return 1
        finally:
            profile.close()
            await app_ctx.aclose()

    with tempfile.TemporaryDirectory(prefix="groundcv-tailor-") as tmp:
        code = asyncio.run(run(Path(tmp)))
    raise typer.Exit(code)


def _typed_path(text: str) -> str:
    """The path after /upload; terminals put a dropped path in quotes."""
    return text.strip().strip("'\"")


@app.command("chat")
def chat_command() -> None:
    """Chat with GroundCV in the terminal. /upload PATH attaches a file, /quit leaves.

    Quick replies are shown as [1] Approve [2] Edit; type the number to pick one. Ctrl+C stops
    the running step.
    """
    from conversation.engine import Engine
    from core.store.cleanup import cleanup_loop
    from core.store.history import ChatHistory
    from core.store.profile import Profile
    from core.store.session import FileSessionStore
    from core.tools import ToolContext

    async def run() -> None:
        app_ctx = build_app_context()
        settings = app_ctx.settings
        cleaner = asyncio.create_task(cleanup_loop(settings))  # at startup, then every 30 min
        profile = Profile(settings)
        engine = Engine(
            ToolContext(
                app_ctx.llm,
                settings,
                profile,
                FileSessionStore(settings.home_dir / "sessions"),
                history=ChatHistory(settings),
            )
        )
        options: list[str] = []
        typer.echo(
            "GroundCV. Upload your CV with /upload PATH and paste a job post. /quit to leave."
        )
        try:
            while True:
                try:
                    line = await asyncio.to_thread(input, "> ")
                except EOFError:
                    break
                line = line.strip()
                if line in ("/quit", "/exit"):
                    break
                attachments: list[str] = []
                if line.startswith("/upload "):
                    attachments = [_typed_path(line[8:])]
                    line = ""
                elif line.isdigit() and 1 <= int(line) <= len(options):
                    line = options[int(line) - 1]
                if not line and not attachments:
                    continue
                options = []
                with _ctrl_c_stops(lambda: engine.stop("default")):
                    async for event in engine.handle("default", line, attachments):
                        if event.type == "progress":
                            typer.echo(f"... {event.text}")
                        elif event.type == "reply":
                            typer.echo(event.text)
                        elif event.type == "quick_replies":
                            options = event.options
                            typer.echo("  ".join(f"[{i}] {o}" for i, o in enumerate(options, 1)))
                        elif event.type in ("file", "preview"):
                            typer.echo(
                                f"{'File' if event.type == 'file' else 'Preview'}: {event.path}"
                            )
        finally:
            cleaner.cancel()
            profile.close()
            await app_ctx.aclose()

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        typer.echo("")


@contextlib.contextmanager
def _ctrl_c_stops(stop: Callable[[], object]) -> Iterator[None]:
    """Ctrl+C stops the running step and keeps the chat open; at the prompt it still exits."""
    loop = asyncio.get_running_loop()
    before = signal.getsignal(signal.SIGINT)
    try:
        loop.add_signal_handler(signal.SIGINT, stop)
    except ValueError:  # not the main thread
        yield
        return
    try:
        yield
    finally:
        loop.remove_signal_handler(signal.SIGINT)
        signal.signal(signal.SIGINT, before)


MCP_HINT = (
    "The MCP server needs the optional mcp extra. Install it with `uv sync --extra mcp` "
    "(or `pip install 'groundcv[mcp]'`), then run `groundcv mcp` again."
)


@app.command("mcp")
def mcp_command() -> None:
    """Serve GroundCV's tools to an MCP assistant over stdio (needs the mcp extra).

    Whatever a tool returns (score, matched and missing items, proposed lines, letters) goes to
    the connected assistant. If that assistant runs in the cloud, it leaves this computer.
    """
    import importlib.util
    import sys

    if importlib.util.find_spec("mcp") is None:
        sys.stderr.write(MCP_HINT + "\n")
        raise typer.Exit(1)
    from mcp_server.server import serve

    asyncio.run(serve())


@app.command("serve")
def serve_command() -> None:
    """Start the web app on http://127.0.0.1:8080 (this machine only)."""
    import uvicorn

    from api.app import create_app

    settings = get_settings()
    typer.echo(f"GroundCV is running at http://{settings.api_host}:{settings.api_port}")
    uvicorn.run(
        create_app(settings), host=settings.api_host, port=settings.api_port, log_level="warning"
    )


if __name__ == "__main__":
    app()
