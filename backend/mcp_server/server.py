"""MCP server over stdio (Stage 10 Part B): GroundCV's tools for MCP-capable assistants.

Every MCP tool calls `core.tools.call_tool` on the same registry the web app uses, so the
preconditions, the verifier and the render checks run inside the tools (hard rule 12). The
server opens no socket; its only network calls are the model calls in `core/llm.py` to Ollama
on 127.0.0.1 (hard rule 5). stdout carries only MCP messages; logs go to stderr, ids and counts
only (hard rule 6). It attaches to the one active session per install that the web app and the
terminal chat use, and takes the same busy lock for each call (R41). The MCP client is its own
agent, so `conversation/agent.py` is not used here.

Needs the optional extra: `uv sync --extra mcp` (or `pip install 'groundcv[mcp]'`).
"""

from __future__ import annotations

import logging
import os
import shutil
import stat
from collections.abc import Sequence
from pathlib import Path
from typing import IO, Any, Literal

import mcp_types as types
from mcp.server import Server
from pydantic import BaseModel, ValidationError

from core.budget import ContextTooLarge
from core.files import same_file
from core.ingest.pdf import is_pdf
from core.llm import LLMError
from core.store.session import StillOpen, lock_session, unlock_session
from core.tools import REGISTRY, AnalyzeOutput, PreconditionFailed, ToolContext, call_tool

log = logging.getLogger(__name__)

SESSION = "default"  # the one active session per install, shared with web and CLI (R41)
BUSY_REPLY = "I'm still working on the last step."
EXPOSED: tuple[str, ...] = (
    "analyze",
    "record_answers",
    "correct_fact",
    "propose_additions",
    "approve_additions",
    "revise_addition",
    "build_cv",
    "cover_letter",
    "email",
    "career",
    "profile_view",
    "forget",
)
APPROVAL_NOTE = (
    " Always show every proposed line to the user first, and call approve_additions only with "
    'the user\'s own approval words (for example "approve", "remove 2", "change 1 to ...").'
)
EXTRA_DESCRIPTION = {
    "analyze": " `cv_path` is a .docx or PDF file on this computer; GroundCV works on a copy and "
    "never changes the original. Without it, the CV stored in the profile is used. A PDF is not "
    "scored at once: the result gives the path of a Word copy. Ask the user to compare it with "
    "the PDF, and call analyze with that path only after the user says it is right.",
    "record_answers": " Pass the user's own words; never add facts they did not state.",
    "propose_additions": APPROVAL_NOTE,
    "approve_additions": APPROVAL_NOTE,
    "build_cv": " Returns file paths on this computer, never file contents.",
    "forget": " Requires confirm: true, after the user has confirmed.",
}
INSTRUCTIONS = (
    "GroundCV tailors a CV (.docx, or a PDF through a Word copy that the user checks first) to a "
    "job post using only facts from the CV and the user's own answers. Typical order: analyze, "
    "record_answers, propose_additions, show the lines to the user, approve_additions with the "
    "user's words, build_cv. Never invent facts for the user."
)


class ForgetConfirmed(BaseModel):
    """`forget` over MCP: the skill and an explicit confirmation."""

    skill: str
    confirm: Literal[True]


def input_model(name: str) -> type[BaseModel]:
    return ForgetConfirmed if name == "forget" else REGISTRY[name].input_model


def tool_list() -> list[types.Tool]:
    return [
        types.Tool(
            name=name,
            description=REGISTRY[name].description + EXTRA_DESCRIPTION.get(name, ""),
            input_schema=input_model(name).model_json_schema(),
            output_schema=REGISTRY[name].output_model.model_json_schema(),
        )
        for name in EXPOSED
    ]


# ---------------------------------------------------------------------------
# Files (hard rule 4)


class FileRefused(Exception):
    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


def copy_cv(path: str, ctx: ToolContext) -> str:
    """Copy an uploaded CV into the session folder and return the copy's path. Only an
    existing regular .docx or .pdf file under `max_upload_mb` with no symlink in its path is
    accepted; the original is only ever opened for reading."""
    given = Path(os.path.abspath(os.path.expanduser(path)))
    if given.suffix.lower() != ".docx" and not is_pdf(given):
        raise FileRefused("Please give the path of a .docx or .pdf file.")
    try:
        info = os.lstat(given)
        real = given.resolve(strict=True)
    except (OSError, RuntimeError):
        raise FileRefused("I can't find that file.") from None
    if stat.S_ISLNK(info.st_mode) or real != given:
        raise FileRefused("Please give the file's real path, not a link to it.")
    if not stat.S_ISREG(info.st_mode):
        raise FileRefused("That path is not a regular file.")
    if info.st_size > ctx.settings.max_upload_mb * 1024 * 1024:
        raise FileRefused(f"That file is too large ({ctx.settings.max_upload_mb} MB at most).")
    folder = ctx.settings.home_dir / "sessions" / SESSION / "uploads"
    folder.mkdir(parents=True, exist_ok=True)
    copy = folder / given.name
    if not same_file(real, copy):  # the Word copy of a PDF is there already
        shutil.copyfile(real, copy)
    return str(copy)


async def word_copy(pdf: str, ctx: ToolContext) -> AnalyzeOutput:
    """A PDF is not analysed: the user checks its Word copy first (Stage 19)."""
    made: Any = await call_tool("read_pdf", ctx, {"path": pdf}, SESSION)
    path = Path(made.docx).resolve()  # noqa: ASYNC240  (a path with a link in it is refused)
    left_out = f" {made.hidden_chars} characters nobody can see were left out."
    return AnalyzeOutput(
        ok=False,
        status="check_copy",
        message="Nothing is scored yet. GroundCV made a Word copy of the PDF, with a simpler "
        f"layout:\n{path}\n"
        + (left_out.strip() + " " if made.hidden_chars else "")
        + "Ask the user to open it and compare it with the PDF. Only when the user says that it "
        "is right, call analyze again with that path as cv_path. If it is not, the user can "
        "correct it in Word first, or give the path of their own .docx, which works best.",
    )


# ---------------------------------------------------------------------------
# Results


def _lines(items: Sequence[Any]) -> list[str]:
    return [
        f'{i.number}. {i.location}: "{i.old_text}" to "{i.text}"'
        if i.kind == "correction"
        else f'{i.number}. {i.location}: "{i.text}"'
        for i in items
    ]


def summary(name: str, out: Any) -> str:
    """A short plain-text summary next to the structured result."""
    if name == "analyze":
        return out.text if out.ok else out.message
    if name == "record_answers":
        parts = [f"Saved {len(out.saved)} answer(s)."] + out.conflicts
        parts += [p for p in (out.followup, out.clarification) if p]
        if out.remaining:
            parts.append(f"Still open: {', '.join(map(str, out.remaining))}.")
        return " ".join(parts)
    if name == "correct_fact":
        if out.changed:
            return f"Updated: {out.changed}."
        return "Job titles never change." if out.declined else "No correction found."
    if name == "propose_additions":
        if not out.items:
            return " ".join(out.dropped + out.ask_where) or "Nothing new to add."
        lines = ["Proposed lines (show them to the user for approval):", *_lines(out.items)]
        return "\n".join(lines + out.dropped + out.ask_where)
    if name == "approve_additions":
        if out.problems:
            return " ".join(out.problems)
        return f"Approved {len(out.approved)} line(s)." if out.approved else "Updated the list."
    if name == "revise_addition":
        return f'Line {out.number} now reads "{out.new}".' if out.ok else out.reason
    if name == "build_cv":
        made = [p for p in (out.docx, out.pdf) if p]
        text = f"Status: {out.status}. Pages: {out.pages}."
        if made:
            text += " Files: " + ", ".join(made) + "."
        return " ".join([text, *out.notes, *out.options])
    if name in ("cover_letter", "email"):
        if not out.ok:
            return out.question
        return out.text + (f"\nFile: {out.file}" if out.file else "")
    if name == "career":
        return out.text
    if name == "profile_view":
        return out.summary
    if name == "forget":
        return f"Forgot {out.key}." if out.forgotten else f"Nothing was stored about {out.key}."
    return "Done."  # pragma: no cover


def _busy_lock(ctx: ToolContext) -> IO[bytes] | None:
    """The session's busy lock, shared with the engine (conversation/engine.py); None when a
    step is running elsewhere."""
    return lock_session(ctx.settings.home_dir / "sessions" / SESSION)


def _error(text: str) -> types.CallToolResult:
    return types.CallToolResult(content=[types.TextContent(type="text", text=text)], is_error=True)


async def run_tool(ctx: ToolContext, name: str, arguments: dict[str, Any]) -> types.CallToolResult:
    """One MCP tool call through the registry. Rule failures become tool errors whose text is
    the plain-words reason."""
    if name not in EXPOSED:
        return _error(f"Unknown tool: {name}.")
    try:
        data = input_model(name).model_validate(arguments)
    except ValidationError as exc:
        fields = sorted({".".join(map(str, e["loc"])) or "input" for e in exc.errors()})
        return _error(f"Invalid arguments for {name}: {', '.join(fields)}.")
    payload = data.model_dump()
    if name == "forget":
        payload.pop("confirm")
    lock = _busy_lock(ctx)
    if lock is None:  # a web or terminal step is running (R41)
        return _error(BUSY_REPLY)
    try:
        if name == "analyze" and payload.get("cv_path"):
            payload["cv_path"] = copy_cv(payload["cv_path"], ctx)
        if name == "analyze" and is_pdf(Path(payload.get("cv_path") or "")):
            out: BaseModel = await word_copy(payload["cv_path"], ctx)
        else:
            out = await call_tool(name, ctx, payload, SESSION)
    except (PreconditionFailed, FileRefused) as exc:
        log.info("mcp tool refused name=%s", name)
        return _error(exc.reason)
    except StillOpen as exc:
        return _error(str(exc))
    except ContextTooLarge:
        log.info("mcp tool input too long name=%s", name)
        return _error("That text is too long for me to read in one go. Could you send it in parts?")
    except LLMError as exc:
        log.info("mcp tool model failure name=%s kind=%s", name, type(exc).__name__)
        return _error("The language model did not answer. Is Ollama running? Try again.")
    except Exception as exc:  # R45: never crash the server; no message, it may hold CV text
        log.error("mcp tool failed name=%s kind=%s", name, type(exc).__name__)
        return _error("Something went wrong on GroundCV's side. Your work is saved.")
    finally:
        unlock_session(lock)
    log.info("mcp tool ok name=%s", name)
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=summary(name, out))],
        structured_content=out.model_dump(mode="json"),
    )


def build_server(ctx: ToolContext) -> Server:
    async def on_list_tools(_req: Any, _params: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=tool_list())

    async def on_call_tool(_req: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        return await run_tool(ctx, params.name, dict(params.arguments or {}))

    return Server(
        "groundcv",
        instructions=INSTRUCTIONS,
        on_list_tools=on_list_tools,
        on_call_tool=on_call_tool,
    )


async def serve() -> None:
    """Run over stdio until the client disconnects."""
    import anyio
    from mcp.server.stdio import stdio_server

    from core.app_context import build_app_context
    from core.store.cleanup import cleanup_loop
    from core.store.profile import Profile
    from core.store.session import FileSessionStore

    app_ctx = build_app_context()
    settings = app_ctx.settings
    profile = Profile(settings)
    ctx = ToolContext(
        app_ctx.llm, settings, profile, FileSessionStore(settings.home_dir / "sessions")
    )
    server = build_server(ctx)
    log.info("mcp server started")
    try:
        async with anyio.create_task_group() as group:
            group.start_soon(cleanup_loop, settings)  # 24-hour cleanup, as in the web app
            async with stdio_server() as (read, write):
                await server.run(read, write, server.create_initialization_options())
            group.cancel_scope.cancel()
    finally:
        profile.close()
        await app_ctx.aclose()
        log.info("mcp server stopped")
