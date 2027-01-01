"""GroundCV web API (Stage 6, PLAN 1, 8): FastAPI on 127.0.0.1 only.

- POST /api/sessions -> the active session id (one per install, R41; every tab gets it)
- POST /api/sessions/{id}/stop -> cancels the running step
- POST /api/sessions/{id}/messages {text, file_id?} -> SSE stream of engine events
- POST /api/sessions/{id}/files (multipart) -> file id; the size limit is enforced while the
  body streams in, before it is stored
- GET /api/files/{file_id}?session=id -> download, only from that session's own files
- GET /api/my-data -> everything stored about the user (Stage 12)
- POST /api/my-data/forget {key}, POST /api/my-data/delete {confirm} -> forget one answer or
  delete everything, through the same tools and lock as the chat
- GET /api/chats?q= -> saved chats; GET /api/chats/{id} -> one with its messages (Stage 14)
- POST /api/chats/{id}/rename {title}, POST /api/chats/{id}/delete {confirm}
- GET /api/chats/{id}/files/{file_id} -> a file delivered in that chat
- POST /api/messages/{id}/check {rating, better} -> mark a reply good or wrong
- GET /api/checked-replies -> the marked replies as JSON lines
- POST /api/saving {on} -> save chats or not
- GET /api/health -> Ollama reachable, models present, LibreOffice present
- / -> the built web app (frontend/dist)

Requests from any other web page are refused (api/guard.py).

Session files live in the session folder and are deleted with the session (hard rule 6).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import secrets
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from api.guard import LocalOnly
from conversation.engine import BUSY_REPLY, Engine
from core import programs
from core.app_context import AppContext, build_app_context
from core.config import Settings, get_settings
from core.logging import setup_logging
from core.models.loader import is_installed, load_registry
from core.my_data import MyData, my_data
from core.store.cleanup import cleanup_loop
from core.store.history import SAVE_SETTING, ChatHistory, Rating, SavedChat
from core.store.private import NOT_PRIVATE, is_private
from core.store.profile import Profile
from core.store.session import FileSessionStore, StillOpen
from core.tools import ToolContext

log = logging.getLogger(__name__)

ACTIVE_SESSION = "default"  # one active session per install (R41)
WEB_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
FILES_INDEX = "files.json"
CHUNK = 64 * 1024
NO_STORE = {"Cache-Control": "no-store"}  # the browser keeps no copy of a CV


class MessageIn(BaseModel):
    text: str = ""
    file_id: str | None = None
    new_chat: bool = False


class ForgetIn(BaseModel):
    key: str


class DeleteIn(BaseModel):
    confirm: bool = False


class TitleIn(BaseModel):
    title: str = Field(min_length=1, max_length=200)


class CheckIn(BaseModel):
    rating: Rating
    better: str = Field(default="", max_length=20_000)


class SavingIn(BaseModel):
    on: bool


class State:
    """Objects shared by the requests of one server process."""

    def __init__(self, settings: Settings, app_ctx: AppContext) -> None:
        self.settings = settings
        self.app_ctx = app_ctx
        self.profile = Profile(settings)
        self.sessions = FileSessionStore(settings.home_dir / "sessions")
        self.history = ChatHistory(settings)
        self.engine = Engine(
            ToolContext(app_ctx.llm, settings, self.profile, self.sessions, history=self.history)
        )
        self.cleaner: asyncio.Task | None = None

    def session_dir(self, session_id: str) -> Path:
        try:
            return self.sessions.folder(session_id)
        except ValueError:
            raise HTTPException(status_code=404, detail="Unknown session.") from None

    # -- file registry (per session) ------------------------------------------

    def _index(self, session_id: str) -> dict[str, str]:
        path = self.session_dir(session_id) / FILES_INDEX
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    def register(self, session_id: str, path: Path) -> str:
        index = self._index(session_id)
        for file_id, stored in index.items():
            if stored == str(path):
                return file_id
        file_id = secrets.token_hex(12)
        index[file_id] = str(path)
        (self.session_dir(session_id) / FILES_INDEX).write_text(json.dumps(index), encoding="utf-8")
        return file_id

    def lookup(self, session_id: str, file_id: str) -> Path:
        stored = self._index(session_id).get(file_id)
        if not stored:
            raise HTTPException(status_code=404, detail="File not found.")
        path = Path(stored)
        root = (self.settings.home_dir / "sessions").resolve()
        if not path.is_file() or root not in path.resolve().parents:
            raise HTTPException(status_code=404, detail="File not found.")
        return path


def ollama_status(settings: Settings) -> tuple[bool, set[str]]:
    """(reachable, installed model names) from the local Ollama."""
    try:
        response = httpx.get(f"{settings.ollama_host}/api/tags", timeout=3, trust_env=False)
        response.raise_for_status()
    except httpx.HTTPError:
        return False, set()
    return True, {m.get("name", "") for m in response.json().get("models", [])}


def health_report(settings: Settings) -> dict[str, Any]:
    reachable, models = ollama_status(settings)
    wanted = [settings.model, settings.embed_model]
    if settings.helper_model:  # DECISIONS 40
        wanted.append(settings.helper_model)
    missing = [m for m in wanted if m not in models] if reachable else wanted
    onnx = {
        s.name: is_installed(s.name, home=settings.home_dir)
        for s in load_registry()
        if s.name in (settings.reranker, settings.nli_model)
    }
    libreoffice = programs.libreoffice() is not None
    problems = []
    if not reachable:
        problems.append("Ollama is not running. Start it with `ollama serve`.")
    for model in missing if reachable else []:
        problems.append(f"The model {model} is missing. Run: ollama pull {model}")
    if not libreoffice:
        problems.append("LibreOffice is not installed, so PDFs and layout checks will not work.")
    warnings = [] if is_private(settings.home_dir) else [NOT_PRIVATE]
    return {
        "ok": not problems,
        "ollama": reachable,
        "missing_models": missing,
        "libreoffice": libreoffice,
        "onnx_models": onnx,
        "problems": problems,
        "warnings": warnings,  # the app works, but the user should know
    }


NO_TELEMETRY = {
    "tracing": False,
    "metrics": False,
    "logs": False,
    "operation_spans": False,
    "auto_configure": False,
}


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        setup_logging()
        state = State(settings, build_app_context(settings))
        state.cleaner = asyncio.create_task(cleanup_loop(settings))  # startup + every 30 min
        app.state.groundcv = state
        try:
            yield
        finally:
            state.cleaner.cancel()
            state.profile.close()
            state.history.close()
            await state.app_ctx.aclose()

    app = FastAPI(
        title="GroundCV",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        # FastAPI's built-in OpenTelemetry support stays off, including OTLP auto-configuration
        # from the environment (hard rule 5: no telemetry; Stage 7 tracing is core/tracing.py).
        telemetry=NO_TELEMETRY,
    )

    app.add_middleware(LocalOnly)

    def st(request: Request) -> State:
        return request.app.state.groundcv

    def active(session_id: str) -> str:
        """The one session there is (R41); any other name is refused and creates nothing."""
        if session_id != ACTIVE_SESSION:
            raise HTTPException(status_code=404, detail="Unknown session.")
        return session_id

    @app.post("/api/sessions")
    async def open_session(request: Request) -> dict[str, str]:
        st(request).session_dir(ACTIVE_SESSION)
        return {"session_id": ACTIVE_SESSION}

    @app.post("/api/sessions/{session_id}/stop")
    async def stop(session_id: str, request: Request) -> dict[str, bool]:
        return {"stopped": st(request).engine.stop(active(session_id))}

    @app.post("/api/sessions/{session_id}/files")
    async def upload(session_id: str, request: Request) -> dict[str, str]:
        state = st(request)
        active(session_id)
        limit = state.settings.max_upload_mb * 1024 * 1024
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > limit + CHUNK:
            raise HTTPException(status_code=413, detail="That file is too large (10 MB at most).")
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > limit + CHUNK:  # multipart framing adds a little
                raise HTTPException(
                    status_code=413, detail="That file is too large (10 MB at most)."
                )
        request._body = bytes(body)  # parse the multipart from what was read
        form = await request.form()
        upload_file = form.get("file")
        if upload_file is None or not hasattr(upload_file, "filename"):
            raise HTTPException(status_code=400, detail="Attach the file as `file`.")
        name = Path(upload_file.filename or "upload").name or "upload"
        data = await upload_file.read()
        if len(data) > limit:
            raise HTTPException(status_code=413, detail="That file is too large (10 MB at most).")
        folder = state.session_dir(session_id) / "incoming" / secrets.token_hex(4)
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / name  # the user's own file name (output names, DECISIONS 33)
        target.write_bytes(data)
        return {"file_id": state.register(session_id, target), "name": name}

    @app.post("/api/sessions/{session_id}/messages")
    async def message(session_id: str, body: MessageIn, request: Request) -> EventSourceResponse:
        state = st(request)
        active(session_id)
        attachments = [str(state.lookup(session_id, body.file_id))] if body.file_id else []

        async def events() -> AsyncIterator[dict[str, str]]:
            async for event in state.engine.handle(
                session_id, body.text, attachments, body.new_chat
            ):
                payload = event.model_dump(mode="json")
                if event.path:
                    path = Path(event.path)
                    payload["file_id"] = state.register(session_id, path)
                    payload["name"] = path.name
                    payload["path"] = None  # the browser never sees server paths
                yield {"event": event.type, "data": json.dumps(payload)}
            yield {"event": "done", "data": "{}"}

        return EventSourceResponse(events())

    @app.get("/api/files/{file_id}")
    async def download(file_id: str, session: str, request: Request) -> FileResponse:
        path = st(request).lookup(active(session), file_id)
        return FileResponse(path, filename=path.name, headers=NO_STORE)

    @app.exception_handler(StillOpen)
    async def still_open(_: Request, exc: StillOpen) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=409)

    async def change_data(request: Request, tool: str, payload: dict[str, Any]) -> Any:
        result = await st(request).engine.run_tool(ACTIVE_SESSION, tool, payload)
        if result is None:
            raise HTTPException(status_code=409, detail=BUSY_REPLY)
        return result

    @app.get("/api/my-data")
    async def view_data(request: Request, response: Response) -> MyData:
        response.headers["Cache-Control"] = "no-store"  # the browser keeps no copy
        return my_data(st(request).profile)

    @app.post("/api/my-data/forget")
    async def forget(body: ForgetIn, request: Request) -> dict[str, bool]:
        result = await change_data(request, "forget", {"skill": body.key})
        if not result.forgotten:
            raise HTTPException(status_code=404, detail="There is nothing stored about that.")
        return {"forgotten": True}

    @app.post("/api/my-data/delete")
    async def delete_everything(body: DeleteIn, request: Request) -> dict[str, bool]:
        result = await change_data(request, "delete_profile", {"confirm": body.confirm})
        if not result.deleted:
            raise HTTPException(status_code=400, detail=result.message)
        return {"deleted": True}

    # -- saved chats (Stage 14) ------------------------------------------------

    @app.get("/api/chats")
    async def chats(request: Request, response: Response, q: str = "") -> dict[str, Any]:
        state = st(request)
        response.headers["Cache-Control"] = "no-store"
        live = state.sessions.get(ACTIVE_SESSION).chat_id
        return {
            "saving": bool(state.profile.get_setting(SAVE_SETTING, True)),
            "live": live if state.history.exists(live) else None,
            "running": state.engine.is_busy(ACTIVE_SESSION),
            "chats": [c.model_dump() for c in state.history.chats(q[:200])],
        }

    @app.get("/api/chats/{chat_id}")
    async def chat(chat_id: str, request: Request, response: Response) -> SavedChat:
        response.headers["Cache-Control"] = "no-store"
        found = st(request).history.chat(chat_id)
        if found is None:
            raise HTTPException(status_code=404, detail="That chat is not there any more.")
        return found

    @app.post("/api/chats/{chat_id}/rename")
    async def rename(chat_id: str, body: TitleIn, request: Request) -> dict[str, bool]:
        if not st(request).history.set_title(chat_id, body.title, "user"):
            raise HTTPException(status_code=404, detail="That chat could not be renamed.")
        return {"renamed": True}

    @app.post("/api/chats/{chat_id}/delete")
    async def delete_chat(chat_id: str, body: DeleteIn, request: Request) -> dict[str, bool]:
        if not body.confirm:
            raise HTTPException(
                status_code=400, detail="Please confirm that you want to delete it."
            )
        deleted = await st(request).engine.delete_chat(chat_id, ACTIVE_SESSION)
        if deleted is None:
            raise HTTPException(status_code=409, detail=BUSY_REPLY)
        if not deleted:
            raise HTTPException(status_code=404, detail="That chat is not there any more.")
        return {"deleted": True}

    @app.get("/api/chats/{chat_id}/files/{file_id}")
    async def chat_file(chat_id: str, file_id: str, request: Request) -> FileResponse:
        path = st(request).history.file(chat_id, file_id)
        if path is None:
            raise HTTPException(status_code=404, detail="File not found.")
        return FileResponse(path, filename=path.name, headers=NO_STORE)

    @app.post("/api/messages/{message_id}/check")
    async def check(message_id: int, body: CheckIn, request: Request) -> dict[str, bool]:
        if not st(request).history.rate(message_id, body.rating, body.better):
            raise HTTPException(status_code=404, detail="That reply is not saved.")
        return {"saved": True}

    @app.get("/api/checked-replies")
    async def checked_replies(request: Request) -> Response:
        lines = [json.dumps(c, ensure_ascii=False) + "\n" for c in st(request).history.checked()]
        headers = {
            "Content-Disposition": 'attachment; filename="groundcv_checked_replies.jsonl"',
            "Cache-Control": "no-store",
        }
        return Response("".join(lines), media_type="application/x-ndjson", headers=headers)

    @app.post("/api/saving")
    async def saving(body: SavingIn, request: Request) -> dict[str, bool]:
        st(request).profile.set_setting(SAVE_SETTING, body.on)
        return {"saving": body.on}

    @app.get("/api/health")
    async def health(request: Request) -> dict[str, Any]:
        return await asyncio.to_thread(health_report, st(request).settings)

    if WEB_DIST.is_dir():
        app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
    return app
