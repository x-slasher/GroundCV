"""S16-T01, T06, T15: file locks, deleting stored files and named text encodings."""

from __future__ import annotations

import ast
import logging
import subprocess
import sys
from pathlib import Path

import pytest

from core import files
from tests.stage6.test_api import _client
from tests.stage14.test_history import SEND

ROOT = Path(__file__).resolve().parents[2]
PARTS = ("core", "conversation", "api", "mcp_server")
APP = [path for part in PARTS for path in (ROOT / part).rglob("*.py")]


def test_s16_t01_lock(tmp_path) -> None:
    """S16-T01: a held lock is refused, also to another process, and free again afterwards."""
    path = tmp_path / ".busy"
    ask = (
        "import sys; from pathlib import Path; from core.files import try_lock; "
        "sys.exit(0 if try_lock(Path(sys.argv[1])) else 7)"
    )
    held = files.try_lock(path)
    assert held is not None and files.try_lock(path) is None
    assert subprocess.run([sys.executable, "-c", ask, str(path)], cwd=ROOT).returncode == 7
    files.unlock(held)
    assert subprocess.run([sys.executable, "-c", ask, str(path)], cwd=ROOT).returncode == 0


def test_s16_t06_what_cannot_be_deleted_is_reported(tmp_path, monkeypatch, caplog) -> None:
    """S16-T06: a file that stays is reported, without its name, and never called deleted."""
    kept = tmp_path / "kept"
    kept.write_text("stays")

    def refuse(self, missing_ok=False) -> None:
        raise PermissionError(13, "not allowed")

    with monkeypatch.context() as patch, caplog.at_level(logging.WARNING):
        patch.setattr(Path, "unlink", refuse)
        assert files.delete(kept) is False
    assert "could not be deleted" in caplog.text and "kept" not in caplog.text
    assert files.delete(kept) and not kept.exists()


def test_s16_t15_text_files_name_their_encoding() -> None:
    """S16-T15: the app names the encoding of every text file, and locks only through
    core/files.py."""
    problems = []
    for path in APP:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
            if "fcntl" in names and path.name != "files.py":
                problems.append(f"{path.name}:{node.lineno} fcntl")
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            named = any(k.arg == "encoding" for k in node.keywords)
            if node.func.attr in ("read_text", "write_text") and not named:
                problems.append(f"{path.name}:{node.lineno} {node.func.attr}")
            first = node.args[0] if node.args else None
            mode = first.value if isinstance(first, ast.Constant) else ""
            if node.func.attr == "open" and mode in ("r", "w", "a") and not named:
                problems.append(f"{path.name}:{node.lineno} open")
    assert problems == []


@pytest.mark.parametrize("where", ["one chat", "page", "conversation"])
def test_s16_t06_a_file_left_behind_is_not_called_deleted(tmp_path, monkeypatch, where) -> None:
    """S16-T06: when another program holds a saved file open, the user is told, and what could
    not be deleted stays listed for another try."""
    client, state = _client(tmp_path)
    history = state.history
    made = tmp_path / "cv.docx"
    made.write_bytes(b"x")
    chat = history.start("a chat")
    history.add_file(chat, "file", made)
    with monkeypatch.context() as patch:
        patch.setattr(files, "delete", lambda path: False)
        if where == "conversation":
            client.post(SEND, json={"text": "delete my profile"})
            said = client.post(SEND, json={"text": "Yes, delete"}).text
            assert "open in another program" in said and "is deleted" not in said
        else:
            url = f"/api/chats/{chat}/delete" if where == "one chat" else "/api/my-data/delete"
            got = client.post(url, json={"confirm": True})
            assert got.status_code == 409 and "open in another program" in got.json()["detail"]
        assert history.exists(chat)
    url = f"/api/chats/{chat}/delete"
    assert client.post(url, json={"confirm": True}).status_code == 200
    assert not history.exists(chat) and not list(history.files.rglob("*.docx"))
    client.__exit__(None, None, None)
