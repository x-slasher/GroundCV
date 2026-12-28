"""training.checked: marked replies from saved chats as chat examples. All text is invented."""

from __future__ import annotations

import json
import stat
import sys

import pytest

from core import capture
from core.store.history import ChatHistory
from tests.stage0.helpers import settings
from training import checked, dataset

MARKER = "zebrafishmarker"


def _row(**changes) -> str:
    row = {
        "chat": "c1",
        "kind": "talk",
        "messages": [{"role": "user", "content": "hello"}],
        "reply": "Hi. Upload your CV to start.",
        "rating": "good",
        "better": "",
    }
    return json.dumps({**row, **changes}, ensure_ascii=False)


def _written(folder) -> list[list[dict]]:
    text = (folder / "examples.jsonl").read_text(encoding="utf-8")
    return [json.loads(x)["messages"] for x in text.split("\n") if x]


def test_checked_reads_the_real_export(tmp_path) -> None:
    """The rows come from ChatHistory, so a change of the export format fails here."""
    history = ChatHistory(settings(home_dir=tmp_path / "home"))
    chat = history.start("hello")
    history.add(chat, "user", "hello\u2028there")
    good = history.add(chat, "assistant", "Hi. Upload your CV.", kind="talk")
    history.add(chat, "user", "is it free?")
    wrong = history.add(chat, "assistant", "I can not say.", kind="talk")
    bad = history.add(chat, "assistant", "Anything else?", kind="talk")
    history.rate(good, "good")
    history.rate(wrong, "wrong", " Yes, it runs on your computer. ")
    history.rate(bad, "wrong")
    text = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in history.checked())
    history.close()

    counts = checked.build(text, tmp_path / "out")
    assert counts == {"good": 1, "better": 1, "wrong_without_better": 1}
    first, second = _written(tmp_path / "out")
    assert [m["content"] for m in first] == ["hello\u2028there", "Hi. Upload your CV."]
    assert [m["role"] for m in second] == ["user", "assistant", "user", "assistant"]
    assert second[1]["content"] == "Hi. Upload your CV."
    assert second[-1]["content"] == "Yes, it runs on your computer."
    if sys.platform != "win32":
        assert stat.S_IMODE((tmp_path / "out" / "examples.jsonl").stat().st_mode) == 0o600


def test_checked_drops_and_counts(tmp_path) -> None:
    rows = [
        _row(),
        _row(chat="c2"),  # the same conversation in another chat
        _row(rating=""),
        _row(messages=[{"role": "user", "content": "word " * 6000}]),
        _row(rating="great"),
        _row(messages=[{"role": "system", "content": "x"}]),
        "not json",
        "",
    ]
    counts = checked.build("\n".join(rows), tmp_path)
    assert counts == {"good": 1, "duplicate": 1, "unmarked": 1, "too_long": 1, "invalid": 3}
    assert len(_written(tmp_path)) == 1


def test_checked_command_prints_counts_only(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(checked, "CHECKED_DIR", tmp_path / "out")
    source = tmp_path / "groundcv_checked_replies.jsonl"
    source.write_text(f"{_row(reply=MARKER)}\n{MARKER}\n", encoding="utf-8")
    assert checked.main([str(source)]) == 0
    out = capsys.readouterr().out
    assert "1 written" in out and "1 invalid" in out and MARKER not in out

    source.write_text(f"{MARKER}\n", encoding="utf-8")  # a wrong file keeps the last result
    assert checked.main([str(source)]) == 1
    source.write_bytes(b"\xff" + MARKER.encode())
    assert checked.main([str(source)]) == 1
    assert checked.main([str(tmp_path / "missing.jsonl")]) == 1
    assert MARKER not in capsys.readouterr().out
    assert _written(tmp_path / "out")[0][-1]["content"] == MARKER


def test_private_files_need_local_only(tmp_path, monkeypatch) -> None:
    """The guard covers the repository's private/ folder, the one the capture flag writes to."""
    assert dataset.PRIVATE_DIR == capture.SOURCE_ROOT / "private"
    folder = tmp_path / "private"
    folder.mkdir()
    monkeypatch.setattr(dataset, "PRIVATE_DIR", folder)
    monkeypatch.setattr(checked, "CHECKED_DIR", tmp_path / "out")
    source = folder / "checked.jsonl"
    source.write_text(_row(), encoding="utf-8")
    assert checked.main([str(source)]) == 2
    assert not (tmp_path / "out").exists()
    with pytest.raises(dataset.PrivatePathRefused):
        dataset.check_include(source, local_only=False)
    assert checked.main([str(source), "--local-only"]) == 0
