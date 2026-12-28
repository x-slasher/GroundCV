"""S0-T16 to S0-T19: ONNX loader, offline guarantees, record and replay, app context."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from core.app_context import build_app_context
from core.config import Settings
from core.llm import OllamaClient, build_messages
from core.llm_replay import RecordingLLM, ReplayLLM, ReplayMissing
from core.models.loader import (
    ModelChecksumError,
    ModelMissing,
    load_onnx_session,
    resolve,
    sha256_file,
)
from tests.conftest import FakeLLM
from tests.stage0.helpers import Ping, build_tiny_onnx, write_registry

ROOT = Path(__file__).resolve().parents[2]
SKIP_DIRS = {".venv", ".git", "node_modules", "generated", "private", "__pycache__"}


def _install_tiny(tmp_path: Path) -> tuple[Path, Path]:
    home = tmp_path / "home"
    model = home / "models" / "tiny" / "model.onnx"
    build_tiny_onnx(model)
    registry = write_registry(
        tmp_path / "registry.yaml",
        "tiny",
        [{"path": "model.onnx", "sha256": sha256_file(model), "size": model.stat().st_size}],
    )
    return home, registry


def test_s0_t16_loader_missing_and_checksum(tmp_path: Path) -> None:
    """S0-T16: ModelMissing with a download hint; a wrong checksum is refused."""
    registry = write_registry(
        tmp_path / "registry.yaml", "tiny", [{"path": "model.onnx", "sha256": "0" * 64}]
    )
    home = tmp_path / "home"
    with pytest.raises(ModelMissing, match="download_models.py"):
        resolve("tiny", home=home, registry=registry)

    build_tiny_onnx(home / "models" / "tiny" / "model.onnx")
    with pytest.raises(ModelChecksumError, match="checksum"):
        resolve("tiny", home=home, registry=registry)
    with pytest.raises(ModelChecksumError):
        load_onnx_session("tiny", home=home, registry=registry)

    with pytest.raises(ModelMissing, match="not in the model registry"):
        resolve("other", home=home, registry=registry)


def _python_files() -> list[Path]:
    out = []
    for path in ROOT.rglob("*.py"):
        if not SKIP_DIRS.intersection(path.relative_to(ROOT).parts):
            out.append(path)
    return out


def _imports_hf(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(
            a.name.split(".")[0] == "huggingface_hub" for a in node.names
        ):
            return True
        if (
            isinstance(node, ast.ImportFrom)
            and node.module
            and node.module.split(".")[0] == "huggingface_hub"
        ):
            return True
    return False


IMPORT_PROBE = r"""
import importlib.abc, os, sys
seen = {}
class Probe(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        top = name.split(".")[0]
        if top in ("onnxruntime", "tokenizers", "huggingface_hub") and top not in seen:
            seen[top] = os.environ.get("HF_HUB_OFFLINE")
        return None
sys.meta_path.insert(0, Probe())
from pathlib import Path
from core.models.loader import load_onnx_session
load_onnx_session("tiny", home=Path(sys.argv[1]), registry=Path(sys.argv[2]))
print(repr(seen), "huggingface_hub" in sys.modules)
"""


def test_s0_t17_offline_loader(tmp_path: Path, no_sockets) -> None:
    """S0-T17: only download_models.py imports huggingface_hub; HF_HUB_OFFLINE=1 is set
    before onnxruntime/tokenizers load; loading and running an ONNX model opens no socket."""
    importers = {p.relative_to(ROOT).as_posix() for p in _python_files() if _imports_hf(p)}
    assert importers == {"scripts/download_models.py"}

    home, registry = _install_tiny(tmp_path)

    env = {k: v for k, v in os.environ.items() if k != "HF_HUB_OFFLINE"}
    probe = subprocess.run(
        [sys.executable, "-c", IMPORT_PROBE, str(home), str(registry)],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=env,
        timeout=120,
    )
    assert probe.returncode == 0, probe.stderr
    seen_repr, hf_loaded = probe.stdout.strip().rsplit(" ", 1)
    seen = ast.literal_eval(seen_repr)
    assert seen.get("onnxruntime") == "1"
    assert all(value == "1" for value in seen.values())
    assert hf_loaded == "False"

    import numpy as np

    session = load_onnx_session("tiny", home=home, registry=registry)
    (output,) = session.run(None, {"X": np.array([1.0, 2.0, 3.0], dtype=np.float32)})
    assert output.tolist() == [2.0, 3.0, 4.0]
    assert no_sockets.attempts == []


async def test_s0_t18_record_then_replay(tmp_path: Path) -> None:
    """S0-T18: a recorded call replays identically; a changed fixed prompt -> ReplayMissing."""
    inner = FakeLLM()
    inner.queue("ping", {"ok": True, "word": "hello"})
    inner.queue("ping", "free text answer")
    recorder = RecordingLLM(inner, tmp_path, embed_model="emb")
    messages = build_messages("ping", {"word": "hello"})

    recorded = await recorder.chat("ping", messages, Ping)
    recorded_text = await recorder.chat("ping", messages, temperature=0.5)
    recorded_vectors = await recorder.embed(["alpha", "beta"])

    replay = ReplayLLM(tmp_path, embed_model="emb")
    assert await replay.chat("ping", messages, Ping) == recorded
    assert await replay.chat("ping", messages, temperature=0.5) == recorded_text
    assert await replay.embed(["alpha", "beta"]) == recorded_vectors

    edited = [{"role": "system", "content": messages[0]["content"] + "\nNew rule."}, messages[1]]
    with pytest.raises(ReplayMissing):
        await replay.chat("ping", edited, Ping)
    other_input = build_messages("ping", {"word": "other"})
    with pytest.raises(ReplayMissing):
        await replay.chat("ping", other_input, Ping)
    with pytest.raises(ReplayMissing):
        await replay.embed(["gamma"])


def test_s0_t19_fake_llm_only_when_testing(tmp_path: Path, monkeypatch) -> None:
    """S0-T19: GROUNDCV_LLM=fake:... is used when GROUNDCV_TESTING=1, ignored otherwise."""
    script = tmp_path / "script.yaml"
    script.write_text("responses:\n  ping:\n    - {ok: true, word: ready}\n")

    monkeypatch.setenv("GROUNDCV_LLM", f"fake:{script}")
    ignored = build_app_context(Settings())
    assert isinstance(ignored.llm, OllamaClient)

    monkeypatch.setenv("GROUNDCV_TESTING", "1")
    used = build_app_context(Settings())
    assert isinstance(used.llm, FakeLLM)
    assert used.llm.pending() == {"ping": 1}

    # End to end through the CLI: `groundcv check` runs on the scripted FakeLLM.
    from core.cli import app

    result = CliRunner().invoke(app, ["check"])
    assert result.exit_code == 0, result.output
    assert "ready" in result.output
