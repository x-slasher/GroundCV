"""Stage 7 OpenVINO backend: S7-T11 and S7-T12.

The spec makes both conditional on the S7-L03 adoption decision (evals/reports/
stage7_openvino.json). Each test checks the branch that applies: adopted, the runtime backend
behaves; not adopted, no runtime code shipped. The benchmark client (the code that produced the
decision) is held to the same client contract in both cases.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
import types
from pathlib import Path

import pytest
from pydantic import BaseModel

from core.budget import ContextTooLarge
from core.config import Settings
from core.llm import LLMSchemaError, build_messages

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "evals" / "reports" / "stage7_openvino.json"


def _decision() -> dict:
    assert REPORT.is_file(), "S7-L03 must run first and record its decision"
    return json.loads(REPORT.read_text())


def test_s7_t11_default_backend_never_imports_openvino() -> None:
    """S7-T11: the app with the default backend never imports openvino. Not adopted: no
    runtime OpenVINO code exists. Adopted: selecting it without the extra fails clearly."""
    code = (
        "import sys, core.cli, core.tools, conversation.engine, api.app, core.app_context\n"
        "print(','.join(sorted(m for m in sys.modules if m.startswith('openvino'))))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-400:]
    assert out.stdout.strip() == ""
    decision = _decision()
    runtime = [ROOT / "core", ROOT / "conversation", ROOT / "api"]
    users = [
        str(p.relative_to(ROOT))
        for folder in runtime
        for p in folder.rglob("*.py")
        if "openvino" in p.read_text(encoding="utf-8")
    ]
    if decision["adopt"]:  # pragma: no cover - only after an adoption
        assert (ROOT / "core" / "llm_openvino.py").is_file()
        env = {"GROUNDCV_BACKEND": "openvino", "PATH": "/usr/bin:/bin"}
        probe = subprocess.run(
            [sys.executable, "-c", "from core.app_context import build_app_context as b; b()"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            env=env,
        )
        assert probe.returncode != 0 and "uv sync --extra openvino" in probe.stderr
    else:
        assert not (ROOT / "core" / "llm_openvino.py").exists()
        assert users == [], users


# ---------------------------------------------------------------------------
# A stub OpenVINO GenAI module: canned replies, recorded configs.


class _Perf:
    def __init__(self, n_in: int, n_out: int) -> None:
        self._in, self._out = n_in, n_out

    def get_num_input_tokens(self) -> int:
        return self._in

    def get_num_generated_tokens(self) -> int:
        return self._out

    def get_ttft(self) -> types.SimpleNamespace:
        return types.SimpleNamespace(mean=200.0)  # ms

    def get_generate_duration(self) -> types.SimpleNamespace:
        return types.SimpleNamespace(mean=1000.0)  # ms


def _stub(replies: list[str], gate: threading.Event | None = None) -> types.ModuleType:
    module = types.ModuleType("openvino_genai")
    seen: list = []

    class GenerationConfig:
        max_new_tokens = 0
        do_sample = False
        temperature = 0.0
        structured_output_config = None

    class StructuredOutputConfig:
        def __init__(self, json_schema: str) -> None:
            self.json_schema = json_schema

    class Tokenizer:
        def apply_chat_template(self, messages, add_generation_prompt=True) -> str:
            return "\n".join(m["content"] for m in messages)

    class LLMPipeline:
        def __init__(self, path, device) -> None:
            self.device = device

        def get_tokenizer(self) -> Tokenizer:
            return Tokenizer()

        def generate(self, prompts, config):
            if gate is not None:
                gate.wait(5)
            seen.append(config)
            text = replies.pop(0)
            return types.SimpleNamespace(texts=[text], perf_metrics=_Perf(50, 5))

    module.GenerationConfig = GenerationConfig
    module.StructuredOutputConfig = StructuredOutputConfig
    module.LLMPipeline = LLMPipeline
    module.VLMPipeline = LLMPipeline
    module.seen = seen
    return module


class Ok(BaseModel):
    ok: bool


def _client(monkeypatch, replies, gate=None):
    stub = _stub(replies, gate)
    monkeypatch.setitem(sys.modules, "openvino_genai", stub)
    decision = _decision()
    if decision["adopt"]:  # pragma: no cover - only after an adoption
        from core.llm_openvino import OpenVINOClient
    else:
        from scripts.bench_openvino import OpenVINOClient
    return OpenVINOClient(Path("model"), "CPU", Settings(), embedder=None), stub


async def test_s7_t12_client_contract(monkeypatch) -> None:
    """S7-T12: the OpenVINO client keeps the client contract (stub pipeline): schema-valid
    JSON or retry with the problem stated, JSON schema passed as structured output, budget
    checked before the call, stats reported, cancellation honoured."""
    client, stub = _client(monkeypatch, ['{"ok": tr', '{"ok": true}'])
    result = await client.chat("ping", build_messages("ping"), Ok, 0.1)
    assert result == Ok(ok=True)
    assert len(stub.seen) == 2
    assert all(c.structured_output_config is not None for c in stub.seen)
    assert '"ok"' in stub.seen[0].structured_output_config.json_schema
    stats = client.last_stats
    assert stats.attempts == 2 and stats.prompt_eval_count == 100 and stats.eval_count == 10
    assert stats.prompt_eval_duration_s == pytest.approx(0.4)
    assert stats.eval_duration_s == pytest.approx(1.6)

    client, stub = _client(monkeypatch, ["nope"] * 3)
    with pytest.raises(LLMSchemaError):
        await client.chat("ping", build_messages("ping"), Ok)
    assert len(stub.seen) == 3

    client, stub = _client(monkeypatch, ["unused"])
    huge = [{"role": "user", "content": "word " * 20000}]
    with pytest.raises(ContextTooLarge):
        await client.chat("ping", huge, Ok)
    assert stub.seen == []

    gate = threading.Event()
    client, stub = _client(monkeypatch, ['{"ok": true}'], gate)
    task = asyncio.create_task(client.chat("ping", build_messages("ping"), Ok))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    gate.set()


def test_s7_t12_openvino_template_and_pipeline_choice(tmp_path) -> None:
    """S7-T12 support: the chat-template fix joins only adjacent string literals, and a
    multimodal IR (per-layer or vision embeddings) is served by the VLM pipeline."""
    from scripts.bench_openvino import needs_vlm_pipeline, openvino_safe_template

    template = '{{- raise_exception(\n    "a "\n    "b"\n) -}}{{- \'<|"|>\' -}}\n{{- x -}}'
    fixed = openvino_safe_template(template)
    assert '"a b"' in fixed
    assert fixed.endswith("{{- '<|\"|>' -}}\n{{- x -}}")
    assert not needs_vlm_pipeline(tmp_path)
    (tmp_path / "openvino_text_embeddings_per_layer_model.xml").write_text("<x/>")
    assert needs_vlm_pipeline(tmp_path)
