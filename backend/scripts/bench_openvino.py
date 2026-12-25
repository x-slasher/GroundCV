"""OpenVINO benchmark (Stage 7, PLAN 12.1): is an OpenVINO backend clearly better than Ollama?

Runs the same eval as scripts/quant_study.py (Stage 2 eval + answer mapping, synthetic data)
with the language model served by OpenVINO GenAI in-process. Embeddings stay on Ollama.

Adoption rule (DECISIONS 2026-11-23): adopt only if median seconds per JD improves by at least
25% over Ollama, every gated eval metric stays within baseline tolerance, JSON schema output is
enforced (no free-form fallback) and every call still fits num_ctx. The result goes to
evals/reports/stage7_openvino.json and docs/PERFORMANCE.md. No runtime code ships unless the
rule passes.

Needs the dev extra: `uv sync --extra openvino`. The model is a pre-converted OpenVINO IR from
Hugging Face, downloaded into GROUNDCV_HOME/models/openvino/ only after asking.

Usage:
  uv run --extra openvino python scripts/bench_openvino.py --hf-id OpenVINO/<model> [--device CPU]
  uv run --extra openvino python scripts/bench_openvino.py --model-dir PATH --device GPU
  uv run python scripts/bench_openvino.py --dry-run --hf-id ...
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pydantic import BaseModel  # noqa: E402

from core.budget import ensure_fits  # noqa: E402
from core.config import Settings, get_settings  # noqa: E402
from core.llm import (  # noqa: E402
    DEFAULT_MAX_OUTPUT_TOKENS,
    CallStats,
    LLMSchemaError,
    Schema,
    parse_reply,
    retry_message,
    schema_json,
)
from evals.metrics import REPORTS_DIR, compare, load_baseline  # noqa: E402
from scripts.quant_study import STUDY_SCOPE, TagResult, measure, unload_chat_models  # noqa: E402

REPORT = REPORTS_DIR / "stage7_openvino.json"
QUANT_REPORT = REPORTS_DIR / "stage7_quant.json"
PERFORMANCE = ROOT.parent / "docs" / "PERFORMANCE.md"
MIN_SPEEDUP = 0.25  # DECISIONS 2026-11-23
SCHEMA_RETRIES = 2


def openvino_safe_template(text: str) -> str:
    """Join adjacent string literals ("a " "b"), which OpenVINO GenAI's Jinja engine cannot
    parse. Gemma 4's template uses them only inside a tool-call error message; nothing else
    in the template changes."""
    return re.sub(r'"\s*\n\s*"', "", text)


def needs_vlm_pipeline(model_dir: Path) -> bool:
    """True for an IR exported with vision or per-layer embedding models."""
    return any(
        (model_dir / name).is_file()
        for name in (
            "openvino_vision_embeddings_model.xml",
            "openvino_text_embeddings_per_layer_model.xml",
        )
    )


class OpenVINOClient:
    """The LLMClient interface on an OpenVINO GenAI pipeline (chat only; embeddings are
    delegated). JSON calls use OpenVINO's structured output with the schema, the same budget
    check as core/llm.py, and the same retry-on-invalid-JSON rule."""

    def __init__(self, model_dir: Path, device: str, settings: Settings, embedder: Any) -> None:
        import openvino_genai as ov_genai

        self.ov = ov_genai
        self.settings = settings
        self.embedder = embedder
        self.embed_model = settings.embed_model
        self.model = f"openvino:{model_dir.name}"
        # Multimodal exports (Gemma 4 E4B) build with LLMPipeline but fail at the first call:
        # their language model takes per-layer embedding inputs only the VLM pipeline feeds.
        self.vlm = needs_vlm_pipeline(model_dir)
        if self.vlm:
            self.pipe = ov_genai.VLMPipeline(str(model_dir), device)
        else:
            self.pipe = ov_genai.LLMPipeline(str(model_dir), device)
        self.tokenizer = self.pipe.get_tokenizer()
        template = model_dir / "chat_template.jinja"
        if template.is_file():
            self.tokenizer.set_chat_template(openvino_safe_template(template.read_text()))
        self.last_stats = CallStats()
        self.structured_calls = 0

    def _generate(self, messages: list[dict], schema: dict | None, temperature: float,
                  max_output_tokens: int) -> tuple[str, Any]:  # fmt: skip
        config = self.ov.GenerationConfig()
        config.max_new_tokens = max_output_tokens
        config.apply_chat_template = False  # the prompt below is already templated
        if temperature > 0:
            config.do_sample = True
            config.temperature = temperature
        if schema is not None:
            config.structured_output_config = self.ov.StructuredOutputConfig(
                json_schema=json.dumps(schema)
            )
            self.structured_calls += 1
        prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        if self.vlm:
            result = self.pipe.generate(prompt, generation_config=config)
        else:
            result = self.pipe.generate([prompt], config)
        text = result.texts[0] if hasattr(result, "texts") else str(result)
        return text, result.perf_metrics

    async def chat(
        self,
        prompt_name: str,
        messages: list[dict],
        schema: Schema | None = None,
        temperature: float = 0.1,
        *,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    ) -> str | BaseModel | dict:
        ensure_fits(
            messages, max_output_tokens, self.settings.num_ctx, self.settings.chars_per_token
        )
        fmt = schema_json(schema) if schema is not None else None
        stats = CallStats(prompt_name=prompt_name, model=self.model)
        started = time.monotonic()
        conversation = list(messages)
        reason = ""
        for attempt in range(1, 2 + (SCHEMA_RETRIES if schema is not None else 0)):
            stats.attempts = attempt
            text, perf = await asyncio.to_thread(
                self._generate, conversation, fmt, temperature, max_output_tokens
            )
            stats.prompt_eval_count += int(perf.get_num_input_tokens())
            stats.eval_count += int(perf.get_num_generated_tokens())
            ttft = perf.get_ttft().mean / 1000.0
            total = perf.get_generate_duration().mean / 1000.0
            stats.prompt_eval_duration_s += ttft
            stats.eval_duration_s += max(0.0, total - ttft)
            if schema is None:
                stats.total_s = time.monotonic() - started
                self.last_stats = stats
                return text
            try:
                result = parse_reply(text, schema)
            except ValueError as exc:
                reason = str(exc)
                conversation = [*conversation, {"role": "assistant", "content": text},
                                retry_message(reason)]  # fmt: skip
                ensure_fits(
                    conversation,
                    max_output_tokens,
                    self.settings.num_ctx,
                    self.settings.chars_per_token,
                )
                continue
            stats.total_s = time.monotonic() - started
            self.last_stats = stats
            return result
        stats.total_s = time.monotonic() - started
        self.last_stats = stats
        raise LLMSchemaError(f"No valid reply for '{prompt_name}'. Last problem: {reason}")

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await self.embedder.embed(texts)


# ---------------------------------------------------------------------------


def decide(
    ollama: dict[str, float], openvino: TagResult, baseline: dict[str, float] | None,
    structured: bool,
) -> tuple[bool, list[str]]:  # fmt: skip
    """(adopt, reasons). Every condition of the adoption rule must hold."""
    reasons = []
    if openvino.error:
        return False, [openvino.error]
    base_s = ollama.get("median_seconds_per_jd")
    ov_s = openvino.metrics.get("median_seconds_per_jd")
    if not base_s or not ov_s:
        reasons.append("seconds per JD missing for one backend")
    else:
        gain = 1 - ov_s / base_s
        if gain < MIN_SPEEDUP:
            reasons.append(f"speed-up {gain:.0%} is below {MIN_SPEEDUP:.0%}")
    if baseline is not None:
        reasons += [str(r) for r in compare(baseline, openvino.metrics, STUDY_SCOPE)]
    if not structured:
        reasons.append("JSON schema output was not enforced")
    if openvino.metrics.get("schema_errors", 0) > 0:
        reasons.append("schema errors")
    return not reasons, reasons


def download(hf_id: str, settings: Settings, args: argparse.Namespace) -> Path | None:
    from scripts.download_models import openvino_snapshot

    target = settings.models_dir / "openvino" / hf_id.replace("/", "__")
    if ir_complete(target):
        return target
    revision = openvino_snapshot(hf_id, target, yes=args.yes, dry_run=args.dry_run)
    return target if revision else None


def ir_missing(folder: Path) -> list[str]:
    """Weight files an OpenVINO IR folder still lacks: every `.xml` needs a non-empty `.bin`.
    An interrupted download leaves the `.xml` files without their weights."""
    xmls = sorted(folder.glob("openvino_*.xml"))
    if not xmls:
        return ["openvino_language_model.bin"]
    missing = []
    for xml in xmls:
        weights = xml.with_suffix(".bin")
        if not weights.is_file() or weights.stat().st_size == 0:
            missing.append(weights.name)
    return missing


def ir_complete(folder: Path) -> bool:
    return not ir_missing(folder)


def local_only() -> None:
    """After the download, refuse every connection except to this machine (hard rule 5). The
    openvino wheel ships `openvino-telemetry`, used only by its model-conversion tool, which this
    script never runs; this guard makes sure nothing leaves the machine regardless."""
    import ipaddress
    import socket

    original = socket.socket.connect

    def connect(self: socket.socket, address: Any) -> Any:
        host = address[0] if isinstance(address, tuple) else ""
        try:
            local = host == "localhost" or ipaddress.ip_address(host).is_loopback
        except ValueError:
            local = False
        if local or self.family == getattr(socket, "AF_UNIX", None):
            return original(self, address)
        raise ConnectionRefusedError("bench_openvino: only 127.0.0.1 is allowed after download")

    socket.socket.connect = connect  # type: ignore[method-assign]


def ollama_reference(settings: Settings) -> dict[str, float]:
    if QUANT_REPORT.is_file():
        for row in json.loads(QUANT_REPORT.read_text()):
            if row["tag"] == settings.model and not row.get("error"):
                return dict(row["metrics"])
    return {}


def write_section(text: str) -> None:
    marker = "## OpenVINO"
    current = (
        PERFORMANCE.read_text(encoding="utf-8") if PERFORMANCE.is_file() else "# Performance\n"
    )
    if marker in current:
        current = current.split(marker)[0].rstrip() + "\n"
    PERFORMANCE.write_text(current.rstrip() + "\n\n" + text, encoding="utf-8")


async def run(args: argparse.Namespace) -> int:
    settings = get_settings()
    model_dir = args.model_dir
    if model_dir is None:
        if not args.hf_id:
            print("Pass --hf-id or --model-dir.")
            return 2
        model_dir = download(args.hf_id, settings, args)
        if model_dir is None:
            return 0
    if args.dry_run:
        print(f"Would benchmark {model_dir} on {args.device}.")
        return 0
    missing = ir_missing(model_dir)
    if missing:
        # A model that cannot load is not a measurement: record no decision.
        print(f"The model in {model_dir} is incomplete (missing {', '.join(missing)}).")
        print("Run again to resume the download (it asks first).")
        return 2
    local_only()
    try:
        import openvino_genai  # noqa: F401
    except ImportError:
        print("OpenVINO GenAI is not installed. Run: uv sync --extra openvino")
        return 2
    reference = ollama_reference(settings)
    if not reference:
        print(f"No Ollama result for {settings.model}; run scripts/quant_study.py first.")
        return 2
    from core.llm import OllamaClient

    unload_chat_models(settings)  # the Ollama chat model and OpenVINO must not share the RAM
    async with OllamaClient(settings) as embedder:
        started = time.monotonic()
        try:
            client = OpenVINOClient(model_dir, args.device, settings, embedder)
            load_s = time.monotonic() - started
            result = await measure(f"openvino:{model_dir.name}:{args.device}", client, settings)
            structured = client.structured_calls > 0
        except Exception as exc:  # noqa: BLE001 - recorded
            load_s = time.monotonic() - started
            result = TagResult(f"openvino:{model_dir.name}", error=f"{type(exc).__name__}")
            structured = False
            print(f"OpenVINO run failed: {type(exc).__name__}: {str(exc)[:300]}")
    adopt, reasons = decide(reference, result, load_baseline(), structured)
    report = {
        "device": args.device,
        "model_dir": model_dir.name,
        "load_seconds": round(load_s, 1),
        "ollama": reference,
        "openvino": result.metrics,
        "openvino_error": result.error,
        "prompt_tps": result.prompt_tps,
        "eval_tps": result.eval_tps,
        "adopt": adopt,
        "reasons": reasons,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=1) + "\n")
    ov_s = result.metrics.get("median_seconds_per_jd")
    base_s = reference.get("median_seconds_per_jd")
    lines = [
        "## OpenVINO",
        "",
        f"Model `{model_dir.name}` on {args.device} (load {load_s:.0f} s), same eval as above.",
        "",
        "| Backend | Label agreement | Recall@5 | Answer mapping | s per JD | Output tok/s |",
        "|---|---|---|---|---|---|",
        f"| Ollama `{settings.model}` | {reference.get('label_agreement', 0):.3f} "
        f"| {reference.get('recall_at_5', 0):.3f} | {reference.get('answer_mapping', 0):.2f} "
        f"| {base_s or 0:.1f} | |",
        f"| OpenVINO | {result.metrics.get('label_agreement', 0):.3f} "
        f"| {result.metrics.get('recall_at_5', 0):.3f} "
        f"| {result.metrics.get('answer_mapping', 0):.2f} | {ov_s or 0:.1f} "
        f"| {result.eval_tps or 0:.1f} |",
        "",
        f"**Decision: {'adopt' if adopt else 'not adopted'}.** "
        + ("All conditions of the adoption rule hold." if adopt else "; ".join(reasons) + "."),
        "",
    ]
    write_section("\n".join(lines))
    print("\n".join(lines))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--hf-id", default="", help="pre-converted OpenVINO IR on Hugging Face")
    parser.add_argument("--model-dir", type=Path, default=None, help="local OpenVINO IR folder")
    parser.add_argument("--device", default="CPU", help="CPU or GPU")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--yes", action="store_true", help="download without asking")
    return asyncio.run(run(parser.parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
