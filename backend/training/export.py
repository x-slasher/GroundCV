"""Export the tuned model to Ollama (Stage 9, build 7).

    uv run --extra training python -m training.export --model /path/to/base \
        --llama-cpp /path/to/llama.cpp [--dry-run]

Steps: merge the adapter into the base weights (peft), convert to GGUF with llama.cpp's
converter, quantize to the shipped level (Q4_K_M), write a Modelfile that copies the base
model's Modelfile (same chat template, renderer and parser) with `FROM` pointing at the new
file, `num_ctx` 4096 and no fixed temperature (callers set it per prompt), then import it
locally with `ollama create groundcv-ft:<dataset hash>`. llama.cpp (MIT) and Ollama run as
separate programs. Nothing is ever pushed to a registry (owner decision 5).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from optimize.guard import local_only
from training.config import OUT_DIR, TrainingConfig, load_config
from training.train import ADAPTER_DIR

EXPORT_DIR = OUT_DIR / "export"
OFFLINE_ENV = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
NUM_CTX = 4096


class PushRefused(PermissionError):
    pass


def model_tag(config: TrainingConfig, dataset_hash: str) -> str:
    return f"{config.export.name_prefix}:{dataset_hash or 'dev'}"


def modelfile(base_modelfile: str, gguf_name: str, num_ctx: int = NUM_CTX) -> str:
    """The base Modelfile with FROM replaced, temperature and num_ctx lines removed, and
    `num_ctx` set once."""
    lines = []
    for line in base_modelfile.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        if stripped.upper().startswith("FROM "):
            continue
        if re.match(r"(?i)^PARAMETER\s+(temperature|num_ctx)\b", stripped):
            continue
        lines.append(line)
    body = "\n".join(lines).strip("\n")
    return f"FROM ./{gguf_name}\n{body}\nPARAMETER num_ctx {num_ctx}\n"


def commands(
    config: TrainingConfig, llama_cpp: Path, export_dir: Path, tag: str
) -> list[list[str]]:
    """The conversion, quantize and import commands, in order (merge runs in Python first)."""
    merged = export_dir / "merged"
    f16 = export_dir / "model-f16.gguf"
    quant = export_dir / f"model-{config.export.quant}.gguf"
    return [
        [sys.executable, str(llama_cpp / "convert_hf_to_gguf.py"), str(merged),
         "--outfile", str(f16), "--outtype", "f16"],
        [str(llama_cpp / "build" / "bin" / "llama-quantize"), str(f16), str(quant),
         config.export.quant],
        ["ollama", "create", tag, "-f", str(export_dir / "Modelfile")],
    ]  # fmt: skip


def run(cmds: Sequence[Sequence[str]], runner: Callable[..., object] = subprocess.run) -> None:
    for cmd in cmds:
        if Path(cmd[0]).name == "ollama" and len(cmd) > 1 and cmd[1] in ("push", "cp"):
            raise PushRefused("The tuned model is never pushed or copied to a registry.")
        runner(list(cmd), check=True)


def merge(base: Path, adapter: Path, out: Path) -> None:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(base)
    merged = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    merged.save_pretrained(out)
    AutoTokenizer.from_pretrained(base).save_pretrained(out)


def base_modelfile(tag: str, runner: Callable[..., object] = subprocess.run) -> str:
    done = runner(
        ["ollama", "show", "--modelfile", tag], check=True, capture_output=True, text=True
    )
    return str(getattr(done, "stdout", ""))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge, convert, quantize and import into Ollama.")
    parser.add_argument("--model", type=Path, required=True, help="local folder with base weights")
    parser.add_argument("--adapter", type=Path, default=ADAPTER_DIR)
    parser.add_argument("--llama-cpp", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=EXPORT_DIR)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    config = load_config()
    summary = json.loads((args.adapter / "training_summary.json").read_text(encoding="utf-8"))
    tag = model_tag(config, summary.get("dataset_hash", ""))
    cmds = commands(config, args.llama_cpp, args.out, tag)
    if args.dry_run:
        sys.stdout.write("\n".join(" ".join(c) for c in cmds) + "\n")
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    # Offline, as in training: the merge runs under the network guard, and the converter (a
    # subprocess) inherits the offline settings, so nothing is fetched.
    os.environ.update(OFFLINE_ENV)
    with local_only():
        merge(args.model, args.adapter, args.out / "merged")
    gguf = f"model-{config.export.quant}.gguf"
    (args.out / "Modelfile").write_text(modelfile(base_modelfile(config.base.ollama_tag), gguf))
    run(cmds)
    sys.stdout.write(f"Imported {tag} into the local Ollama.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
