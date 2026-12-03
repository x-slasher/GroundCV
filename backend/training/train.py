"""LoRA training (Stage 9, build 6; amendment A1: on this CPU). The fast test runs it with a
tiny random model.

    uv run --extra training python -m training.train --cpu --model <base weights folder>

The base weights must already be on disk (`hf download Qwen/Qwen3-0.6B --local-dir ...`):
training runs with the network guard on and `HF_HUB_OFFLINE=1`, so nothing is fetched. It is a
plain PyTorch + peft loop (one example per forward pass, reply-only logits, gradient
checkpointing). The dataset is training/out/dataset/ (built by training/dataset.py); each line
becomes a prompt (system + user) and a completion (the JSON reply), so the loss covers the reply
only. Hyperparameters come from training/config.yaml. Writes the adapter, the loss per optimizer
step and epoch, and the dataset hash to training/out/adapter/; progress.jsonl there grows one
line per step, for watching long runs.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

from optimize.guard import local_only
from training.config import OUT_DIR, TrainingConfig, check_licence, load_config
from training.dataset import DATASET_DIR, is_stale

ADAPTER_DIR = OUT_DIR / "adapter"
log = logging.getLogger(__name__)
TINY_CHAT_TEMPLATE = (
    "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}<|end|>{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)


class DatasetStale(RuntimeError):
    pass


def to_prompt_completion(line: dict) -> dict:
    messages = line["messages"]
    return {"prompt": messages[:-1], "completion": messages[-1:]}


def load_rows(path: Path) -> list[dict]:
    return [
        to_prompt_completion(json.loads(x))
        for x in path.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]


def build_tiny_model(directory: Path, texts: list[str]) -> Path:
    """A tiny random Llama-style model and a word-level tokenizer built from `texts`, for tests
    and CI. Built locally from a config; nothing is downloaded."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    specials = [
        "<pad>",
        "<unk>",
        "<s>",
        "</s>",
        "<|system|>",
        "<|user|>",
        "<|assistant|>",
        "<|end|>",
    ]
    raw = Tokenizer(models.WordLevel(unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    raw.train_from_iterator(texts, trainers.WordLevelTrainer(special_tokens=specials))
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="<pad>", unk_token="<unk>", bos_token="<s>",
        eos_token="<|end|>",
    )  # fmt: skip
    tokenizer.chat_template = TINY_CHAT_TEMPLATE
    config = LlamaConfig(
        vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=4096,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
    )  # fmt: skip
    LlamaForCausalLM(config).save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    return directory


def encode(tokenizer: Any, row: dict) -> tuple[list[int], int]:
    """Token ids of one prompt-completion row and the number of prompt tokens. The prompt is
    rendered with the generation prompt (thinking off where the template knows the flag) and
    tokenized on its own, then the rest of the chat text is appended, so the ids the model learns
    from start with exactly the ids it will see at run time."""
    kwargs = {"tokenize": False, "enable_thinking": False}
    prompt = tokenizer.apply_chat_template(row["prompt"], add_generation_prompt=True, **kwargs)
    full = tokenizer.apply_chat_template(row["prompt"] + row["completion"], **kwargs)
    if not full.startswith(prompt):
        raise ValueError("The chat template does not render the prompt as a prefix of the reply.")
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    reply_ids = tokenizer(full[len(prompt) :], add_special_tokens=False)["input_ids"]
    return prompt_ids + reply_ids, len(prompt_ids)


def _loss(model: Any, ids: list[int], n_prompt: int) -> Any:
    """Mean cross-entropy over the reply tokens only (completion-only loss).

    Only the last n_reply + 1 positions go through the output layer (`logits_to_keep`): the
    vocabulary is about 152k tokens, so logits for a 1,500-token prompt alone take several GB in
    fp32 (forward, upcast and gradient) and none of them count in the loss. Position p predicts
    token p + 1, so the kept positions n_prompt - 1 .. L - 2 predict the reply tokens."""
    import torch
    import torch.nn.functional as F

    input_ids = torch.tensor([ids])
    n_reply = len(ids) - n_prompt
    logits = model(input_ids=input_ids, logits_to_keep=n_reply + 1).logits
    return F.cross_entropy(logits[0, :-1].float(), input_ids[0, n_prompt:])


def train(
    model_path: Path,
    dataset_dir: Path,
    out_dir: Path,
    config: TrainingConfig,
    *,
    max_steps: int = -1,
    cpu: bool = False,
) -> dict[str, Any]:
    """Train the adapter and return the training summary (also written to out_dir).

    A plain PyTorch + peft loop: one example per forward pass (no padding), gradients
    accumulated over batch_size x grad_accum examples per optimizer step, AdamW with a linear
    decay, loss on the reply tokens only. It replaced TRL's SFTTrainer, which was about 50x
    slower than a raw forward and backward pass on this CPU (docs/PROGRESS.md, Stage 9)."""
    import random

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

    meta = json.loads((dataset_dir / "meta.json").read_text(encoding="utf-8"))
    if is_stale(meta):
        raise DatasetStale("A prompt file changed after the dataset was built; rebuild it.")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    limit = config.train.max_length
    encoded: dict[str, list[tuple[list[int], int]]] = {}
    skipped = 0
    for split in ("train", "val"):
        rows = [encode(tokenizer, r) for r in load_rows(dataset_dir / f"{split}.jsonl")]
        kept = [r for r in rows if len(r[0]) <= limit and r[1] < len(r[0])]
        skipped += len(rows) - len(kept)
        encoded[split] = kept
    if skipped:
        log.warning("Skipped %d examples longer than %d tokens", skipped, limit)
    train_rows, val_rows = encoded["train"], encoded["val"]
    if not train_rows:
        raise ValueError("No training examples fit max_length.")

    torch.manual_seed(config.seed)
    if cpu:
        torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))  # physical cores
    # This CPU (AVX2, no bf16) trains in fp32; a GPU would load the checkpoint's own dtype.
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.float32 if cpu else "auto", attn_implementation="sdpa"
    )
    if config.train.gradient_checkpointing:  # 5.3 GB vs over 7 GB peak at 1,555 tokens
        kwargs = {"use_reentrant": False}
        model.activation_checkpointing_enable(activation_checkpointing_kwargs=kwargs)
        model.enable_input_require_grads()
    model.config.use_cache = False
    lora = LoraConfig(
        r=config.lora.rank,
        lora_alpha=config.lora.alpha,
        lora_dropout=config.lora.dropout,
        target_modules=config.lora.target_modules,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config.train.learning_rate, weight_decay=0.0)
    per_step = max(1, config.train.batch_size * config.train.grad_accum)
    steps_per_epoch = -(-len(train_rows) // per_step)
    epochs = config.train.epochs
    total = steps_per_epoch * epochs
    if max_steps > 0:  # as in transformers' Trainer, max_steps overrides the epoch count
        total = max_steps
        epochs = -(-max_steps // steps_per_epoch)
    scheduler = get_linear_schedule_with_warmup(optimizer, 0, total)

    out_dir.mkdir(parents=True, exist_ok=True)
    progress = out_dir / "progress.jsonl"
    progress.write_text("", encoding="utf-8")
    train_loss: list[float] = []
    eval_loss: list[float] = []
    step = 0
    order = list(range(len(train_rows)))
    shuffle = random.Random(config.seed)
    started = time.monotonic()
    for epoch in range(epochs):
        shuffle.shuffle(order)
        model.train()
        for start in range(0, len(order), per_step):
            if step >= total:
                break
            group = [train_rows[i] for i in order[start : start + per_step]]
            t0 = time.monotonic()
            losses = []
            for ids, n_prompt in group:
                loss = _loss(model, ids, n_prompt)
                (loss / len(group)).backward()
                losses.append(loss.item())
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            mean = sum(losses) / len(losses)
            train_loss.append(round(mean, 4))
            record = {"step": step, "of": total, "epoch": epoch + 1, "loss": round(mean, 4),
                      "examples": len(group), "seconds": round(time.monotonic() - t0, 1),
                      "elapsed": round(time.monotonic() - started, 1)}  # fmt: skip
            with progress.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            log.info("step %d/%d loss %.4f %.1fs", step, total, mean, record["seconds"])
        if val_rows:
            model.eval()
            with torch.no_grad():
                values = [_loss(model, ids, n).item() for ids, n in val_rows]
            eval_loss.append(round(sum(values) / len(values), 4))
            with progress.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"epoch": epoch + 1, "eval_loss": eval_loss[-1]}) + "\n")
        if step >= total:
            break

    model.save_pretrained(str(out_dir))
    summary = {
        "dataset_hash": meta.get("dataset_hash", ""),
        "base": str(model_path),
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "skipped_too_long": skipped,
        "steps": step,
        "seconds": round(time.monotonic() - started, 1),
        "train_loss": train_loss,
        "eval_loss": eval_loss,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the LoRA adapter.")
    parser.add_argument("--model", type=Path, required=True, help="local folder with base weights")
    parser.add_argument("--dataset", type=Path, default=DATASET_DIR)
    parser.add_argument("--out", type=Path, default=ADAPTER_DIR)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config = load_config()
    check_licence(config.base, config, "base")
    if not args.model.is_dir():
        sys.stdout.write(
            f"{args.model} is not a folder. Download the base weights first: "
            f"hf download {config.base.hf_repo} --local-dir <folder>\n"
        )
        return 2
    with local_only():
        summary = train(args.model, args.dataset, args.out, config, max_steps=args.max_steps,
                        cpu=args.cpu)  # fmt: skip
    sys.stdout.write(f"Adapter written to {args.out}: {summary['steps']} steps.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
