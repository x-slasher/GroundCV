"""Raw LoRA training speed on this CPU (Stage 9 amendment A1 benchmark, 2026-11-29).

    uv run --extra training python scripts/bench_train_speed.py sdpa 1200
    uv run --extra training python scripts/bench_train_speed.py sdpa_ckpt 1200

Times one forward and backward pass of Qwen3-0.6B with LoRA on a random sequence (loss on the
last 150 tokens, as in training). No network; reads the weights from
~/.cache/groundcv-train/qwen3-0.6b. Measured 2026-11-29: about 16 s per 1,200-token example
without gradient checkpointing and 21.6 s with it, on about 5.7 cores, while the TRL trainer
took 834 s for a 986-token example. The gap is what to investigate next.
"""

import os
import sys
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

path = os.path.expanduser("~/.cache/groundcv-train/qwen3-0.6b")
mode = sys.argv[1]
seq = int(sys.argv[2])
torch.set_num_threads(6)
kw = {"dtype": torch.float32}
if "eager" in mode:
    kw["attn_implementation"] = "eager"
else:
    kw["attn_implementation"] = "sdpa"
model = AutoModelForCausalLM.from_pretrained(path, **kw)
if "ckpt" in mode:
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
model = get_peft_model(
    model,
    LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        task_type="CAUSAL_LM",
    ),
)
model.train()
ids = torch.randint(100, 20000, (1, seq))
labels = ids.clone()
labels[:, : seq - 150] = -100  # loss on the reply only, as in training
for i in range(2):
    t = time.monotonic()
    c0 = time.process_time()
    out = model(input_ids=ids, labels=labels)
    out.loss.backward()
    wall = time.monotonic() - t
    cpu = time.process_time() - c0
    print(f"{mode} seq={seq} step{i}: {wall:.1f}s wall, {cpu / wall:.1f} cores", flush=True)
