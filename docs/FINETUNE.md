# Fine-tuning with distillation (Stage 9)

Dev time only. Users never install any of this: the app reads plain prompt files and talks to
whatever model `GROUNDCV_MODEL` names.

The `training` extra is too large for the development container, so the recipe below needs a copy
without Docker ([CONTRIBUTING.md](../CONTRIBUTING.md#without-docker-linux-only)). Run its commands from
`backend/` (the Python project); paths such as `training/` and `tests/` are relative to it.

## What it does (amendment A1: CPU only, helper model)

There is no GPU, so the shipped model cannot be fine-tuned here (7.5B parameters in fp32 need
more than 14 GB RAM). Instead a **small helper model** is trained on this PC for the three JSON
tasks that have a held-out metric: routing (`route`, `routing_accuracy`), gap-answer parsing
(`parse_answers`, `answer_mapping_v2`) and job-post parsing (`extract_jd`, `label_agreement`).
When `GROUNDCV_HELPER_MODEL` is set, only those three prompts use it; every writing and checking
prompt stays on `gemma4:e4b`. The point is speed on CPU without losing accuracy.

- **Student:** Qwen3-0.6B (`Qwen/Qwen3-0.6B`, Ollama `qwen3:0.6b`, Apache-2.0), LoRA in fp32.
- **Teacher:** the shipped `gemma4:e4b`, run locally in Ollama (Apache-2.0).

Steps:

1. `training/generate.py` writes about 600 synthetic inputs per task with known labels
   (committed in `training/data/inputs/`); anything overlapping dev/test eval data is dropped.
2. `training/teach.py` runs 250 inputs per task through the app's real code path with the
   teacher; a reply is kept only if the schema matched, the runtime guards did not change it,
   and the outcome matches the label.
3. `training/review.py`: the owner checks a random sample (10%, at least 30 per task).
4. `training/dataset.py` builds chat examples (prompt file, wrapped variables, JSON reply);
   each must match the current prompt file, parse against its schema and fit `num_ctx` 4096.
5. `training/train.py` trains the LoRA adapter on the CPU (rank 16, alpha 32, 1 epoch to start).
6. `training/export.py` merges, converts to GGUF with llama.cpp, quantizes to Q4_K_M and imports
   it as `groundcv-ft:<dataset hash>`. Nothing is pushed.
7. `training/evaluate.py --helper` compares the shipped app with the app using the helper.

Notes from the first run (2026-12-01):

- The trainer is a plain PyTorch + peft loop (TRL's `SFTTrainer` was about 50x slower on this
  CPU). It computes logits only for the reply positions and uses gradient checkpointing, which
  gives a peak of about 5.3 GB at 1,555 tokens. A step of 8 examples takes about 150 s.
- llama.cpp's converter needs `sentencepiece` even for Qwen3's BPE tokenizer. It is in the
  `training` extra.
- `training/config.yaml` `exclude` leaves inputs out by their expected label. The owner
  excluded off-topic chat from the routing set (`route: [off_topic]`).
  `training.teach --refilter` applies it to an existing teacher file without the model; the
  review then has to be redone, because the file changed.
- Teacher keep rates: routing 207 of 250 (15 excluded), answers 215 of 250, job posts 245 of
  250. Dataset: 598 train and 74 validation examples.

Nothing leaves this PC: the teacher runs in the local Ollama under the same network guard as
`optimize/`, and the data is synthetic. Captured real sessions are not used (owner decision 4).

## Recipe (all on this PC, one model job at a time)

```bash
uv sync --extra training
ollama pull qwen3:0.6b                              # the untuned student, for comparison
uv run hf download Qwen/Qwen3-0.6B --local-dir ~/.cache/groundcv-train/qwen3-0.6b

# S9-L01: the teacher must be at least as good as the untuned student on each task.
uv run python -m training.evaluate --teacher-check gemma4:e4b

# Close the browser first. Long jobs run under a memory cap, so a runaway job cannot take the
# desktop down.
cap="systemd-run --user --scope -p MemoryMax=9G -p MemorySwapMax=0"
for t in route parse_answers extract_jd; do $cap uv run python -m training.teach --task $t --yes; done
# A stopped run: rename <task>.jsonl to <task>.partial.jsonl and add --resume.
for t in route parse_answers extract_jd; do uv run python -m training.review --task $t; done
uv run python -m training.dataset

ollama stop gemma4:e4b                              # free RAM before training
$cap uv run --extra training python -m training.train --model ~/.cache/groundcv-train/qwen3-0.6b --cpu

# llama.cpp (MIT) for the export, pinned to a release tag; only llama-quantize is built.
# cmake comes from PyPI through uvx when it is not installed (no sudo).
git clone --filter=blob:none https://github.com/ggml-org/llama.cpp ~/llama.cpp
git -C ~/llama.cpp checkout b12496
(cd ~/llama.cpp && uvx cmake -B build -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
   -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DCMAKE_BUILD_TYPE=Release &&
 uvx cmake --build build --target llama-quantize -j 2)
uv run --extra training python -m training.export --model ~/.cache/groundcv-train/qwen3-0.6b --llama-cpp ~/llama.cpp

# Close the browser (14 GB RAM), then:
uv run python -m training.evaluate --helper groundcv-ft:<hash> --gate
```

## Adoption rule (amendment A1)

The helper is adopted only if all of these hold (a new AI component stays only if the evals show it helps):

- no target metric's mean drops below the shipped app's by more than its tolerance in
  `evals/metrics.py` (routing 0.03, answers 0.03, label agreement 0.02), and no helper run is
  below the base mean by more than twice that;
- the median time per target call is at most 0.7 times the shipped app's (at least 30% faster).
  Speed counts in this decision only; gates never use timings (R48);
- the full live gate passes with `GROUNDCV_HELPER_MODEL` set, and no line fails the verifier;
- peak RAM with both models loaded stays under 14 GB.

If adopted, the owner sets `GROUNDCV_HELPER_MODEL=groundcv-ft:<hash>` locally. The shipped
setting stays empty until the weights are published with a pinned checksum (owner decision 5).
The build 8 rule (`--model`, a full replacement) is kept for reference.

## Developer capture flag (R13)

`GROUNDCV_TRAINING_CAPTURE=1` appends each model call (prompt name, messages, reply) to
`private/training/<date>.jsonl`. It works only from a source checkout whose `private/`
folder exists; an installed copy ignores it, so a release never captures anything. It is off
by default, and its data is used only with `training.dataset --include ... --local-only`.

## Checked replies from saved chats

On "My data", "Download checked replies" saves the replies you marked good or wrong. Move the file to
`private/` in the project folder, which the development container can read. This turns it into chat
examples (the conversation, then the good reply or your better answer):

```bash
docker compose run --rm dev python -m training.checked /work/groundcv/private/groundcv_checked_replies.jsonl --local-only
```

It prints counts only and writes `training/out/checked/examples.jsonl` (gitignored). A file under
`private/` needs `--local-only`. These are whole conversations, not the inputs of the three JSON
tasks above, so `training.dataset` does not use them and no training step reads them yet. They hold
your real chats: keep them on this PC, and delete the file yourself, because deleting a chat in the
app does not remove it.

<!-- results -->
## Results

Base `gemma4:e4b`, tuned `groundcv-ft:137b74376db7`, 3 runs each.

| Metric | Base runs | Tuned runs | Mean gain |
|---|---|---|---|
| routing_accuracy | 0.933, 0.933, 0.933 | 0.800, 0.800, 0.800 | -0.133 |
| answer_mapping_v2 | 0.812, 0.812, 0.812 | 0.750, 0.750, 0.750 | -0.062 |
| label_agreement | 0.922, 0.914, 0.912 | 0.878, 0.898, 0.878 | -0.032 |

Median seconds per target call: shipped 5.01, with the helper 1.86.

Peak runner RAM 9.4 GB (information). Live gate with the tuned model: not passed or not run.

**Decision: not adopted.**

- routing_accuracy drops by 0.133 (tolerance 0.03)
- answer_mapping_v2 drops by 0.062 (tolerance 0.03)
- label_agreement drops by 0.032 (tolerance 0.02)
- the full live gate did not pass with the helper set
