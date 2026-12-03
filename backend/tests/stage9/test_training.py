"""Stage 9 acceptance tests S9-T01 to S9-T12 (fine-tuning with distillation, dev time only)."""

from __future__ import annotations

import io
import json
import logging
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from conversation.router import RouteReply
from core import capture
from core.config import Settings
from core.gaps import ParseReply
from core.jd import JDReply, sanitise
from core.llm import LLMSchemaError, OllamaClient, build_messages, load_prompt
from evals.prompt_evals import AnswerCase, RoutingCase, load_routing
from optimize.data import answer_variables, route_variables
from optimize.guard import local_only
from optimize.render import prompt_override
from tests.conftest import FakeLLM
from tests.stage0.helpers import Recorder, chat_reply, settings
from training import dataset, export, generate, review, teach
from training.config import LicenceRefused, Review, check_licence, load_config
from training.evaluate import decide
from training.tasks import (
    AnswerInput,
    Example,
    JDInput,
    JDRequirement,
    Outcome,
    RouteInput,
    run_input,
)

ROOT = Path(__file__).resolve().parents[2]
SITUATIONS = load_routing().situations
ITEM_SET = generate.ITEM_SETS["devops"]
APPROVE = {"intents": [{"intent": "approve", "text": "looks good", "items": [], "option": ""}]}


def route_input(message: str = "looks good", expect: list[str] | None = None) -> RouteInput:
    return RouteInput(id="r1", situation="proposals", message=message, expect=expect or ["approve"])


def answer_input(message: str = "4 yes, we ran it in production at Company A") -> AnswerInput:
    return AnswerInput(id="a1", item_set=ITEM_SET, message=message, expect={4: "yes:production"})


def answer_reply(item: int = 4, status: str = "yes", level: str = "production") -> dict:
    return {
        "answers": [{"item": item, "status": status, "level": level, "text": "4 yes, we ran it"}],
        "unmapped": [],
        "count": [],
        "count_all": False,
    }


JD_TEXT = (
    "Backend Engineer, Bluefin Labs\n\nWe build calm software.\n\n"
    "Requirements\n- Go\n- PostgreSQL\n\nNice to have\n- Redis"
)
JD_EXPECT = [
    JDRequirement(text="Go", type="must", category="skill"),
    JDRequirement(text="PostgreSQL", type="must", category="skill"),
    JDRequirement(text="Redis", type="nice", category="skill"),
]
JD_REPLY = {
    "requirements": [
        {"text": "Go", "type": "must", "category": "skill"},
        {"text": "PostgreSQL", "type": "must", "category": "skill"},
        {"text": "Redis", "type": "nice", "category": "skill"},
    ]
}


# ---------------------------------------------------------------------------


def test_s9_t01_generator_deterministic_synthetic_and_no_eval_overlap(tmp_path) -> None:
    """S9-T01: same seed, same files (the committed inputs are exactly what the generator
    writes); only synthetic names; inputs overlapping dev or test eval data are dropped and
    counted."""
    corpus = generate.eval_corpus()
    for task in generate.GENERATORS:
        first, dropped_a = generate.generate(task, 600, generate.DEFAULT_SEED, corpus)
        second, dropped_b = generate.generate(task, 600, generate.DEFAULT_SEED, corpus)
        assert [i.model_dump() for i in first] == [i.model_dump() for i in second]
        assert dropped_a == dropped_b
        generate.write(first, tmp_path / f"{task}.jsonl")
        committed = generate.OUT_DIR / f"{task}.jsonl"
        assert (tmp_path / f"{task}.jsonl").read_bytes() == committed.read_bytes(), task
        for item in first:
            text = generate.input_text(item)
            assert not corpus.overlaps(text)
            assert not re.search(r"[\w.]+@[\w.]+|\+?\d[\d ]{8,}\d", text)  # no emails or phones
    # A corpus holding one generated message drops exactly that input.
    sample, _ = generate.generate("route", 50, generate.DEFAULT_SEED, corpus)
    planted = generate.EvalCorpus(
        exact={" ".join(generate._words(sample[3].message))}, shingles=set()
    )
    kept, dropped = generate.generate("route", 50, generate.DEFAULT_SEED, planted)
    assert dropped >= 1 and sample[3].message not in [k.message for k in kept]


async def test_s9_t02_teacher_requests_use_the_runtime_path() -> None:
    """S9-T02: for each task, the teacher's messages equal build_messages(<prompt>, vars) for
    the current prompt file and the schema is the runtime's; through OllamaClient the schema
    goes in `format` with thinking off."""
    llm = FakeLLM().queue("route", APPROVE)
    llm.queue("parse_answers", answer_reply()).queue("extract_jd", JD_REPLY)
    item = route_input()
    await run_input(item, llm, SITUATIONS)
    case = RoutingCase(id="x", split="train", situation=item.situation, message=item.message,
                       expect=item.expect)  # fmt: skip
    call = llm.calls_for("route")[0]
    assert call.messages == build_messages("route", route_variables(case, SITUATIONS))
    assert call.messages[0]["content"] == load_prompt("route")
    assert call.schema is RouteReply and call.temperature == 0.0

    a = answer_input()
    await run_input(a, llm, SITUATIONS)
    acase = AnswerCase(id="x", split="train", items="s", message=a.message, expect=a.expect)
    call = llm.calls_for("parse_answers")[0]
    assert call.messages == build_messages(
        "parse_answers", answer_variables(acase, {"s": a.item_set})
    )
    assert call.schema is ParseReply

    await run_input(JDInput(id="j1", text=JD_TEXT, expect=JD_EXPECT), llm, SITUATIONS)
    call = llm.calls_for("extract_jd")[0]
    assert call.messages == build_messages("extract_jd", {"job_description": sanitise(JD_TEXT)})
    assert call.schema is JDReply

    recorder = Recorder([chat_reply(json.dumps(APPROVE))])
    client = OllamaClient(settings(), transport=recorder.transport())
    await run_input(route_input(), client, SITUATIONS)
    await client.aclose()
    body = recorder.requests[0]
    assert body["format"] == RouteReply.model_json_schema()
    assert body["think"] is False


async def test_s9_t03_code_filters_and_counts(tmp_path) -> None:
    """S9-T03: schema failure, a reply the runtime guard changes, and a reply that disagrees
    with the label are dropped; a correct reply is kept; counts per reason are reported."""
    schema_fail = await run_input(
        answer_input(), FakeLLM().queue("parse_answers", LLMSchemaError("bad")), SITUATIONS
    )
    assert schema_fail.reason == "schema" and not schema_fail.examples
    # Item 5 (Prometheus) is not mentioned in the message: the guard drops it.
    guard_reply = answer_reply()
    guard_reply["answers"].append({"item": 5, "status": "no", "text": "", "level": ""})
    guarded = await run_input(
        answer_input(), FakeLLM().queue("parse_answers", guard_reply), SITUATIONS
    )
    assert guarded.reason == "guard"
    wrong = await run_input(
        answer_input(), FakeLLM().queue("parse_answers", answer_reply(level="familiar")), SITUATIONS
    )
    assert wrong.reason == "label"
    kept = await run_input(
        answer_input(), FakeLLM().queue("parse_answers", answer_reply()), SITUATIONS
    )
    assert kept.reason == "kept" and kept.examples[0].prompt == "parse_answers"
    assert json.loads(kept.examples[0].reply)["answers"][0]["level"] == "production"
    # Routing: the teacher's schema failure makes the router fall back; it is still dropped.
    route_fail = await run_input(
        route_input(), FakeLLM().queue("route", LLMSchemaError("bad")), SITUATIONS
    )
    assert route_fail.reason == "schema"
    no_call = await run_input(route_input("stop", ["stop"]), FakeLLM(), SITUATIONS)
    assert no_call.reason == "no_call"
    # teach() writes one outcome per input and reports the counts.
    llm = FakeLLM().queue("parse_answers", answer_reply()).queue("parse_answers", guard_reply)
    llm.queue("parse_answers", answer_reply(level="used"))
    out = tmp_path / "teacher.jsonl"
    counts = await teach.teach("parse_answers", [answer_input()] * 3, llm, out)
    assert counts == Counter({"kept": 1, "guard": 1, "label": 1})
    assert len(out.read_text().splitlines()) == 3


def _outcomes(n: int) -> list[Outcome]:
    example = Example(prompt="route", messages=[], reply="{}")
    return [Outcome(task="route", input_id=f"r{i:04d}", reason="kept", examples=[example])
            for i in range(n)]  # fmt: skip


def test_s9_t04_review_sample_hold_and_dataset_gate(tmp_path) -> None:
    """S9-T04: sample size max(10%, 30); more than 5% rejected holds the set; only accepted
    sets reach the dataset."""
    cfg = Review()
    assert review.sample_size(600, cfg) == 60
    assert review.sample_size(200, cfg) == 30
    assert review.sample_size(12, cfg) == 12
    ids = review.sample_ids(_outcomes(400), cfg, seed=9)
    assert len(ids) == 40 and ids == review.sample_ids(_outcomes(400), cfg, seed=9)
    state = review.ReviewState("route", "h", ids, {i: "accept" for i in ids})
    assert review.status(state, cfg, "h") == "accepted"
    state.decisions[ids[0]] = state.decisions[ids[1]] = "reject"  # 2 of 40 = 5%: still fine
    assert review.status(state, cfg, "h") == "accepted"
    state.decisions[ids[2]] = "reject"  # 3 of 40 > 5%
    assert review.status(state, cfg, "h") == "held"
    assert review.status(state, cfg, "other") == "stale"
    del state.decisions[ids[3]]
    assert review.status(state, cfg, "h") == "incomplete"

    teacher_dir, review_dir = tmp_path / "teacher", tmp_path / "review"
    teacher_dir.mkdir()
    for task in ("route", "parse_answers"):
        (teacher_dir / f"{task}.jsonl").write_text(
            "".join(o.model_dump_json() + "\n" for o in _outcomes(40))
        )
    h = review.file_hash(teacher_dir / "route.jsonl")
    route_ids = review.sample_ids(_outcomes(40), cfg, 9)
    review.save_state(
        review.ReviewState("route", h, route_ids, dict.fromkeys(route_ids, "accept")), review_dir
    )
    held_ids = route_ids
    bad = dict.fromkeys(held_ids, "reject")
    review.save_state(review.ReviewState("parse_answers", h, held_ids, bad), review_dir)
    examples, held = dataset.collect(
        ["route", "parse_answers", "extract_jd"], teacher_dir, review_dir
    )
    assert len(examples) == 40
    assert held == {"parse_answers": "review held", "extract_jd": "no teacher file"}


async def test_s9_t05_capture_flag(tmp_path, monkeypatch, caplog) -> None:
    """S9-T05: off by default (nothing written anywhere); on, writes only to
    private/training/; ignored without private/ (an installed copy); logs hold no content."""
    assert Settings().training_capture is False
    source = tmp_path / "checkout"
    (source / "private").mkdir(parents=True)
    monkeypatch.setattr(capture, "SOURCE_ROOT", source)

    async def one_call(s: Settings) -> None:
        recorder = Recorder([chat_reply(json.dumps(APPROVE))])
        client = OllamaClient(s, transport=recorder.transport())
        await run_input(route_input("SECRET-CV-TEXT looks good"), client, SITUATIONS)
        await client.aclose()

    await one_call(settings())
    assert list(source.rglob("*.jsonl")) == []
    caplog.set_level(logging.INFO)
    await one_call(settings(training_capture=True))
    files = list(source.rglob("*.jsonl"))
    assert len(files) == 1 and files[0].parent == source / "private" / "training"
    line = json.loads(files[0].read_text().splitlines()[0])
    assert line["prompt"] == "route" and "SECRET-CV-TEXT" in line["messages"][1]["content"]
    assert "SECRET-CV-TEXT" not in caplog.text
    installed = tmp_path / "site-packages"
    installed.mkdir()
    monkeypatch.setattr(capture, "SOURCE_ROOT", installed)
    await one_call(settings(training_capture=True))
    assert list(installed.rglob("*")) == []


def _example(prompt: str = "route", reply: dict | None = None, user: str = "looks good") -> Example:
    messages = build_messages(
        prompt,
        {"session": "s", "recent": "(none)", "user_message": user} if prompt == "route" else
        {"job_description": user},
    )  # fmt: skip
    return Example(prompt=prompt, messages=messages, reply=json.dumps(reply or APPROVE))


def test_s9_t06_dataset_private_budget_hash_and_staleness(tmp_path, monkeypatch) -> None:
    """S9-T06: refuses private/ paths unless --local-only; drops examples over num_ctx;
    stores the prompt-file hashes; a prompt edit marks the dataset stale."""
    private_file = dataset.PRIVATE_DIR / "training" / "2026-01-01.jsonl"
    with pytest.raises(dataset.PrivatePathRefused):
        dataset.check_include(private_file, local_only=False)
    dataset.check_include(private_file, local_only=True)  # allowed when training stays here
    dataset.check_include(tmp_path / "synthetic.jsonl", local_only=False)
    assert dataset.main(["--include", str(private_file)]) == 2

    huge = _example("extract_jd", JD_REPLY, user="word " * 6000)
    result = dataset.build([_example(), huge], tmp_path)
    assert result.train + result.val == 1 and result.dropped == Counter({"too_long": 1})
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert set(meta["prompt_hashes"]) == {"route", "parse_answers", "extract_jd"}
    assert not dataset.is_stale(meta)
    with prompt_override("route", load_prompt("route") + "\n- A new rule.\n"):
        assert dataset.is_stale(meta)


def test_s9_t07_dataset_lines_are_valid_chat_examples(tmp_path) -> None:
    """S9-T07: system text equals the current prompt file byte for byte and the assistant
    text parses against the task's schema; others are dropped."""
    stale = _example()
    stale.messages[0]["content"] += " (old wording)"
    bad_schema = _example(reply={"intents": "nope"})
    dataset.build(
        [_example(), _example("extract_jd", JD_REPLY, JD_TEXT), stale, bad_schema], tmp_path
    )
    lines = [json.loads(x) for name in ("train", "val")
             for x in (tmp_path / f"{name}.jsonl").read_text().splitlines()]  # fmt: skip
    assert len(lines) == 2
    schemas = {load_prompt("route"): RouteReply, load_prompt("extract_jd"): JDReply}
    for line in lines:
        system, _user, assistant = line["messages"]
        assert system["role"] == "system" and system["content"] in schemas
        assert assistant["role"] == "assistant"
        schemas[system["content"]].model_validate_json(assistant["content"])
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["dropped"] == {"stale_prompt": 1, "schema": 1}


@pytest.mark.needs_training
def test_s9_t08_train_two_steps_on_tiny_model_offline(tmp_path) -> None:
    """S9-T08: train.py runs 2 steps on a tiny random model on CPU with the network guard on
    (no connection at all) and writes an adapter and a loss file."""
    from training.train import build_tiny_model, train

    examples = [_example(user=f"looks good {i}") for i in range(8)]
    dataset.build(examples, tmp_path / "ds")
    texts = [m["content"] for e in examples for m in e.messages] + [e.reply for e in examples]
    model = build_tiny_model(tmp_path / "model", texts)
    with local_only():
        summary = train(model, tmp_path / "ds", tmp_path / "adapter", load_config(),
                        max_steps=2, cpu=True)  # fmt: skip
    assert summary["steps"] == 2 and summary["train_loss"]
    assert (tmp_path / "adapter" / "adapter_model.safetensors").is_file()
    saved = json.loads((tmp_path / "adapter" / "training_summary.json").read_text())
    assert saved["dataset_hash"] and saved["train_loss"] == summary["train_loss"]


@pytest.mark.needs_training
def test_reply_only_logits_loss_matches_full_labels_loss(tmp_path) -> None:
    """The trainer's loss (logits only for the reply positions) equals the library's
    completion-only loss computed from full logits with the prompt masked out."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from training.train import _loss, build_tiny_model, encode

    example = _example(user="looks good to me")
    texts = [m["content"] for m in example.messages] + [example.reply]
    path = build_tiny_model(tmp_path / "model", texts)
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
    reply = {"role": "assistant", "content": example.reply}
    row = {"prompt": example.messages, "completion": [reply]}
    ids, n_prompt = encode(tokenizer, row)
    assert 0 < n_prompt < len(ids)
    input_ids = torch.tensor([ids])
    labels = input_ids.clone()
    labels[:, :n_prompt] = -100
    with torch.no_grad():
        expected = model(input_ids=input_ids, labels=labels).loss
        got = _loss(model, ids, n_prompt)
    assert torch.allclose(got, expected, atol=1e-6)


def test_s9_t09_export_commands_modelfile_and_never_push(tmp_path) -> None:
    """S9-T09: conversion, quantize and `ollama create` commands; a Modelfile with the base
    template, num_ctx 4096 and no fixed temperature; `ollama push` is refused."""
    config = load_config()
    cmds = export.commands(config, Path("/opt/llama.cpp"), tmp_path, "groundcv-ft:abc")
    assert cmds[0][1].endswith("convert_hf_to_gguf.py") and "--outtype" in cmds[0]
    assert cmds[1][0].endswith("llama-quantize") and cmds[1][-1] == "Q4_K_M"
    assert cmds[2][:3] == ["ollama", "create", "groundcv-ft:abc"]
    base = ('# Modelfile generated by "ollama show"\nFROM /models/blobs/sha256-abc\n'
            'TEMPLATE """{{ .Prompt }}"""\nRENDERER gemma4-small\nPARSER gemma4\n'
            "PARAMETER temperature 1\nPARAMETER num_ctx 8192\n"
            'LICENSE """Apache"""\n')  # fmt: skip
    text = export.modelfile(base, "model-Q4_K_M.gguf")
    assert text.startswith("FROM ./model-Q4_K_M.gguf\n")
    assert 'TEMPLATE """{{ .Prompt }}"""' in text and "RENDERER gemma4-small" in text
    assert "temperature" not in text and text.count("num_ctx") == 1 and "num_ctx 4096" in text
    ran: list[list[str]] = []
    export.run(cmds, runner=lambda cmd, check: ran.append(cmd))
    assert ran == cmds
    with pytest.raises(export.PushRefused):
        export.run([["ollama", "push", "groundcv-ft:abc"]], runner=lambda cmd, check: None)
    source = (ROOT / "training" / "export.py").read_text()
    assert '"push"' not in source.replace('("push", "cp")', "")


def test_s9_t10_adoption_rule() -> None:
    """S9-T10: adopt on +0.06 on one target with nothing else dropping; reject on +0.04, a
    tuned run below the base mean, another target dropping 0.04, a failed live gate, a
    verifier failure and peak RAM over the limit."""
    base = [0.80, 0.80, 0.80]
    flat = (base, base)
    ok = {"routing_accuracy": (base, [0.86, 0.86, 0.86]), "answer_mapping_v2": flat,
          "label_agreement": flat}  # fmt: skip
    good = {"live_gate_passed": True, "verifier_failures": 0, "peak_ram_gb": 7.0}
    assert decide(ok, **good).adopt
    small = {**ok, "routing_accuracy": (base, [0.84, 0.84, 0.84])}
    assert not decide(small, **good).adopt
    low_run = {**ok, "routing_accuracy": (base, [0.95, 0.95, 0.78])}
    assert not decide(low_run, **good).adopt
    drop = {**ok, "label_agreement": (base, [0.76, 0.76, 0.76])}
    d = decide(drop, **good)
    assert not d.adopt and any("label_agreement drops" in r for r in d.reasons)
    assert not decide(ok, **{**good, "live_gate_passed": False}).adopt
    assert not decide(ok, **{**good, "verifier_failures": 1}).adopt
    assert not decide(ok, **{**good, "peak_ram_gb": 14.2}).adopt


def test_s9_t11_app_never_imports_the_training_stack() -> None:
    """S9-T11: importing the app leaves no torch, transformers, peft, trl or datasets in
    sys.modules, and no runtime file imports them or the training package."""
    code = (
        "import sys, core.cli, core.tools, conversation.engine, api.app, core.app_context\n"
        "bad = ('torch', 'transformers', 'peft', 'trl', 'datasets', 'training')\n"
        "print(','.join(sorted(m for m in sys.modules if m.split('.')[0] in bad)))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-400:]
    assert out.stdout.strip() == ""
    pattern = re.compile(
        r"^\s*(import|from)\s+(torch|transformers|peft|trl|datasets|training)\b", re.M
    )
    users = [str(p.relative_to(ROOT)) for folder in ("core", "conversation", "api")
             for p in (ROOT / folder).rglob("*.py") if pattern.search(p.read_text())]  # fmt: skip
    assert users == []


def test_s9_t12_licences(monkeypatch) -> None:
    """S9-T12: the licence check passes with the training extra installed, and a base or
    teacher licence outside the allowed list stops the scripts."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import check_licenses

    assert check_licenses.check() == []
    config = load_config()
    check_licence(config.base, config, "base")  # Apache-2.0
    bad = config.base.model_copy(update={"licence": "Gemma Terms of Use"})
    with pytest.raises(LicenceRefused):
        check_licence(bad, config, "base")
    check_licence(config.teacher, config, "teacher")  # gemma4:e4b, Apache-2.0
    unrecorded = config.teacher.model_copy(update={"licence": ""})
    with pytest.raises(LicenceRefused):
        check_licence(unrecorded, config, "teacher")
    from training import train as train_module

    monkeypatch.setattr(
        train_module, "load_config",
        lambda: config.model_copy(update={"base": bad}),
    )  # fmt: skip
    with pytest.raises(LicenceRefused):
        train_module.main(["--model", "/nonexistent"])
    # teach refuses before any model call when the teacher licence is missing.
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(
        teach, "load_config", lambda: config.model_copy(update={"teacher": unrecorded})
    )
    with pytest.raises(LicenceRefused):
        teach.main(["--task", "route", "--teacher", "some-model:27b", "--yes"])


def test_s9_teach_estimate_and_confirmation(monkeypatch) -> None:
    """S9 build 2: teach prints an estimate and runs nothing without a yes."""
    config = load_config()
    licensed = config.model_copy(  # no exclusions here: every input needs a model call
        update={
            "teacher": config.teacher.model_copy(update={"licence": "Apache-2.0"}),
            "exclude": {},
        }
    )
    monkeypatch.setattr(teach, "load_config", lambda: licensed)
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)

    def factory(*_a: object) -> None:
        raise AssertionError("no model client without a yes")

    code = teach.main(["--task", "route", "--teacher", "t:1", "--limit", "5"],
                      llm_factory=factory, ask=lambda _q: "n")  # fmt: skip
    assert code == 1 and "about 5 model calls" in out.getvalue()
    assert "Nothing run" in out.getvalue()


async def test_s9_t13_helper_model_serves_only_the_three_json_prompts() -> None:
    """S9-T13 (amendment A1): with GROUNDCV_HELPER_MODEL set, only route, parse_answers and
    extract_jd go to the helper; with it empty, or on a client built for a named model, every
    call uses that model."""
    replies = [chat_reply(json.dumps(APPROVE)), chat_reply('{"ok": true, "word": "x"}')]
    from tests.stage0.helpers import Ping

    recorder = Recorder(list(replies))
    client = OllamaClient(settings(helper_model="groundcv-ft:abc"), transport=recorder.transport())
    await client.chat("route", build_messages("route", {"user_message": "hi"}), RouteReply)
    await client.chat("ping", build_messages("ping", {"word": "x"}), Ping)
    await client.aclose()
    assert [r["model"] for r in recorder.requests] == ["groundcv-ft:abc", "gemma4:e4b"]
    assert client.model_for("parse_answers") == client.model_for("extract_jd") == "groundcv-ft:abc"
    for name in ("reply", "draft_addition", "verify_line", "cover_letter", "career"):
        assert client.model_for(name) == "gemma4:e4b"
    plain = OllamaClient(settings())
    teacher = OllamaClient(settings(helper_model="groundcv-ft:abc"), model="gemma4:e4b")
    assert plain.model_for("route") == "gemma4:e4b" and teacher.model_for("route") == "gemma4:e4b"
    await plain.aclose()
    await teacher.aclose()


def test_s9_t14_helper_adoption_rule() -> None:
    """S9-T14 (amendment A1): adopt when every metric is within its tolerance and the helper is
    35% faster; reject when only 20% faster, when a metric drops past its tolerance, on a failed
    live gate, a verifier failure and RAM over the limit."""
    from training.evaluate import decide_helper

    base = [0.90, 0.90, 0.90]
    near = {"routing_accuracy": (base, [0.88, 0.89, 0.88]),
            "answer_mapping_v2": (base, [0.90, 0.88, 0.89]),
            "label_agreement": (base, [0.89, 0.89, 0.90])}  # fmt: skip
    good = {"base_seconds": 4.0, "helper_seconds": 2.6, "live_gate_passed": True,
            "verifier_failures": 0, "peak_ram_gb": 8.6}  # fmt: skip
    assert decide_helper(near, **good).adopt
    slow = decide_helper(near, **{**good, "helper_seconds": 3.2})
    assert not slow.adopt and any("ratio" in r for r in slow.reasons)
    drop = {**near, "label_agreement": (base, [0.87, 0.87, 0.87])}  # 0.03 > tolerance 0.02
    assert not decide_helper(drop, **good).adopt
    assert not decide_helper(near, **{**good, "live_gate_passed": False}).adopt
    assert not decide_helper(near, **{**good, "verifier_failures": 2}).adopt
    assert not decide_helper(near, **{**good, "peak_ram_gb": 14.0}).adopt


async def test_s9_teach_resume_keeps_labelled_inputs(tmp_path) -> None:
    """S9 build 2 (--resume): outcomes of a stopped run are kept as they are, only missing input
    ids are labelled, a broken last line is dropped, and the partial file is removed."""
    inputs = [answer_input().model_copy(update={"id": f"a{i}"}) for i in range(4)]
    old = [Outcome(task="parse_answers", input_id=i, reason="label") for i in ("a0", "a2", "zz")]
    partial = tmp_path / "parse_answers.partial.jsonl"
    partial.write_text("".join(o.model_dump_json() + "\n" for o in old) + '{"task": "pa')
    done = teach.load_done(partial, inputs)
    assert [o.input_id for o in done] == ["a0", "a2"]  # "zz" is not an input, the tail is broken
    llm = FakeLLM().queue("parse_answers", answer_reply()).queue("parse_answers", answer_reply())
    out = tmp_path / "parse_answers.jsonl"
    counts = await teach.teach("parse_answers", inputs, llm, out, done)
    assert counts == Counter({"kept": 2, "label": 2})
    assert len(llm.calls) == 2
    ids = [json.loads(line)["input_id"] for line in out.read_text().splitlines()]
    assert sorted(ids) == ["a0", "a1", "a2", "a3"]


def test_s9_teach_resume_main(tmp_path, monkeypatch) -> None:
    """S9 build 2 (--resume): the estimate counts only the missing inputs, and the partial file
    is removed after the run."""
    inputs = [answer_input().model_copy(update={"id": f"a{i}"}) for i in range(4)]
    partial = tmp_path / "parse_answers.partial.jsonl"
    partial.write_text(
        "".join(
            Outcome(task="parse_answers", input_id=i, reason="label").model_dump_json() + "\n"
            for i in ("a0", "a2")
        )
    )
    monkeypatch.setattr(teach, "TEACHER_DIR", tmp_path)
    monkeypatch.setattr(teach, "load_inputs", lambda _t: inputs)
    config = load_config()
    licensed = config.model_copy(
        update={"teacher": config.teacher.model_copy(update={"licence": "Apache-2.0"})}
    )
    monkeypatch.setattr(teach, "load_config", lambda: licensed)
    stdout = io.StringIO()
    monkeypatch.setattr(sys, "stdout", stdout)
    fake = FakeLLM().queue("parse_answers", answer_reply()).queue("parse_answers", answer_reply())
    code = teach.main(
        ["--task", "parse_answers", "--teacher", "t:1", "--resume", "--yes"],
        llm_factory=lambda *_a: fake,
    )
    assert code == 0 and "2 inputs to label (2 already labelled, kept)" in stdout.getvalue()
    assert not partial.exists() and len(fake.calls) == 2


async def test_s9_teach_exclude_off_topic(tmp_path, monkeypatch) -> None:
    """S9 build 2 (owner, 2026-12-01): route inputs whose expected labels are all excluded
    (off_topic) are written as "excluded" without a model call, and --refilter marks them in an
    existing teacher file without running the model (the file hash changes, so the review is
    redone)."""
    assert load_config().exclude == {"route": ["off_topic"]}
    off = route_input("Tell me a fun fact about octopuses", ["off_topic"])
    other = route_input("stop", ["stop"])
    mixed = route_input("hi, and the weather?", ["off_topic", "answer[*]"])
    assert teach.is_excluded(off, ["off_topic"])
    assert not teach.is_excluded(mixed, ["off_topic"]) and not teach.is_excluded(off, [])
    assert not teach.is_excluded(answer_input(), ["off_topic"])
    llm = FakeLLM()
    out = tmp_path / "route.jsonl"
    counts = await teach.teach("route", [off, other], llm, out, excluded=["off_topic"])
    assert counts == Counter({"excluded": 1, "no_call": 1}) and llm.calls == []

    path = tmp_path / "teacher" / "route.jsonl"
    path.parent.mkdir()
    off_kept = off.model_copy(update={"id": "r0001"})
    keep = other.model_copy(update={"id": "r0002"})
    path.write_text(
        "".join(
            Outcome(task="route", input_id=i, reason="kept").model_dump_json() + "\n"
            for i in ("r0001", "r0002")
        )
    )
    before = review.file_hash(path)
    monkeypatch.setattr(teach, "TEACHER_DIR", path.parent)
    monkeypatch.setattr(teach, "load_inputs", lambda _t: [off_kept, keep])
    config = load_config()
    licensed = config.model_copy(
        update={"teacher": config.teacher.model_copy(update={"licence": "Apache-2.0"})}
    )
    monkeypatch.setattr(teach, "load_config", lambda: licensed)
    stdout = io.StringIO()
    monkeypatch.setattr(sys, "stdout", stdout)

    def factory(*_a: object) -> None:
        raise AssertionError("--refilter never builds a model client")

    assert teach.main(["--task", "route", "--refilter"], llm_factory=factory) == 0
    reasons = [json.loads(line)["reason"] for line in path.read_text().splitlines()]
    assert reasons == ["excluded", "kept"] and "marked 1 input(s)" in stdout.getvalue()
    assert review.file_hash(path) != before


def test_s9_t09_export_runs_offline(tmp_path, monkeypatch) -> None:
    """S9-T09 (hard rule 5 spirit, dev time): the merge runs under the network guard and the
    converter inherits HF_HUB_OFFLINE, so the export fetches nothing."""
    import socket

    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "training_summary.json").write_text('{"dataset_hash": "abc"}')
    seen: dict = {}

    def merge(base, adapter_dir, out):  # type: ignore[no-untyped-def]
        seen["offline"] = os.environ.get("HF_HUB_OFFLINE")
        with pytest.raises(ConnectionRefusedError):
            socket.create_connection(("example.com", 443), timeout=1)

    monkeypatch.setattr(export, "merge", merge)
    monkeypatch.setattr(export, "base_modelfile", lambda tag: "FROM x\n")
    monkeypatch.setattr(
        export, "run", lambda cmds: seen.update(env=os.environ.get("HF_HUB_OFFLINE"))
    )
    for name in export.OFFLINE_ENV:
        monkeypatch.delenv(name, raising=False)
    args = ["--model", str(tmp_path), "--adapter", str(adapter), "--llama-cpp", str(tmp_path)]
    assert export.main([*args, "--out", str(tmp_path / "out")]) == 0
    assert seen == {"offline": "1", "env": "1"}


def test_s9_l03_report_exists_before_the_internal_gate(tmp_path, monkeypatch) -> None:
    """S9 build 8 (found 2026-12-01): the Stage 9 live tests read the evaluation report, so
    `training.evaluate --gate` writes a provisional report (gate not passed) before running the
    live gate, then the final one with the gate's result. Before this fix the gate run inside
    the evaluation could never pass."""
    from training import evaluate

    report_path = tmp_path / "stage9_finetune.json"
    monkeypatch.setattr(evaluate, "REPORT_PATH", report_path)
    monkeypatch.setattr(evaluate, "write_doc", lambda report: None)
    runs = {
        "routing_accuracy": ([0.9] * 3, [0.9] * 3),
        "answer_mapping_v2": ([0.8] * 3, [0.8] * 3),
        "label_agreement": ([0.9] * 3, [0.9] * 3),
    }

    async def fake_runs(run_once, n):  # type: ignore[no-untyped-def]
        return runs

    monkeypatch.setattr(evaluate, "collect_runs", fake_runs)
    seen: dict = {}

    def gate(model: str, variable: str) -> tuple[bool, int]:
        seen["provisional"] = json.loads(report_path.read_text())
        return True, 0

    monkeypatch.setattr(evaluate, "run_live_gate", gate)
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    assert evaluate.main(["--helper", "groundcv-ft:abc", "--gate"]) == 0
    provisional = seen["provisional"]
    assert provisional["tuned"] == "groundcv-ft:abc"
    assert provisional["live_gate_passed"] is False and provisional["decision"]["adopt"] is False
    final = json.loads(report_path.read_text())
    assert final["live_gate_passed"] is True
