"""Stage 8 eval sets and metrics: S8-T01, S8-T02, S8-T03."""

from __future__ import annotations

from collections import Counter

import pytest

from conversation.router import Intent, merge_answers
from core.llm_fake import FakeLLM
from evals.metrics import metric_for
from evals.prompt_evals import (
    SPLITS,
    RoutingCase,
    gap_items,
    load_answers,
    load_routing,
    parse_expect,
    run_answers,
    run_routing,
    score_answers,
    score_routing,
)
from optimize.data import SplitRefused, load_split


def _split_ok(counts: Counter, total: int) -> bool:
    shares = {"train": 0.5, "dev": 0.25, "test": 0.25}
    return all(abs(counts[s] - shares[s] * total) <= 1 for s in SPLITS)


def test_s8_t01_eval_files_load_and_validate() -> None:
    """S8-T01: every case has a known intent or item, ids are unique, and the fixed split is
    50/25/25 within one case with disjoint ids."""
    routing = load_routing()
    ids = [c.id for c in routing.cases]
    assert len(ids) == len(set(ids)) and len(ids) >= 110
    for case in routing.cases:
        assert case.situation in routing.situations, case.id
        assert case.expect, case.id
        for label in case.expect:
            name = parse_expect(label).split("[")[0].split("=")[0]
            assert name in Intent.model_fields["intent"].annotation.__args__, (case.id, label)
    assert _split_ok(Counter(c.split for c in routing.cases), len(routing.cases))

    answers = load_answers()
    ids = [c.id for c in answers.cases]
    assert len(ids) == len(set(ids)) and len(ids) >= 55
    for case in answers.cases:
        item_set = answers.item_sets[case.items]
        numbers = {i.number for i in item_set.items}
        assert set(case.expect) <= numbers, case.id
        for label in case.expect.values():
            status, _, level = label.partition(":")
            assert status in ("yes", "no", "skip"), case.id
            assert level in ("", "-", "familiar", "used", "production", "led"), case.id
        if case.count != "all":
            assert set(case.count) <= {o.number for o in item_set.others}, case.id
    assert _split_ok(Counter(c.split for c in answers.cases), len(answers.cases))
    for data in (routing, answers):
        by_split = {s: {c.id for c in data.cases if c.split == s} for s in SPLITS}
        assert not (by_split["train"] & by_split["dev"] or by_split["train"] & by_split["test"])
        assert not by_split["dev"] & by_split["test"]
    # The 5 Stage 3 messages are part of the answer set.
    assert {"a01", "a02", "a03", "a04", "a05"} <= set(ids)
    assert metric_for("routing_accuracy").tolerance == 0.03
    assert metric_for("answer_mapping_v2").tolerance == 0.03


def _route_reply(*intents: tuple[str, list[int], str]) -> dict:
    return {
        "intents": [
            {"intent": name, "text": "part", "items": items, "option": option}
            for name, items, option in intents
        ]
    }


async def test_s8_t02_routing_metric_scores_fake_outputs() -> None:
    """S8-T02 (routing): exact match, a wrong item number and an extra intent."""
    data = load_routing()
    case = next(c for c in data.cases if c.id == "r026")  # answer[10] + question
    for reply, ok in (
        (_route_reply(("answer", [10], ""), ("question", [], "")), True),
        (_route_reply(("answer", [11], ""), ("question", [], "")), False),
        (_route_reply(("answer", [10], ""), ("question", [], ""), ("email", [], "")), False),
        (_route_reply(("question", [], ""), ("answer", [10], "")), False),  # order matters
    ):
        llm = FakeLLM().queue("route", reply)
        result = await run_routing(llm, [case], data.situations)
        assert result.results[0].ok is ok, reply
    fmt = next(c for c in data.cases if c.id == "r097")  # choose_format=pdf
    llm = FakeLLM().queue("route", _route_reply(("choose_format", [], "PDF")))
    assert (await run_routing(llm, [fmt], data.situations)).results[0].ok
    llm = FakeLLM().queue("route", _route_reply(("choose_format", [], "docx")))
    assert not (await run_routing(llm, [fmt], data.situations)).results[0].ok
    # Code-decided cases make no model call and still count.
    stop = next(c for c in data.cases if c.id == "r004")
    llm = FakeLLM()
    assert (await run_routing(llm, [stop], data.situations)).results[0].ok
    assert llm.calls == []


def test_s8_t02_routing_labels_and_merged_answer_items() -> None:
    """S8-T02 support: split answer parts merge into one answer that keeps their numbers."""
    case = RoutingCase(
        id="x", split="test", situation="results", message="m", expect=["answer[12,10]"]
    )
    merged = merge_answers(
        [Intent(intent="answer", items=[10]), Intent(intent="skip", items=[12])], "m"
    )
    assert score_routing(case, merged)
    assert merged[0].text == "m"
    any_items = RoutingCase(
        id="y", split="test", situation="followup", message="m", expect=["answer[*]"]
    )
    assert score_routing(any_items, [Intent(intent="answer", items=[10])])
    assert score_routing(any_items, [Intent(intent="answer")])
    assert not score_routing(any_items, [Intent(intent="question")])
    with pytest.raises(ValueError):
        parse_expect("Answer[1")


def _answer(item: int, status: str = "yes", level: str = "", text: str = "") -> dict:
    return {
        "item": item,
        "status": status,
        "kind": "work",
        "where": "",
        "what": "",
        "scale": "",
        "when": "",
        "level": level,
        "text": text,
    }


async def test_s8_t02_answer_metric_scores_fake_outputs() -> None:
    """S8-T02 (answers): exact match, a wrong level, an untouched item filled in, counts."""
    answers = load_answers()
    case = next(c for c in answers.cases if c.id == "a04")  # 9 yes:led, 10 no
    message = case.message
    good = {
        "answers": [
            _answer(9, "yes", "led", "I led a team of three engineers at Company B (that's 9)"),
            _answer(10, "no", "", "Never used Kafka."),
        ],
        "unmapped": [],
        "count": [],
        "count_all": False,
    }
    llm = FakeLLM().queue("parse_answers", good)
    assert (await run_answers(llm, [case], answers.item_sets)).results[0].ok
    wrong_level = {**good, "answers": [_answer(9, "yes", "used", message), good["answers"][1]]}
    llm = FakeLLM().queue("parse_answers", wrong_level)
    assert not (await run_answers(llm, [case], answers.item_sets)).results[0].ok

    _, others = gap_items(answers.item_sets["reference"])
    extra = {"items": {9: ("yes", "led"), 10: ("no", ""), 12: ("no", "")}, "count": []}
    assert not score_answers(case, extra, others)  # an untouched item filled in
    exact = {"items": {9: ("yes", "led"), 10: ("no", "")}, "count": []}
    assert score_answers(case, exact, others)
    assert not score_answers(case, {**exact, "count": [13]}, others)

    counted = next(c for c in answers.cases if c.id == "a13")  # count all, 12 no
    reply = {
        "answers": [_answer(12, "no", "", "12 no")],
        "unmapped": [],
        "count": [],
        "count_all": True,
    }
    llm = FakeLLM().queue("parse_answers", reply)
    result = await run_answers(llm, [counted], answers.item_sets)
    assert result.results[0].ok
    items, others = gap_items(answers.item_sets["reference"])
    assert [o.number for o in others] == [13, 14] and len(items) == 4


def test_s8_t03_optimizer_loader_refuses_test() -> None:
    """S8-T03: the optimizer's loader returns only train and dev; test raises."""
    for prompt in ("route", "parse_answers"):
        loaded = load_split(prompt, ["train", "dev"])
        assert loaded and {e.split for e in loaded} == {"train", "dev"}
        with pytest.raises(SplitRefused):
            load_split(prompt, ["test"])
        with pytest.raises(SplitRefused):
            load_split(prompt, ["train", "test"])
    route = load_split("route", ["train"])[0]
    assert set(route.variables) == {"session", "recent", "user_message"}
    answers = load_split("parse_answers", ["dev"])[0]
    assert set(answers.variables) == {"items", "questions", "user_message"}
