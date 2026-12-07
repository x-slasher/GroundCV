"""S11-T11: the Stage 11 eval cases load with the existing loaders and are well formed."""

from __future__ import annotations

import re
import typing

import yaml

from conversation.router import IntentName
from evals.prompt_evals import (
    ANSWERS_PATH,
    ROUTING_PATH,
    load_answers,
    load_routing,
    parse_expect,
)

ROUTING_S11 = ROUTING_PATH.with_name("cases_s11.yaml")
ANSWERS_S11 = ANSWERS_PATH.with_name("cases_s11.yaml")
ROUTING_S11B = ROUTING_PATH.with_name("cases_s11b.yaml")
ANSWERS_S11B = ANSWERS_PATH.with_name("cases_s11b.yaml")
INTENTS = set(typing.get_args(IntentName))


def _has_draft_flag(path) -> bool:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return isinstance(data.get("draft"), bool)


ANSWER_LABEL = re.compile(r"^(yes|no|skip)(:(production|led|used|familiar|-))?$")


def test_s11_t11_routing_cases_are_well_formed() -> None:
    """S11-T11 (routing): at least 60 cases, unique ids not used in cases.yaml, known
    situations, split test, valid labels with known intents; a `draft` flag is present."""
    old, new = load_routing(ROUTING_PATH), load_routing(ROUTING_S11)
    ids = [c.id for c in new.cases]
    assert len(ids) >= 60
    assert len(set(ids)) == len(ids)
    assert not set(ids) & {c.id for c in old.cases}
    assert new.situations == old.situations
    for case in new.cases:
        assert case.split == "test", case.id
        assert case.situation in new.situations, case.id
        assert case.message.strip() and case.expect, case.id
        for label in case.expect:
            intent = parse_expect(label).split("[")[0].split("=")[0]
            assert intent in INTENTS, (case.id, label)
    assert _has_draft_flag(ROUTING_S11)  # true until the owner's review (Stage 11 human check)


def test_s11_t11_answer_cases_are_well_formed() -> None:
    """S11-T11 (answers): at least 40 cases, unique ids not used in cases.yaml, known item
    sets, split test, labels name real items with a valid status and level, counted items are
    "other" items; a `draft` flag is present."""
    old, new = load_answers(ANSWERS_PATH), load_answers(ANSWERS_S11)
    ids = [c.id for c in new.cases]
    assert len(ids) >= 40
    assert len(set(ids)) == len(ids)
    assert not set(ids) & {c.id for c in old.cases}
    for name, item_set in old.item_sets.items():
        assert new.item_sets[name] == item_set  # copied unchanged
    for case in new.cases:
        assert case.split == "test", case.id
        item_set = new.item_sets[case.items]
        gaps = {i.number for i in item_set.items}
        others = {i.number for i in item_set.others}
        assert case.expect or case.count, case.id
        for number, label in case.expect.items():
            assert number in gaps, (case.id, number)
            assert ANSWER_LABEL.match(label), (case.id, label)
        if case.count != "all":
            assert set(case.count) <= others, case.id
    assert _has_draft_flag(ANSWERS_S11)  # true until the owner's review (Stage 11 human check)


def test_s11_reviewed_cases_join_the_test_split(tmp_path) -> None:
    """S11 build 7 (after the owner's review): the eval runner's full sets are cases.yaml plus
    every added file marked `draft: false`, test split only; a file still in draft is left
    out; an added file whose shared situations or item sets differ is refused."""
    from evals.prompt_evals import full_answers, full_routing

    routing, answers = full_routing(), full_answers()
    old_r, new_r = load_routing(ROUTING_PATH), load_routing(ROUTING_S11)
    old_a, new_a = load_answers(ANSWERS_PATH), load_answers(ANSWERS_S11)
    fresh_r, fresh_a = load_routing(ROUTING_S11B), load_answers(ANSWERS_S11B)
    assert not new_r.draft and not new_a.draft  # reviewed 2026-12-06
    assert not fresh_r.draft and not fresh_a.draft  # reviewed 2026-12-07
    assert [c.id for c in routing.cases] == [
        c.id for c in old_r.cases + new_r.cases + fresh_r.cases
    ]
    assert [c.id for c in answers.cases] == [
        c.id for c in old_a.cases + new_a.cases + fresh_a.cases
    ]
    assert set(answers.item_sets) == (
        set(old_a.item_sets) | set(new_a.item_sets) | set(fresh_a.item_sets)
    )
    assert all(c.split == "test" for c in fresh_r.cases + fresh_a.cases)
    for split in ("train", "dev"):  # unchanged: added files hold test cases only
        assert [c.id for c in routing.cases if c.split == split] == [
            c.id for c in old_r.cases if c.split == split
        ]

    main = tmp_path / "cases.yaml"
    main.write_text(ROUTING_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    extra = yaml.safe_load(ROUTING_S11.read_text(encoding="utf-8"))
    (tmp_path / "cases_s99.yaml").write_text(yaml.safe_dump({**extra, "draft": True}))
    assert len(full_routing(main).cases) == len(old_r.cases)  # draft: not counted
    situations = {**extra["situations"], "new": {"conv_state": "GAP_QA"}}
    (tmp_path / "cases_s99.yaml").write_text(
        yaml.safe_dump({**extra, "draft": False, "situations": situations})
    )
    try:
        full_routing(main)
    except ValueError as err:
        assert "situations differ" in str(err)
    else:
        raise AssertionError("a file with different situations was accepted")

    amain = tmp_path / "answers.yaml"
    amain.write_text(ANSWERS_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    aextra = yaml.safe_load(ANSWERS_S11.read_text(encoding="utf-8"))
    aextra["item_sets"]["reference"]["items"][0]["text"] = "Something else"
    (tmp_path / "cases_s99.yaml").write_text(yaml.safe_dump({**aextra, "draft": False}))
    try:
        full_answers(amain)
    except ValueError as err:
        assert "reference" in str(err)
    else:
        raise AssertionError("a changed shared item set was accepted")
