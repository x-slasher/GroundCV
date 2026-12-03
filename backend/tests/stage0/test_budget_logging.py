"""S0-T11, S0-T13: token estimates and chunking; log redaction."""

from __future__ import annotations

import json
import logging

import pytest
import yaml

from core.budget import chunk, estimate_tokens, fits
from core.config import Settings
from core.logging import UserText, add_session_log, redacting_handler, remove_session_log
from tests.stage0.helpers import SAMPLES_PATH, TOKEN_REFS_PATH


def test_s0_t11_token_estimate_and_chunking() -> None:
    """S0-T11: estimate within [real, real * 1.4]; chunk keeps items whole and fits."""
    cpt = Settings().chars_per_token

    # Chunking (runs regardless of the reference file).
    items = [f"Bullet {i}: " + "built and shipped things " * (i % 7 + 1) for i in range(60)]
    budget = 120
    groups = chunk(items, budget, cpt)
    assert [item for group in groups for item in group] == items  # whole, in order
    for group in groups:
        assert sum(estimate_tokens(i, cpt) for i in group) <= budget
    big = "\n\n".join(f"Paragraph {i}. " + "words here. " * 30 for i in range(10))
    pieces = chunk(["short one", big, "short two"], budget, cpt)
    assert pieces[0] == ["short one"] and pieces[-1] == ["short two"]
    assert all(estimate_tokens(p[0], cpt) <= budget for p in pieces)
    assert "".join(p[0] for p in pieces[1:-1]).replace("\n", "") == big.replace("\n", "")
    # Exact edge for plain letters: the longest text whose estimate is 100 tokens fits a
    # 100-token room, one more letter does not. Derived from the configured divisor (R63).
    edge = int(100 * cpt)
    assert fits("x" * edge, 100, 200, cpt) and not fits("x" * (edge + 1), 100, 200, cpt)

    # Estimate against Ollama's real counts (written by the live test S0-T10).
    if not TOKEN_REFS_PATH.exists():
        pytest.skip(
            "tests/stage0/token_refs.json is missing; it is written by the first live run "
            "(scripts/gate.sh 0 --live). This skip is allowed until then (R63)."
        )
    refs = json.loads(TOKEN_REFS_PATH.read_text())
    samples = yaml.safe_load(SAMPLES_PATH.read_text())["samples"]
    assert set(refs["counts"]) == set(samples)
    for name, text in samples.items():
        real = refs["counts"][name]
        estimate = estimate_tokens(text, cpt)
        assert estimate >= real, f"{name}: estimate {estimate} below real {real}"
        assert estimate <= real * 1.4, f"{name}: estimate {estimate} over 140% of real {real}"


class ListHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


def test_s0_t13_user_text_is_redacted(tmp_path) -> None:
    """S0-T13: UserText (direct or in args) -> <redacted N chars>; IDs and counts as is."""
    handler = redacting_handler(ListHandler())
    logger = logging.getLogger("groundcv.test.redaction")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    secret = UserText("Built REST APIs at Northwind")
    try:
        logger.info("fact %s text %s count=%d", "F012", secret, 3)
        logger.info(secret)
        logger.info("payload %s", {"id": "F001", "text": secret, "items": [secret]})
        logger.info("named %(text)s for %(id)s", {"text": secret, "id": "R7"})
    finally:
        logger.removeHandler(handler)

    marker = f"<redacted {len(secret)} chars>"
    assert handler.lines[0] == f"fact F012 text {marker} count=3"
    assert handler.lines[1] == marker
    assert marker in handler.lines[2] and "F001" in handler.lines[2]
    assert handler.lines[3] == f"named {marker} for R7"
    assert not any("Northwind" in line for line in handler.lines)

    session_handler = add_session_log(tmp_path / "session")
    try:
        logging.getLogger("groundcv.test.session").warning("answer %s for item %d", secret, 4)
    finally:
        remove_session_log(session_handler)
    written = (tmp_path / "session" / "session.log").read_text()
    assert marker in written and "item 4" in written and "Northwind" not in written
