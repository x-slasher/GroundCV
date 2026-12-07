"""Fixes from the whole-system audit after Stage 11."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from core.config import Settings
from core.extract import extraction_key
from core.ingest.pipeline import ingest


def test_audit11_1_extraction_key_follows_the_ingested_regions(tmp_path, cv_fixtures) -> None:
    """AUDIT11-1: stored facts point at region addresses, so the same file bytes read by an
    ingest that finds other regions (an app update) must not reuse the stored facts."""
    path = Path(cv_fixtures.path("cv_reference"))
    settings = Settings()
    today = date(2026, 11, 1)
    result = ingest(path, tmp_path / "a", settings)
    again = ingest(path, tmp_path / "b", settings)
    data = path.read_bytes()

    key = extraction_key(data, result.region_map, settings, today)
    assert extraction_key(data, again.region_map, settings, today) == key  # deterministic

    moved = result.region_map.regions[0]
    again.region_map.regions[0] = moved.model_copy(update={"address": moved.address + "x"})
    assert extraction_key(data, again.region_map, settings, today) != key

    again.region_map.regions[0] = moved.model_copy(update={"section": "other"})
    if moved.section != "other":
        assert extraction_key(data, again.region_map, settings, today) != key
