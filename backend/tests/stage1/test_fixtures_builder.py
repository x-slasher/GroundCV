"""R46: fixtures are generated deterministically (not an acceptance test ID)."""

from __future__ import annotations

from tests.fixtures.build_fixtures import build_all


def test_fixture_builder_is_deterministic(tmp_path) -> None:
    """R46: two builds give byte-identical files (bad_xxe embeds its own absolute path)."""
    first, second = tmp_path / "a", tmp_path / "b"
    names = build_all(first)
    build_all(second)
    for name in names:
        if name == "bad_xxe.docx":
            continue
        assert (first / name).read_bytes() == (second / name).read_bytes(), name
