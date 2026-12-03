"""Hard rule 7: `groundcv inspect` (run by the owner on real CVs) never prints CV text."""

from __future__ import annotations

from typer.testing import CliRunner

from core.cli import app
from core.ingest.pipeline import ingest


def test_inspect_prints_metrics_only(cv_fixtures, tmp_path) -> None:
    """Hard rule 7: inspect output contains no paragraph text, only metrics."""
    runner = CliRunner()
    for name in ("cv_single_column", "cv_textbox_sidebar", "cv_data_tables", "cv_hidden_text"):
        path = cv_fixtures.path(name)
        result = runner.invoke(app, ["inspect", str(path), "--paragraphs"])
        assert result.exit_code == 0, result.output
        assert "Sections in order:" in result.output
        texts = [r.text.strip() for r in ingest(path, tmp_path / name).region_map.regions]
        for text in texts:
            if len(text) >= 4:
                assert text not in result.output, (name, text)
