"""Stage 19 live test: the score of a CV does not depend on the file it came in (S19-L01)."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.ingest.pdf import pdf_to_docx
from core.render import to_pdf

pytestmark = [pytest.mark.live, pytest.mark.needs_lo]


@pytest.mark.parametrize("name", ["cv_reference", "cv_textbox_sidebar", "cv_sections_columns"])
async def test_s19_l01_same_score(cv_fixtures, tmp_path: Path, name: str) -> None:
    """S19-L01: a CV printed to PDF scores within 0.5 of the same CV in Word."""
    from core.analyze import analyze
    from core.app_context import build_app_context
    from tests.stage5.test_session_lo import _jd

    word = cv_fixtures.path(name)
    copy = pdf_to_docx(await to_pdf(word, tmp_path / "pdf"), tmp_path / "copy.docx").docx
    scores = []
    app = build_app_context()
    try:
        for number, cv in enumerate((word, copy)):
            work = tmp_path / str(number)
            work.mkdir()
            result = await analyze(
                cv, _jd(cv_fixtures), app.llm, work_dir=work, settings=app.settings
            )
            assert result.ok and result.score is not None
            scores.append(result.score.score)
    finally:
        await app.aclose()
    print(f"{name}: Word {scores[0]}, PDF {scores[1]}")
    assert abs(scores[0] - scores[1]) <= 0.5
