"""S13-T44: a place after the job title is not the employer. Invented posts."""

from __future__ import annotations

import pytest

from core.jd import company_name, role_title


@pytest.mark.parametrize(
    ("line", "company", "title"),
    [
        ("Backend Developer, Berlin", None, "Backend Developer"),
        ("Backend Developer, Berlin, Germany", None, "Backend Developer"),
        ("Backend Developer - Greater London (Hybrid)", None, "Backend Developer"),
        ("Backend Developer, Example Kites, Berlin", "Example Kites", "Backend Developer"),
        ("Backend Developer, Berlin Kites", "Berlin Kites", "Backend Developer"),
        ("Backend Developer at Example Kites", "Example Kites", "Backend Developer"),
    ],
)
def test_s13_t44_a_place_is_not_the_company(line, company, title) -> None:
    post = f"{line}\n\nWe build kites and look for someone who likes wind.\n"
    assert company_name(post) == company and role_title(post) == title
