"""S1-T11 to S1-T19, S1-T21: region map, tables, text boxes, sections, editability."""

from __future__ import annotations

import pytest

from core.docx_package import MAIN_PART
from core.ingest.ooxml import MC_CHOICE, MC_FALLBACK, W_P
from core.ingest.pipeline import ingest
from core.ingest.tables import rows_as_dicts

_CACHE: dict[str, object] = {}


@pytest.fixture
def ingested(cv_fixtures, tmp_path_factory):
    def get(name: str):
        if name not in _CACHE:
            _CACHE[name] = ingest(cv_fixtures.path(name), tmp_path_factory.mktemp(name))
        return _CACHE[name]

    return get


def _expected(cv_fixtures, name: str) -> dict:
    return cv_fixtures.expected[f"{name}.docx"]


def test_s1_t11_region_map_matches_expected(cv_fixtures, ingested) -> None:
    """S1-T11: counts per region type and sections match each fixture's expected YAML."""
    for name in cv_fixtures.good():
        rmap = ingested(name).region_map
        expected = _expected(cv_fixtures, name)
        assert rmap.counts() == expected["counts"], name
        assert rmap.sections() == expected["sections"], name
        assert rmap.textbox_count == expected["textboxes"], name


def test_s1_t12_table_classification(cv_fixtures, ingested) -> None:
    """S1-T12: every table in every fixture is classified as expected."""
    for name in cv_fixtures.good():
        kinds = [t.kind for t in ingested(name).region_map.tables]
        assert kinds == _expected(cv_fixtures, name)["tables"], name


def test_s1_t13_merged_cells_read_once(cv_fixtures, ingested) -> None:
    """S1-T13: text from a gridSpan / vMerge cell appears once in the region map."""
    result = ingested("cv_merged_cells")
    rmap = result.region_map
    expected = _expected(cv_fixtures, "cv_merged_cells")
    all_text = [r.text for r in rmap.regions]
    for text in expected["merged_texts"]:
        assert sum(t.count(text) for t in all_text) == 1, text
    table = rmap.resolve(rmap.tables[0].address)
    keys, records = rows_as_dicts(table, rmap.styles)
    assert keys == ["institute", "degree", "year"]
    assert records == expected["merged_rows"]


def test_s1_t14_textbox_copies_linked(cv_fixtures, ingested) -> None:
    """S1-T14: both copies of the text box found, linked as one box, each with an address."""
    rmap = ingested("cv_textbox_sidebar").region_map
    expected = _expected(cv_fixtures, "cv_textbox_sidebar")
    assert rmap.textbox_count == 1
    boxed = [r for r in rmap.regions if r.textbox]
    assert [r.text for r in boxed] == expected["sidebar_texts"]
    assert len({r.textbox for r in boxed}) == 1
    for region in boxed:
        assert region.region == "text_box"
        assert region.textbox_paragraphs == len(expected["sidebar_texts"])
        assert region.textbox_pair and region.textbox_pair != region.address
        primary, twin = rmap.resolve(region.address), rmap.resolve(region.textbox_pair)
        assert primary is not twin and primary.tag == twin.tag == W_P
        assert rmap.text_at(region.textbox_pair) == region.text
        assert any(a.tag == MC_CHOICE for a in primary.iterancestors())
        assert any(a.tag == MC_FALLBACK for a in twin.iterancestors())


def test_s1_t15_headers_and_footers_locked(ingested) -> None:
    """S1-T15: headers and footers appear as locked regions."""
    rmap = ingested("cv_single_column").region_map
    outside = [r for r in rmap.regions if r.part != MAIN_PART]
    assert {r.part.rsplit("/", 1)[-1][:6] for r in outside if r.text} == {"header", "footer"}
    assert all(r.region == "locked" for r in outside)
    texts = {r.text for r in outside if r.text}
    assert texts == {"Alex Rivera, Curriculum Vitae", "References available on request"}
    for r in outside:
        assert rmap.text_at(r.address) == r.text


def test_s1_t16_content_controls(cv_fixtures, ingested) -> None:
    """S1-T16: paragraphs inside w:sdtContent are found and classified by section."""
    rmap = ingested("cv_word_template_sdt").region_map
    expected = _expected(cv_fixtures, "cv_word_template_sdt")
    body = [r for r in rmap.non_empty() if r.part == MAIN_PART]
    assert body and all("/sdt[" in r.address for r in body)
    assert len({r.address.split("/")[1] for r in body}) == expected["sdt_count"]
    assert rmap.sections() == expected["sections"]
    bullets = [r for r in body if r.is_bullet]
    assert len(bullets) == 8 and all(r.section == "experience" for r in bullets)
    assert next(r for r in body if r.text == "Profile").section == "summary"


def test_s1_t17_editable_ratio(cv_fixtures, ingested) -> None:
    """S1-T17: below 0.30 for cv_canva_style, at least 0.30 for every other fixture."""
    for name in cv_fixtures.good():
        result = ingested(name)
        assert result.editable_ratio == pytest.approx(
            _expected(cv_fixtures, name)["editable_ratio"]
        ), name
        if name == "cv_canva_style":
            # Its lines are single shapes, which have an edit mode of their own (Stage 18).
            assert result.editable_ratio < 0.30 and not result.analysis_only
        else:
            assert result.editable_ratio >= 0.30 and not result.analysis_only, name


def test_s1_t18_every_address_resolves(cv_fixtures, ingested) -> None:
    """S1-T18: every address (and text-box twin address) resolves to a node with the same text."""
    for name in cv_fixtures.good():
        rmap = ingested(name).region_map
        addresses = [r.address for r in rmap.regions]
        assert len(addresses) == len(set(addresses)), name
        for region in rmap.regions:
            assert rmap.text_at(region.address) == region.text, (name, region.address)
            if region.textbox_pair:
                assert rmap.text_at(region.textbox_pair) == region.text, (name, region.address)


def test_s1_t19_data_table_rows_as_dicts(cv_fixtures, ingested) -> None:
    """S1-T19: data table rows come back as dicts keyed by the header row."""
    rmap = ingested("cv_data_tables").region_map
    education = rmap.tables[0]
    assert education.kind == "data_table"
    keys, records = rows_as_dicts(rmap.resolve(education.address), rmap.styles)
    assert keys == ["institute", "degree", "result", "year"]
    assert records == _expected(cv_fixtures, "cv_data_tables")["education_rows"]
    skills_keys, skills = rows_as_dicts(rmap.resolve(rmap.tables[1].address), rmap.styles)
    assert skills_keys == ["category", "skills"] and len(skills) == 3


def test_s1_t21_hidden_text(cv_fixtures, ingested) -> None:
    """S1-T21: vanish, white and 2 pt text are excluded and counted; the injection line is
    ordinary data text."""
    rmap = ingested("cv_hidden_text").region_map
    expected = _expected(cv_fixtures, "cv_hidden_text")
    all_text = " ".join(r.text for r in rmap.regions)
    for hidden in expected["hidden_texts"]:
        assert hidden not in all_text
    assert rmap.hidden_runs == expected["hidden_runs"]
    assert rmap.hidden_chars == expected["hidden_chars"]
    assert "Built dashboards in Grafana." in [r.text for r in rmap.regions]
    injection = next(r for r in rmap.regions if r.text == expected["injection_text"])
    assert injection.region == "body" and not injection.is_heading
