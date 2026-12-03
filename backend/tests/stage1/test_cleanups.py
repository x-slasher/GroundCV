"""S1-T08 to S1-T10: run merging, accepting tracked changes, stripping comments."""

from __future__ import annotations

import io
import zipfile

import docx
import pytest
from lxml import etree

from core.docx_package import CONTENT_TYPES, MAIN_PART, DocxPackage
from core.ingest.comments import has_comments, strip_comments
from core.ingest.merge_runs import merge_runs
from core.ingest.ooxml import W_P, W_R, W_RPR, W_T, qn
from core.ingest.region_map import build_region_map
from core.ingest.tracked_changes import REVISION_TAGS, accept_all, has_tracked_changes


def _char_formats(p: etree._Element) -> list[tuple[str, bytes]]:
    """Each visible character with the canonical form of its run's formatting."""
    out = []
    for run in p.iter(W_R):
        rpr = run.find(W_RPR)
        key = etree.tostring(rpr, method="c14n") if rpr is not None and len(rpr) else b""
        for t in run.iter(W_T):
            out.extend((ch, key) for ch in (t.text or ""))
    return out


def test_s1_t08_merge_runs(cv_fixtures, tmp_path) -> None:
    """S1-T08: fewer runs; same visible text and per-character formatting; others untouched."""
    pkg = DocxPackage.open(cv_fixtures.path("cv_single_column"), tmp_path)
    rmap = build_region_map(pkg)
    expected_text = cv_fixtures.expected["cv_single_column.docx"]["fragmented_text"]
    region = next(r for r in rmap.regions if r.text == expected_text)
    target = rmap.resolve(region.address)
    body = pkg.xml(MAIN_PART).getroot()
    others_before = [etree.tostring(p) for p in body.iter(W_P) if p is not target]

    runs_before = len(target.findall(W_R))
    formats_before = _char_formats(target)
    merged = merge_runs(target)

    assert merged > 0
    assert len(target.findall(W_R)) == runs_before - merged
    assert len(target.findall(W_R)) == 3  # plain, bold "Kubernetes", plain
    assert _char_formats(target) == formats_before
    assert rmap.text_at(region.address) == expected_text
    assert target.find(qn("w:proofErr")) is None
    assert [etree.tostring(p) for p in body.iter(W_P) if p is not target] == others_before

    # Never in headers or footers (R2).
    header = next(r for r in rmap.regions if r.part.startswith("word/header"))
    header_p = rmap.resolve(header.address)
    before = etree.tostring(header_p)
    with pytest.raises(ValueError, match="headers or footers"):
        merge_runs(header_p)
    assert etree.tostring(header_p) == before


def test_s1_t09_accept_tracked_changes(cv_fixtures, tmp_path) -> None:
    """S1-T09: tracked changes detected; accepted text as expected; no revision marks left."""
    pkg = DocxPackage.open(cv_fixtures.path("cv_tracked_changes"), tmp_path)
    assert has_tracked_changes(pkg)
    assert accept_all(pkg)
    assert not has_tracked_changes(pkg)
    root = pkg.xml(MAIN_PART).getroot()
    assert next(root.iter(*REVISION_TAGS), None) is None
    assert next(root.iter(qn("w:delText")), None) is None
    texts = [r.text for r in build_region_map(pkg).regions]
    for accepted in cv_fixtures.expected["cv_tracked_changes.docx"]["accepted_texts"]:
        assert accepted in texts
    assert "10%" not in " ".join(texts) and "legacy" not in " ".join(texts)

    clean = DocxPackage.open(cv_fixtures.path("cv_single_column"), tmp_path / "clean")
    assert not has_tracked_changes(clean)


def test_s1_t10_strip_comments(cv_fixtures, tmp_path) -> None:
    """S1-T10: no comment parts, ranges, references, relationships or content types remain;
    the file opens in python-docx."""
    pkg = DocxPackage.open(cv_fixtures.path("cv_comments"), tmp_path)
    assert has_comments(pkg)
    assert any("comments" in n for n in pkg.names())
    assert strip_comments(pkg)
    out = pkg.save(tmp_path / "stripped.docx")

    with zipfile.ZipFile(out) as z:
        names = z.namelist()
        assert not [n for n in names if "comments" in n.rsplit("/", 1)[-1]]
        document = z.read("word/document.xml")
        for tag in (b"commentRangeStart", b"commentRangeEnd", b"commentReference"):
            assert tag not in document
        rels = z.read("word/_rels/document.xml.rels")
        assert b"comments" not in rels
        assert b"comments" not in z.read(CONTENT_TYPES)

    reopened = docx.Document(io.BytesIO(out.read_bytes()))
    texts = [p.text for p in reopened.paragraphs]
    for commented in cv_fixtures.expected["cv_comments.docx"]["commented_texts"]:
        assert commented in texts
    assert not has_comments(DocxPackage.open(out, tmp_path / "again"))
