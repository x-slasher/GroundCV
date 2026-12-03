"""S1-T01 to S1-T07, S1-T22: safe unzip, safe XML, never touching the upload, round trips."""

from __future__ import annotations

import hashlib
import io
import shutil
import zipfile
from pathlib import Path

import pytest

from core.config import Settings
from core.docx_package import MAIN_PART, DocxPackage
from core.ingest.comments import strip_comments
from core.ingest.merge_runs import merge_runs
from core.ingest.ooxml import W_P
from core.ingest.pipeline import ingest
from core.ingest.safe_unzip import OLE_MAGIC, UnsafeDocument, read_parts
from core.ingest.tracked_changes import accept_all


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rejects(path: Path, match: str, settings: Settings | None = None) -> None:
    with pytest.raises(UnsafeDocument, match=match):
        read_parts(path, settings)


def _zip_with(base: Path, target: Path, extra: list[tuple[zipfile.ZipInfo | str, bytes]]) -> Path:
    with zipfile.ZipFile(base) as src, zipfile.ZipFile(target, "w") as out:
        for info in src.infolist():
            out.writestr(info, src.read(info.filename))
        for info, data in extra:
            out.writestr(info, data)
    return target


def test_s1_t01_path_traversal_rejected(cv_fixtures, tmp_path) -> None:
    """S1-T01: path traversal entry rejected with UnsafeDocument."""
    _rejects(cv_fixtures.path("bad_traversal.docx"), "unsafe path")
    base = cv_fixtures.path("cv_single_column")
    _rejects(_zip_with(base, tmp_path / "abs.docx", [("/etc/evil.txt", b"x")]), "unsafe path")
    _rejects(_zip_with(base, tmp_path / "win.docx", [("..\\evil.txt", b"x")]), "unsafe path")


def test_s1_t02_symlink_rejected(cv_fixtures) -> None:
    """S1-T02: symlink entry rejected."""
    _rejects(cv_fixtures.path("bad_symlink.docx"), "symbolic link")


def test_s1_t03_size_total_and_ratio_limits(cv_fixtures, tmp_path) -> None:
    """S1-T03: file over 10 MB; uncompressed total over the limit; ratio over 100."""
    big = tmp_path / "big.docx"
    with big.open("wb") as handle:
        handle.write(b"PK\x03\x04")
        handle.write(b"\0" * (10 * 1024 * 1024))
    _rejects(big, "larger than 10 MB")

    # Total over the limit with a modest ratio. The rule is the same at the 50 MB default;
    # a 1 MB limit keeps the test small.
    import random

    rng = random.Random(7)
    noise = bytes(rng.getrandbits(8) for _ in range(1_200_000))
    total = _zip_with(cv_fixtures.path("cv_single_column"), tmp_path / "total.docx",
                      [("word/media/noise.bin", noise)])  # fmt: skip
    _rejects(total, "more than 1 MB", Settings(max_unzipped_mb=1))
    assert Settings().max_unzipped_mb == 50
    read_parts(total)  # fine under the default limit

    _rejects(cv_fixtures.path("bad_bomb.docx"), "zip bomb")


def test_s1_t04_macro_and_non_zip_rejected(cv_fixtures, tmp_path) -> None:
    """S1-T04: macro-enabled content type rejected; a non-zip file rejected clearly."""
    _rejects(cv_fixtures.path("bad_macro.docm"), "Macro-enabled")
    renamed = shutil.copy(cv_fixtures.path("bad_macro.docm"), tmp_path / "renamed.docx")
    _rejects(Path(renamed), "Macro-enabled")  # caught by content, not only by the name
    _rejects(cv_fixtures.path("bad_not_zip.docx"), "not a valid Word document")
    old_doc = tmp_path / "old.doc"
    old_doc.write_bytes(OLE_MAGIC + b"\0" * 512)
    _rejects(old_doc, r"\.doc file")


def test_s1_t05_xxe_entity_not_resolved(cv_fixtures, tmp_path) -> None:
    """S1-T05: the XXE entity in document.xml is not resolved."""
    canary = cv_fixtures.expected["bad_xxe.docx"]["canary"]
    result = ingest(cv_fixtures.path("bad_xxe.docx"), tmp_path)
    texts = " ".join(r.text for r in result.region_map.regions)
    assert "Experience at Example Corp." in texts
    assert canary not in texts
    from lxml import etree

    serialized = etree.tostring(result.package.xml(MAIN_PART))
    assert canary.encode() not in serialized


def test_s1_t06_upload_unchanged(cv_fixtures, tmp_path) -> None:
    """S1-T06: the uploaded file's SHA-256 is unchanged after open, edit and save."""
    for name in ("cv_tracked_changes", "cv_comments", "cv_single_column"):
        upload = tmp_path / f"{name}.docx"
        shutil.copy(cv_fixtures.path(name), upload)
        before = _sha(upload)
        pkg = DocxPackage.open(upload, tmp_path / f"work_{name}")
        accept_all(pkg)
        strip_comments(pkg)
        body = pkg.xml(MAIN_PART).getroot()
        merge_runs(next(body.iter(W_P)))
        pkg.mark_modified(MAIN_PART)
        pkg.save(tmp_path / f"out_{name}.docx")
        with pytest.raises(ValueError, match="overwrite"):
            pkg.save(upload)
        assert _sha(upload) == before
        assert pkg.path != upload.resolve()  # worked on a copy


def _entries(path: Path) -> list[tuple[str, bytes]]:
    with zipfile.ZipFile(path) as z:
        return [(i.filename, z.read(i.filename)) for i in z.infolist()]


def test_s1_t07_round_trip_byte_identical(cv_fixtures, tmp_path) -> None:
    """S1-T07: open and save with no edits -> byte-identical parts, same entry order."""
    for name in cv_fixtures.good():
        pkg = DocxPackage.open(cv_fixtures.path(name), tmp_path / name)
        out = pkg.save(tmp_path / f"{name}_rt.docx")
        assert _entries(out) == _entries(cv_fixtures.path(name)), name


def test_s1_t22_cleaned_baseline_is_stable(cv_fixtures, tmp_path) -> None:
    """S1-T22: the cleaned baseline is saved; open-and-save of it is byte-identical."""
    for name in ("cv_comments", "cv_tracked_changes"):
        result = ingest(cv_fixtures.path(name), tmp_path / name)
        assert result.baseline.is_file()
        assert result.had_comments or result.had_tracked_changes
        again = DocxPackage.open(result.baseline, tmp_path / f"{name}_again")
        out = again.save(tmp_path / f"{name}_again.docx")
        assert out.read_bytes() == result.baseline.read_bytes(), name
        assert _entries(out) == _entries(result.baseline)
        # The baseline really is clean.
        import docx

        docx.Document(io.BytesIO(result.baseline.read_bytes()))


def test_missing_required_parts_rejected(cv_fixtures, tmp_path) -> None:
    """Stage 1 build item 1: a zip without [Content_Types].xml or word/document.xml is refused."""
    for missing in ("[Content_Types].xml", "word/document.xml"):
        target = tmp_path / f"no_{missing.replace('/', '_')}.docx"
        with (
            zipfile.ZipFile(cv_fixtures.path("cv_single_column")) as src,
            zipfile.ZipFile(target, "w") as out,
        ):
            for info in src.infolist():
                if info.filename != missing:
                    out.writestr(info, src.read(info.filename))
        _rejects(target, "required part is missing")
