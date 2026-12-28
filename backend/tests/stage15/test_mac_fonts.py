"""S15-T08, S15-T09: installed fonts on a Mac (read with Pillow) and on Linux (fc-match)."""

from __future__ import annotations

import shutil
import struct
import subprocess
from pathlib import Path

import docx
import pytest
from PIL import ImageFont

from core import fonts, programs
from core.docx_package import DocxPackage


def _pkg(tmp_path: Path, *names: str) -> DocxPackage:
    """A package that uses exactly `names` (python-docx's template fonts are left out)."""
    d = docx.Document()
    for name in names:
        d.add_paragraph().add_run("Hello").font.name = name
    path = tmp_path / "fonts.docx"
    d.save(path)
    return DocxPackage.open(path, tmp_path / "w")


def _sfnt(family: str) -> bytes:
    """A tiny real TrueType font with one empty glyph and the given family name."""
    text = family.encode("utf-16-be")
    style = "Regular".encode("utf-16-be")
    records = struct.pack(">6H", 3, 1, 0x409, 1, len(text), 0)
    records += struct.pack(">6H", 3, 1, 0x409, 2, len(style), len(text))
    name = struct.pack(">3H", 0, 2, 6 + len(records)) + records + text + style
    head = struct.pack(
        ">IIIIHHQQhhhhHHhhh", 0x10000, 0x10000, 0, 0x5F0F3CF5, 0, 1000,
        0, 0, 0, 0, 500, 500, 0, 8, 2, 0, 0,
    )  # fmt: skip
    hhea = struct.pack(">IhhhHhhhhhhhhhhhH", 0x10000, 800, -200, 0, 500, *([0] * 11), 1)
    maxp = struct.pack(">IH13H", 0x10000, 1, *([0] * 13))
    cmap = struct.pack(">HHHHI", 0, 1, 3, 1, 12)
    cmap += struct.pack(">HHHHHHHHHHHH", 4, 24, 0, 2, 2, 0, 0, 0xFFFF, 0, 0xFFFF, 1, 0)
    tables = {
        b"cmap": cmap, b"glyf": b"\0\0\0\0", b"head": head, b"hhea": hhea,
        b"hmtx": struct.pack(">Hh", 500, 0), b"loca": struct.pack(">HH", 0, 0),
        b"maxp": maxp, b"name": name,
    }  # fmt: skip
    offset = 12 + 16 * len(tables)
    directory, body = b"", b""
    for tag, data in tables.items():
        directory += tag + struct.pack(">III", 0, offset + len(body), len(data))
        body += data + b"\0" * (-len(data) % 4)
    return struct.pack(">IHHHH", 0x10000, len(tables), 128, 3, 0) + directory + body


def _ttc(*families: str) -> bytes:
    """A font collection holding one face per family."""
    start = 12 + 4 * len(families)
    offsets, body = [], b""
    for family in families:
        data = _sfnt(family)
        base = start + len(body)
        offsets.append(base)
        count = struct.unpack(">H", data[4:6])[0]
        moved = data[:12]
        for i in range(count):  # table offsets count from the start of the collection
            tag, check, at, size = struct.unpack(">4sIII", data[12 + 16 * i : 28 + 16 * i])
            moved += struct.pack(">4sIII", tag, check, at + base, size)
        body += moved + data[12 + 16 * count :]
    return b"ttcf" + struct.pack(">II", 0x10000, len(families)) + struct.pack(
        f">{len(families)}I", *offsets
    ) + body  # fmt: skip


@pytest.fixture
def mac(tmp_path, monkeypatch):
    """A simulated Mac with one font folder and one LibreOffice.app; returns both."""
    folder = tmp_path / "Library" / "Fonts"
    app = tmp_path / "Applications" / "LibreOffice.app"
    bundled = app / "Contents" / "Resources" / "fonts" / "truetype"
    soffice = app / "Contents" / "MacOS" / "soffice"
    for path in (folder, bundled, soffice.parent):
        path.mkdir(parents=True)
    soffice.write_text("")
    monkeypatch.setattr(programs, "is_mac", lambda: True)
    monkeypatch.setattr(programs, "is_windows", lambda: False)
    monkeypatch.setattr(programs, "MAC_LIBREOFFICE_APPS", (app,))
    monkeypatch.setattr(fonts, "MAC_FONT_DIRS", (folder,))

    def refuse(font: str) -> str:
        raise AssertionError("fc-match must not be asked on a Mac")

    monkeypatch.setattr(fonts, "fc_match", refuse)
    fonts._families.cache_clear()
    yield folder, bundled
    fonts._families.cache_clear()


def _missing(pkg: DocxPackage, *asked: str) -> list[str]:
    return [name for name in fonts.missing_fonts(pkg) if name in asked]


def test_s15_t08_mac_fonts(mac, tmp_path) -> None:
    """S15-T08: an installed font gives no warning; Calibri with only Carlito gives none; an
    unknown font is named; a broken font file is skipped."""
    folder, bundled = mac
    (folder / "a-broken.ttf").write_bytes(b"not a font")
    (folder / "b-broken.ttc").write_bytes(b"ttcf\0\1\0\0\xff\xff\xff\xff")
    (folder / "empty.otf").write_bytes(b"")
    (folder / "House Sans.ttf").write_bytes(_sfnt("House Sans"))
    (bundled / "Carlito-Regular.ttf").write_bytes(_sfnt("Carlito"))
    names = ("House Sans", "Calibri", "Fancy Script Pro")
    pkg = _pkg(tmp_path, *names)
    assert _missing(pkg, *names) == ["Fancy Script Pro"]
    assert "Fancy Script Pro" in fonts.font_warning(fonts.missing_fonts(pkg))


def test_s15_t08_substitute_has_its_real_name(mac) -> None:
    """S15-T08: the substitute is named as the font names itself, as fc-match does on Linux."""
    _, bundled = mac
    (bundled / "Carlito-Regular.ttf").write_bytes(_sfnt("Carlito"))
    assert fonts.installed_match("Calibri") == "Carlito"
    assert fonts.installed_match("Cambria") == ""


def test_s15_t08_every_face_of_a_collection(mac, tmp_path) -> None:
    """S15-T08: all faces of a .ttc file count, also in a folder inside the font folder."""
    folder, _ = mac
    (folder / "Supplemental").mkdir()
    (folder / "Supplemental" / "Pair.ttc").write_bytes(_ttc("First Face", "Second Face"))
    pkg = _pkg(tmp_path, "First Face", "Second Face", "Third Face")
    assert _missing(pkg, "First Face", "Second Face", "Third Face") == ["Third Face"]


def test_s15_t08_fonts_are_read_once(mac, tmp_path, monkeypatch) -> None:
    """Build 4: the font list is kept for the life of the process."""
    folder, _ = mac
    (folder / "House Sans.ttf").write_bytes(_sfnt("House Sans"))
    opened = []
    real = ImageFont.FreeTypeFont

    def counting(*args, **kwargs):
        opened.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(fonts.ImageFont, "FreeTypeFont", counting)
    pkg = _pkg(tmp_path, "House Sans", "Fancy Script Pro")
    assert fonts.missing_fonts(pkg) == fonts.missing_fonts(pkg)
    assert len(opened) == 1


def test_s15_t09_linux_asks_fc_match(tmp_path, monkeypatch) -> None:
    """S15-T09: on Linux every font is still asked of fc-match, and its answer decides."""
    monkeypatch.setattr(programs, "is_mac", lambda: False)
    monkeypatch.setattr(programs, "is_windows", lambda: False)
    monkeypatch.setattr(programs.shutil, "which", lambda name, path=None: f"/usr/bin/{name}")
    answers = {"Calibri": "Carlito", "House Sans": "House Sans,House Sans Text"}
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        family = answers.get(command[-1], "DejaVu Sans")
        return subprocess.CompletedProcess(command, 0, stdout=family, stderr="")

    monkeypatch.setattr(fonts.subprocess, "run", run)
    monkeypatch.setattr(fonts, "_families", lambda folders: pytest.fail("fonts read on Linux"))
    names = ("Calibri", "House Sans", "Fancy Script Pro")
    pkg = _pkg(tmp_path, *names)
    assert _missing(pkg, *names) == ["Fancy Script Pro"]
    assert {c[-1] for c in commands} == fonts.used_fonts(pkg)
    assert all(c[0].endswith("fc-match") and c[1:3] == ["-f", "%{family}"] for c in commands)


def test_s15_t09_without_fc_match(monkeypatch) -> None:
    """S15-T09: with fc-match missing the answer is empty, as before."""
    monkeypatch.setattr(programs, "is_mac", lambda: False)
    monkeypatch.setattr(programs, "is_windows", lambda: False)
    monkeypatch.setattr(programs.shutil, "which", lambda name, path=None: None)
    assert fonts.fc_match("Calibri") == ""


def test_s15_t09_same_answer_as_fc_match_itself() -> None:
    """S15-T09: the lookup returns what the fc-match program prints (when it is installed)."""
    tool = shutil.which("fc-match")
    if tool is None:
        assert fonts.fc_match("Arial") == "" or programs.is_mac()
        return
    printed = subprocess.run([tool, "-f", "%{family}", "Arial"], capture_output=True, text=True)
    assert fonts.fc_match("Arial") == printed.stdout.split(",")[0].strip()


@pytest.mark.needs_mac
def test_s15_t08_fonts_of_a_real_mac() -> None:
    """S15-T08 on a real Mac: fonts that come with macOS are found."""
    fonts._families.cache_clear()
    for name in ("Arial", "Times New Roman", "Courier New", "Helvetica"):
        assert fonts.installed_match(name) == name
    assert fonts.installed_match("Fancy Script Pro") == ""
