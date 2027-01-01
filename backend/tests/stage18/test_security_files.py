"""Fixes from the security scan report of 2026-12-26 around files: F10, F13, F20, F25, F27,
F29, F41."""

from __future__ import annotations

import http.server
import os
import re
import stat
import threading
import zipfile
from collections.abc import Callable
from pathlib import Path

import docx
import pytest
import yaml
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from api.app import create_app
from core import render
from core import tools as core_tools
from core.cli import app as cli
from core.config import Settings
from core.ingest.offline import offline_copy
from core.ingest.pipeline import ingest
from core.ingest.safe_unzip import UnsafeDocument, read_parts
from core.writer.apply_edits import paragraph_plain
from tests.fixtures.build_fixtures import NSDECL, Fixture, new_doc, textbox_run

RELS = "word/_rels/document.xml.rels"
OFFICE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
LOCAL = "http://127.0.0.1:8080"


Change = Callable[[str], str]


def _change(
    src: Path, out: Path, changes: dict[str, Change], new: dict[str, str] | None = None
) -> Path:
    """A copy of `src` with some parts changed and the parts in `new` added."""
    with zipfile.ZipFile(src) as a, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as b:
        for name in a.namelist():
            data = a.read(name)
            if name in changes:
                data = changes[name](data.decode()).encode()
            b.writestr(name, data)
        for name, text in (new or {}).items():
            b.writestr(name, text)
    return out


def _cv(path: Path, body: str) -> Path:
    """A small CV whose body holds the given XML after its first line."""
    doc = new_doc()
    doc.add_paragraph("Robin Vale")
    plain = path.with_name("plain.docx")
    doc.save(str(plain))

    def change(xml: str) -> str:
        head, _, tail = xml.rpartition("<w:sectPr")
        root = re.search(r"<w:document[^>]*>", head)[0]
        names = [x for x in re.findall(r'xmlns:\w+="[^"]+"', NSDECL) if x not in root]
        head = head.replace(root, " ".join([root[:-1], *names]) + ">")
        return f"{head}{body}<w:sectPr{tail}"

    return _change(plain, path, {"word/document.xml": change})


def _add_rels(*rels: str) -> Change:
    return lambda x: x.replace("</Relationships>", "".join(rels) + "</Relationships>")


def _rel(rel_id: str, kind: str, target: str, mode: str = ' TargetMode="External"') -> str:
    return f'<Relationship Id="{rel_id}" Type="{OFFICE}/{kind}" Target="{target}"{mode}/>'


# -- F10: LibreOffice gets nothing that points outside the file ----------------


@pytest.fixture
def web():
    seen: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def _answer(self):
            seen.append(self.path)
            self.send_response(404)
            self.end_headers()

        do_GET = do_HEAD = do_OPTIONS = _answer

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", seen
    server.shutdown()
    server.server_close()


def _linked_cv(folder: Path, url: str) -> Path:
    body = (
        '<w:p><w:hyperlink r:id="rLink"><w:r><w:t>My site</w:t></w:r></w:hyperlink></w:p>'
        f'<w:altChunk xmlns:r="{OFFICE}" r:id="rChunk"/>'
    )
    cv = _cv(folder / "links.docx", body)
    return _change(
        cv,
        folder / "cv.docx",
        {
            RELS: _add_rels(
                _rel("rLink", "hyperlink", f"{url}/site"),
                _rel("rPic", "image", f"{url}/pic.png"),
                _rel("rLower", "image", f"{url}/lower.png", ' TargetMode="external"'),
                _rel("rNoMode", "image", "\\\\host.example\\share\\x.png", ""),
                _rel("rChunk", "aFChunk", "chunk.html", ""),
            ),
            "[Content_Types].xml": lambda x: x.replace(
                "<Override", '<Default Extension="html" ContentType="text/html"/><Override', 1
            ),
        },
        {
            "word/chunk.html": f'<html><body><p>chunk</p><img src="{url}/a.png"></body></html>',
            "word/header9.xml": "<x/>",
            "word/_rels/header9.xml.rels": (
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/'
                f'relationships">{_rel("r1", "image", f"{url}/header.png")}</Relationships>'
            ),
        },
    )


def test_f10_copy_for_libreoffice_has_no_outside_links(tmp_path) -> None:
    """F10: every link except a clickable one goes, in every part; the file itself stays."""
    cv = _linked_cv(tmp_path, "http://host.example")
    before = cv.read_bytes()
    copy = offline_copy(cv, tmp_path / "lo")
    assert copy != cv and copy.name == cv.name
    assert cv.read_bytes() == before
    with zipfile.ZipFile(cv) as a, zipfile.ZipFile(copy) as b:
        everything = {n: b.read(n) for n in b.namelist() if n != "word/chunk.html"}
        assert [n for n, d in everything.items() if b"host.example" in d] == [RELS]
        assert everything[RELS].count(b"host.example") == 1  # the link in the text
        assert b"rLink" in everything[RELS]
        assert b"altChunk" not in everything["word/document.xml"]
        changed = {n for n in a.namelist() if n in everything and a.read(n) != everything[n]}
        assert changed == {RELS, "word/document.xml", "word/_rels/header9.xml.rels"}


def test_f10_a_picture_cannot_use_a_hyperlink(tmp_path) -> None:
    """F10: a relationship called "hyperlink" that a picture loads is not a clickable link."""
    blip = f'<w:p><w:r><a:blip r:link="rPic" xmlns:r="{OFFICE}"/></w:r></w:p>'
    cv = _change(
        _cv(tmp_path / "a.docx", blip),
        tmp_path / "cv.docx",
        {RELS: _add_rels(_rel("rPic", "hyperlink", "http://host.example/x.png"))},
    )
    with zipfile.ZipFile(offline_copy(cv, tmp_path / "lo")) as z:
        assert b"host.example" not in z.read(RELS)


def test_f10_ordinary_cv_is_used_as_it_is(cv_fixtures, tmp_path) -> None:
    """F10: nothing is copied or changed when there is nothing to take out."""
    for name in ("cv_single_column", "cv_textbox_sidebar"):
        cv = cv_fixtures.path(name)
        assert offline_copy(cv, tmp_path) == cv


@pytest.mark.needs_lo
async def test_f10_libreoffice_asks_no_other_host(tmp_path, web, monkeypatch) -> None:
    """F10: the picture in an embedded web page is not fetched. The second layer, a
    proxy setting that leads nowhere, is enough alone too."""
    url, seen = web
    cv = _linked_cv(tmp_path, url)
    pdf = await render.to_pdf(cv, tmp_path / "pdf")
    assert pdf.name == "cv.pdf" and seen == []
    assert "Robin" in [w.text for w in render.pdf_words(pdf)]
    monkeypatch.setattr(render, "offline_copy", lambda path, folder: path)
    await render.to_pdf(cv, tmp_path / "pdf2")
    assert seen == []


# -- F13: only the compression methods Word uses ------------------------------


@pytest.mark.parametrize("method", [zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA])
def test_f13_other_compression_is_refused_unread(cv_fixtures, tmp_path, monkeypatch, method):
    """F13: such an entry can unpack to gigabytes in one read, so no entry is opened."""
    bad = tmp_path / "bad.docx"
    bad.write_bytes(cv_fixtures.path("cv_single_column").read_bytes())
    with zipfile.ZipFile(bad, "a") as z:
        z.writestr("word/media/x.bin", b"0" * 5000, compress_type=method)
    monkeypatch.setattr(zipfile.ZipFile, "open", lambda *a, **k: pytest.fail("an entry was read"))
    with pytest.raises(UnsafeDocument, match="zip feature that is not supported"):
        read_parts(bad)


# -- F20: the names of reviewers go with the comments -------------------------

PEOPLE = (
    '<w15:people xmlns:w15="http://schemas.microsoft.com/office/word/2012/wordml">'
    '<w15:person w15:author="Quill Reviewer"><w15:presenceInfo w15:providerId="AD" '
    'w15:userId="quill@reviewer.example"/></w15:person></w15:people>'
)
TASKS = '<t:Tasks xmlns:t="urn:x"><t:Task title="Quill Reviewer: shorten this"/></t:Tasks>'


@pytest.mark.parametrize("name", ["cv_comments", "cv_tracked_changes", "cv_single_column"])
def test_f20_reviewer_names_are_removed(cv_fixtures, tmp_path, name) -> None:
    """F20: people and task parts, their relationships and content types go, whatever else the
    file has; every other part keeps its bytes."""
    types = "".join(
        f'<Override PartName="/word/{p}" ContentType="application/vnd.ms-word.{p[:6]}+xml"/>'
        for p in ("people.xml", "documenttasks/documenttasks1.xml")
    )
    ms = "http://schemas.microsoft.com/office"
    cv = _change(
        cv_fixtures.path(name),
        tmp_path / "cv.docx",
        {
            "[Content_Types].xml": lambda x: x.replace("</Types>", types + "</Types>"),
            RELS: _add_rels(
                f'<Relationship Id="rP" Type="{ms}/2011/relationships/people" '
                'Target="people.xml"/>',
                f'<Relationship Id="rT" Type="{ms}/2019/05/relationships/documenttasks" '
                'Target="documenttasks/documenttasks1.xml"/>',
            ),
        },
        {"word/people.xml": PEOPLE, "word/documenttasks/documenttasks1.xml": TASKS},
    )
    got = ingest(cv, tmp_path / "work")
    assert got.had_comments == (name == "cv_comments")
    plain = ingest(cv_fixtures.path(name), tmp_path / "plain")
    with zipfile.ZipFile(got.baseline) as z, zipfile.ZipFile(plain.baseline) as p:
        assert z.namelist() == p.namelist()
        for part in z.namelist():
            data = z.read(part)
            assert b"Quill" not in data and b"quill@" not in data
            assert b"people" not in data or part not in (RELS, "[Content_Types].xml")
            assert b"documenttasks" not in data
            if part not in (RELS, "[Content_Types].xml"):
                assert data == p.read(part)
    docx.Document(str(got.baseline))


# -- F25: hidden text ---------------------------------------------------------


def _run(text: str, color: str = "", shd: str = "") -> str:
    return f"<w:r><w:rPr>{color}{shd}</w:rPr><w:t>{text}</w:t></w:r>"


WHITE = '<w:color w:val="000000" w:themeColor="background1"/>'
DARK_FILL = '<w:shd w:val="clear" w:color="auto" w:fill="1F3864"/>'
LIGHT_FILL = DARK_FILL.replace("1F3864", "FAFAFA")


def _read(path: Path, folder: Path):
    """(all visible text, hidden characters), after checking that the writer agrees."""
    rmap = ingest(path, folder).region_map
    for region in rmap.regions:
        if region.region != "locked":
            assert paragraph_plain(rmap.resolve(region.address), rmap.styles) == region.text
    return "\n".join(r.text for r in rmap.regions), rmap.hidden_chars


@pytest.mark.parametrize(
    "color",
    [
        WHITE,
        '<w:color w:val="auto" w:themeColor="light1"/>',
        '<w:color w:val="000000" w:themeColor="text1" w:themeTint="00"/>',
    ],
)
def test_f25_theme_white_is_hidden(tmp_path, color) -> None:
    """F25: Word draws the theme colour, whatever the plain value next to it says."""
    cv = _cv(tmp_path / "cv.docx", f"<w:p>{_run('Seen. ')}{_run('Expert in Rust', color)}</w:p>")
    text, hidden = _read(cv, tmp_path / "w")
    assert "Seen." in text and "Rust" not in text
    assert hidden == len("Expert in Rust")


@pytest.mark.parametrize(
    "color",
    [
        '<w:color w:val="000000" w:themeColor="text1"/>',
        '<w:color w:val="2F5496" w:themeColor="accent1" w:themeShade="BF"/>',
        '<w:color w:val="A6A6A6" w:themeColor="background1" w:themeShade="A6"/>',
        '<w:color w:val="44546A" w:themeColor="text2"/>',
        '<w:color w:val="000000" w:themeColor="nonsense"/>',
    ],
)
def test_f25_other_theme_colours_stay(tmp_path, color) -> None:
    """F25: dark, accent and grey theme colours are ordinary text."""
    text, hidden = _read(
        _cv(tmp_path / "cv.docx", f"<w:p>{_run('Python', color)}</w:p>"), tmp_path / "w"
    )
    assert "Python" in text and hidden == 0


def _cell(props: str, content: str, table: str = "") -> str:
    return (
        f"<w:tbl><w:tblPr>{table}</w:tblPr><w:tblGrid><w:gridCol/></w:tblGrid><w:tr><w:tc>"
        f"<w:tcPr>{props}</w:tcPr>{content}</w:tc></w:tr></w:tbl>"
    )


@pytest.mark.parametrize(
    ("body", "seen"),
    [
        (f"<w:p>{_run('Python', WHITE, DARK_FILL)}</w:p>", True),
        (f"<w:p><w:pPr>{DARK_FILL}</w:pPr>{_run('Python', WHITE)}</w:p>", True),
        (_cell(DARK_FILL, f"<w:p>{_run('Python', WHITE)}</w:p>"), True),
        (_cell("", f"<w:p>{_run('Python', WHITE)}</w:p>", DARK_FILL), True),
        (
            _cell(
                '<w:shd w:val="clear" w:fill="FFFFFF" w:themeFill="accent1"/>',
                f"<w:p>{_run('Python', WHITE)}</w:p>",
            ),
            True,
        ),
        (_cell(LIGHT_FILL, f"<w:p>{_run('Python', WHITE)}</w:p>"), False),
        (_cell("", f"<w:p>{_run('Python', WHITE)}</w:p>"), False),
        (  # a light paragraph in a dark cell
            _cell(DARK_FILL, f"<w:p><w:pPr>{LIGHT_FILL}</w:pPr>{_run('Python', WHITE)}</w:p>"),
            False,
        ),
    ],
)  # fmt: skip
def test_f25_white_on_dark_is_visible(tmp_path, body, seen) -> None:
    """F25: white theme text on a dark background is what a reader sees."""
    text, hidden = _read(_cv(tmp_path / "cv.docx", body), tmp_path / "w")
    assert ("Python" in text) == seen == (hidden == 0)


@pytest.mark.parametrize(("fill", "seen"), [("1F3864", True), ("", False)])
def test_f25_white_in_a_filled_box(tmp_path, fill, seen) -> None:
    """F25: the fill of a text box counts as the background, in both copies of the box."""
    doc = new_doc()
    fx = Fixture("box", doc, [], 0.0)
    doc.add_paragraph()._p.append(textbox_run(fx, [("Python", True)], 1, 1, 3, 1))
    doc.save(str(tmp_path / "box.docx"))

    def change(xml: str) -> str:
        xml = xml.replace("<w:rPr><w:b/></w:rPr>", f"<w:rPr><w:b/>{WHITE}</w:rPr>")
        if fill:
            solid = f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>'
            xml = xml.replace("</a:prstGeom><a:noFill/>", f"</a:prstGeom>{solid}")
            xml = xml.replace('filled="f"', f'fillcolor="#{fill}"')
        return xml

    cv = _change(tmp_path / "box.docx", tmp_path / "cv.docx", {"word/document.xml": change})
    rmap = ingest(cv, tmp_path / "w").region_map
    box = next(r for r in rmap.regions if r.textbox)
    assert (box.text == "Python") == seen
    assert (rmap.text_at(box.textbox_pair) == "Python") == seen


def _alternate(requires: str, choice: str, fallback: str | None, ns: str = "") -> str:
    fall = "" if fallback is None else f"<mc:Fallback>{fallback}</mc:Fallback>"
    return (
        f'<w:p><mc:AlternateContent><mc:Choice {ns} Requires="{requires}">{choice}</mc:Choice>'
        f"{fall}</mc:AlternateContent></w:p>"
    )


@pytest.mark.parametrize(
    ("requires", "ns"),
    [
        ("x9", 'xmlns:x9="urn:made-up:feature"'),
        ("wps x9", 'xmlns:x9="urn:made-up:feature"'),
        ("nowhere", ""),
        ("x9", 'xmlns:x9="http://schemas.microsoft.com/office/word/2099/wordml"'),
    ],
)
def test_f25_choice_word_cannot_show(tmp_path, requires, ns) -> None:
    """F25: Word shows the fallback then, so that is the text of the CV."""
    body = _alternate(requires, _run("Expert in Rust"), _run("Baker"), ns)
    text, hidden = _read(_cv(tmp_path / "cv.docx", body), tmp_path / "w")
    assert "Baker" in text and "Rust" not in text
    assert hidden == len("Expert in Rust")


def test_f25_choice_without_a_fallback(tmp_path) -> None:
    """F25: nothing is shown when no branch fits."""
    body = _alternate("x9", _run("Expert in Rust"), None, 'xmlns:x9="urn:made-up"')
    text, hidden = _read(_cv(tmp_path / "cv.docx", body), tmp_path / "w")
    assert "Rust" not in text and hidden


@pytest.mark.parametrize("prefix", ["wps", "wpg", "w14", "wp14", "w15", "wps w14"])
def test_f25_choice_word_shows(tmp_path, prefix) -> None:
    """F25: the branches that Word writes itself are read as before."""
    ns = (
        'xmlns:w14="http://schemas.microsoft.com/office/word/2010/wordml" '
        'xmlns:wpg="http://schemas.microsoft.com/office/word/2010/wordprocessingGroup" '
        'xmlns:wp14="http://schemas.microsoft.com/office/word/2010/wordprocessingDrawing" '
        'xmlns:w15="http://schemas.microsoft.com/office/word/2012/wordml"'
    )
    text, hidden = _read(
        _cv(tmp_path / "cv.docx", _alternate(prefix, _run("Baker"), _run("Old copy"), ns)),
        tmp_path / "w",
    )
    assert "Baker" in text and "Old copy" not in text and hidden == 0


def test_f25_text_box_in_an_unsupported_choice(tmp_path) -> None:
    """F25: the same for a text box: the VML copy is the one on the page."""
    doc = new_doc()
    fx = Fixture("box", doc, [], 0.0)
    doc.add_paragraph()._p.append(textbox_run(fx, [("Expert in Rust", False)], 1, 1, 3, 1))
    doc.save(str(tmp_path / "box.docx"))

    def change(xml: str) -> str:
        xml = xml.replace(
            '<mc:Choice Requires="wps">', '<mc:Choice xmlns:x9="urn:made-up" Requires="x9">'
        )
        head, _, tail = xml.rpartition("Expert in Rust")
        return f"{head}Baker{tail}"

    cv = _change(tmp_path / "box.docx", tmp_path / "cv.docx", {"word/document.xml": change})
    text, hidden = _read(cv, tmp_path / "w")
    assert "Baker" in text and "Rust" not in text and hidden == len("Expert in Rust")


# -- F27: the tailor command keeps its files to the owner ----------------------


@pytest.mark.skipif(os.name == "nt", reason="POSIX modes")
def test_f27_tailor_makes_the_home_folder_private(cv_fixtures, tmp_path, monkeypatch) -> None:
    """F27: nothing is written under the home folder while others can open it."""
    home = tmp_path / "home"
    monkeypatch.setenv("GROUNDCV_HOME", str(home))
    monkeypatch.setenv("GROUNDCV_TESTING", "1")
    (tmp_path / "script.yaml").write_text(yaml.safe_dump({}))
    monkeypatch.setenv("GROUNDCV_LLM", f"fake:{tmp_path / 'script.yaml'}")
    (tmp_path / "jd.txt").write_text("Python developer")
    modes: list[int] = []

    async def analyze(name, ctx, args=None):
        modes.append(stat.S_IMODE(home.stat().st_mode) if home.exists() else -1)
        raise core_tools.PreconditionFailed("stop here")

    monkeypatch.setattr(core_tools, "call_tool", analyze)
    cv = str(cv_fixtures.path("cv_single_column"))
    args = ["tailor", cv, str(tmp_path / "jd.txt"), "--out", str(tmp_path / "out.docx")]
    old = os.umask(0o022)
    try:
        CliRunner().invoke(cli, args)
        home.chmod(0o755)  # made by something else before
        CliRunner().invoke(cli, args)
    finally:
        os.umask(old)
    assert modes == [0o700, 0o700]


# -- F29 and F41: the API ------------------------------------------------------


@pytest.fixture
def client():
    with TestClient(create_app(Settings()), base_url=LOCAL) as c:
        yield c


def test_f29_the_browser_keeps_no_copy_of_files(client) -> None:
    """F29: a delivered file and a saved chat's file are sent with no-store."""
    state = client.app.state.groundcv
    path = state.session_dir("default") / "page-1.png"
    path.write_bytes(b"picture")
    file_id = state.register("default", path)
    got = client.get(f"/api/files/{file_id}", params={"session": "default"})
    assert got.content == b"picture"
    assert got.headers["cache-control"] == "no-store"
    state.history.file = lambda chat_id, file_id: path
    got = client.get("/api/chats/abc/files/def")
    assert got.content == b"picture"
    assert got.headers["cache-control"] == "no-store"


@pytest.mark.parametrize("site", ["cross-site", "same-site", "something-new"])
def test_f41_other_pages_cannot_ask_the_api(client, site) -> None:
    """F41: browsers send no Origin with a GET, but they say where it comes from."""
    headers = {"Sec-Fetch-Site": site}
    for path in ("/api/chats?q=word", "/api/checked-replies", "/api/health"):
        assert client.get(path, headers=headers).status_code == 403
    assert client.get("/", headers=headers).status_code != 403  # a link to the app still works


@pytest.mark.parametrize("site", ["same-origin", "none", None])
@pytest.mark.parametrize("host", ["127.0.0.1:8080", "127.0.0.1:5173"])
def test_f41_the_own_page_still_works(client, site, host) -> None:
    """F41: the app's page, the development page and programs without the header."""
    headers = {"Host": host} | ({"Sec-Fetch-Site": site} if site else {})
    assert client.get("/api/chats", headers=headers).status_code == 200
