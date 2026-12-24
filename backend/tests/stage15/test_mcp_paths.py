"""S15-T10: CV paths given to the MCP server on a Mac, where /tmp and /var are system links."""

from __future__ import annotations

import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from core import programs
from core.config import Settings
from tests.conftest import not_on_windows

# mcp_server.server imports the mcp package
pytestmark = [pytest.mark.needs_mcp, not_on_windows]


def _ctx(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(settings=Settings(home=tmp_path / "home"))


@pytest.fixture
def system(tmp_path, monkeypatch):
    """A simulated Mac: `tmp` is a system link to `private/tmp`. Returns the link."""
    from mcp_server import server

    root = tmp_path.resolve()
    target = root / "private" / "tmp"
    target.mkdir(parents=True)
    link = root / "tmp"
    link.symlink_to(target, target_is_directory=True)
    monkeypatch.setattr(programs, "is_mac", lambda: True)
    monkeypatch.setattr(server, "MAC_SYSTEM_LINKS", {link: target})
    return link


def test_s15_t10_real_file_under_a_system_link(system, tmp_path) -> None:
    """S15-T10: a real file under the Mac's /tmp is accepted, also in a folder there, and the
    original is not changed."""
    from mcp_server.server import copy_cv

    (system / "deep").mkdir()
    for given in (system / "cv.docx", system / "deep" / "cv2.docx"):
        given.write_bytes(b"cv")
        copy = Path(copy_cv(str(given), _ctx(tmp_path)))
        assert copy.read_bytes() == b"cv" and copy.name == given.name
        assert (tmp_path / "home") in copy.parents
        assert given.read_bytes() == b"cv"


def test_s15_t10_user_links_are_refused(system, tmp_path) -> None:
    """S15-T10: a link made by a user is refused: a file or folder link, inside /tmp or
    elsewhere, and one that leads back into /tmp."""
    from mcp_server.server import FileRefused, copy_cv

    (system / "real").mkdir()
    real = system / "real" / "cv.docx"
    real.write_bytes(b"cv")
    outside = tmp_path / "outside.docx"
    outside.write_bytes(b"cv")
    links = {
        system / "to-file.docx": real,
        system / "to-outside.docx": outside,
        tmp_path / "into-tmp.docx": real,
        system / "folder": system / "real",
        tmp_path / "other-tmp": system,
    }
    for link, target in links.items():
        link.symlink_to(target)
    for path in (
        system / "to-file.docx",
        system / "to-outside.docx",
        tmp_path / "into-tmp.docx",
        system / "folder" / "cv.docx",
        tmp_path / "other-tmp" / "real" / "cv.docx",
    ):
        with pytest.raises(FileRefused, match="not a link"):
            copy_cv(str(path), _ctx(tmp_path))
    assert not (tmp_path / "home").exists()


def test_s15_t10_system_link_that_leads_elsewhere(system, tmp_path) -> None:
    """S15-T10: the link is accepted only while it leads where macOS puts it."""
    from mcp_server.server import FileRefused, copy_cv

    other = tmp_path / "other"
    other.mkdir()
    (other / "cv.docx").write_bytes(b"cv")
    system.unlink()
    system.symlink_to(other, target_is_directory=True)
    with pytest.raises(FileRefused):
        copy_cv(str(system / "cv.docx"), _ctx(tmp_path))


def test_s15_t10_only_the_two_mac_links(system, tmp_path, monkeypatch) -> None:
    """S15-T10: on Linux no link is accepted, and the Mac list holds /tmp and /var only."""
    from mcp_server.server import FileRefused, copy_cv

    monkeypatch.setattr(programs, "is_mac", lambda: False)
    (system / "cv.docx").write_bytes(b"cv")
    with pytest.raises(FileRefused, match="not a link"):
        copy_cv(str(system / "cv.docx"), _ctx(tmp_path))


def test_s15_t10_list_of_system_links() -> None:
    """S15-T10: nothing but the two links macOS makes is on the list."""
    from mcp_server.server import MAC_SYSTEM_LINKS

    assert {str(k): str(v) for k, v in MAC_SYSTEM_LINKS.items()} == {
        "/tmp": "/private/tmp",
        "/var": "/private/var",
    }


@pytest.mark.needs_mac
def test_s15_t10_real_tmp_of_a_mac(tmp_path) -> None:
    """S15-T10 on a real Mac: a file in the real /tmp is accepted, a link there is not."""
    from mcp_server.server import FileRefused, copy_cv

    name = f"groundcv-test-{uuid.uuid4().hex}"
    given, link = Path("/tmp") / f"{name}.docx", Path("/tmp") / f"{name}-link.docx"
    try:
        given.write_bytes(b"cv")
        link.symlink_to(given)
        assert Path(copy_cv(str(given), _ctx(tmp_path))).read_bytes() == b"cv"
        with pytest.raises(FileRefused, match="not a link"):
            copy_cv(str(link), _ctx(tmp_path))
    finally:
        link.unlink(missing_ok=True)
        given.unlink(missing_ok=True)
