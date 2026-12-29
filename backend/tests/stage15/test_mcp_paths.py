"""S15-T10: a CV path given to the MCP server may not lead through a linked folder."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.config import Settings

pytestmark = pytest.mark.needs_mcp  # mcp_server.server imports the mcp package


def test_s15_t10_linked_folder_is_refused(tmp_path) -> None:
    from mcp_server.server import FileRefused, copy_cv

    ctx = SimpleNamespace(settings=Settings(home=tmp_path / "home"))
    root = tmp_path.resolve()
    (root / "real").mkdir()
    (root / "real/cv.docx").write_bytes(b"cv")
    (root / "folder").symlink_to(root / "real")
    with pytest.raises(FileRefused, match="not a link"):
        copy_cv(str(root / "folder/cv.docx"), ctx)
    assert not (tmp_path / "home").exists()
