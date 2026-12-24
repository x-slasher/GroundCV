"""Finding the separate programs GroundCV starts (Stage 15): LibreOffice and fontconfig.

PATH comes first. On a Mac, LibreOffice is usually only in the Applications folder, and an app
started by launchd gets a short PATH without Homebrew's folder, so both are searched as well.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

MAC_BIN_DIRS = (Path("/opt/homebrew/bin"),)
MAC_LIBREOFFICE_APPS = (
    Path("/Applications/LibreOffice.app"),
    Path("~/Applications/LibreOffice.app"),
)


def is_mac() -> bool:
    return sys.platform == "darwin"


def find(name: str) -> str | None:
    """The full path of program `name`, or None."""
    found = shutil.which(name)
    if found is None and is_mac():
        found = shutil.which(name, path=os.pathsep.join(map(str, MAC_BIN_DIRS)))
    return found


def mac_libreoffice_apps() -> list[Path]:
    """The LibreOffice.app folders that exist here, in search order (empty on Linux)."""
    if not is_mac():
        return []
    apps = [app.expanduser() for app in MAC_LIBREOFFICE_APPS]
    return [app for app in apps if (app / "Contents/MacOS/soffice").is_file()]


def libreoffice() -> str | None:
    """The full path of LibreOffice's `soffice`, or None when it is not installed."""
    found = find("soffice") or find("libreoffice")
    if found is None:
        apps = mac_libreoffice_apps()
        found = str(apps[0] / "Contents/MacOS/soffice") if apps else None
    return found
