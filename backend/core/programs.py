"""Finding the separate programs GroundCV starts (Stages 15, 16): LibreOffice and fontconfig.

PATH comes first. On a Mac, LibreOffice is usually only in the Applications folder, and an app
started by launchd gets a short PATH without Homebrew's folder, so both are searched as well.
On Windows, LibreOffice does not add itself to PATH, so its usual folders are searched.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

MAC_BIN_DIRS = (Path("/opt/homebrew/bin"),)
MAC_LIBREOFFICE_APPS = (
    Path("/Applications/LibreOffice.app"),
    Path("~/Applications/LibreOffice.app"),
)
# Without this flag each program that GroundCV starts on Windows would flash a window.
NO_WINDOW: int = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def is_mac() -> bool:
    return sys.platform == "darwin"


def is_windows() -> bool:
    return sys.platform == "win32"


def windows_tool(name: str) -> str:
    """The full path of a program that comes with Windows."""
    return str(Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32" / f"{name}.exe")


def windows_libreoffice_folders() -> list[Path]:
    """The LibreOffice folders that exist here, in search order (empty on other systems)."""
    if not is_windows():
        return []
    roots = [os.environ.get(name) for name in ("ProgramW6432", "ProgramFiles")]
    if local := os.environ.get("LOCALAPPDATA"):
        roots.append(str(Path(local) / "Programs"))
    folders = [Path(root) / "LibreOffice" for root in dict.fromkeys(roots) if root]
    return [folder for folder in folders if (folder / "program/soffice.exe").is_file()]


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
    if found is None and (folders := windows_libreoffice_folders()):
        found = str(folders[0] / "program/soffice.exe")
    return found
