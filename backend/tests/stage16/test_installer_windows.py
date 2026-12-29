"""S16-T09 to T13: install.ps1 and uninstall.ps1 with stub programs and temporary folders, so no
real installation is touched. On Windows they run in Windows PowerShell 5.1; elsewhere in `pwsh`
when it is installed (dry runs and refusals only)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
WINDOWS = sys.platform == "win32"
pytestmark = pytest.mark.needs_windows(or_program="pwsh")
only_windows = pytest.mark.needs_windows


class PC:
    """A simulated Windows 11 computer with Ollama and uv."""

    def __init__(self, tmp_path: Path, project: str = "code/groundcv") -> None:
        self.base = tmp_path.resolve()
        self.bin, self.home = self.base / "bin", self.base / "user"
        self.calls = self.base / "calls.log"
        self.startup = self.base / "startup"
        self.root = self.home / project
        for folder in (self.bin, self.startup, self.root / "backend/.venv/Scripts",
                       self.root / "frontend/dist"):  # fmt: skip
            folder.mkdir(parents=True)
        for script in ("install.ps1", "uninstall.ps1"):
            shutil.copy(REPO / script, self.root / script)
        self.env = {
            "USERPROFILE": str(self.home), "LOCALAPPDATA": str(self.base / "local"),
            "PROCESSOR_ARCHITECTURE": "AMD64", "GROUNDCV_TESTING": "1",
            "GROUNDCV_TEST_BUILD": "26100", "GROUNDCV_TEST_STARTUP": str(self.startup),
            "ProgramFiles": str(self.base / "pf"), "ProgramW6432": str(self.base / "pf"),
        }  # fmt: skip
        self.stub("ollama", list_="NAME ID\nqwen3-embedding:0.6b abc", version="0.40.17")
        self.stub("uv", version="uv 0.9")
        self.stub("winget")

    def stub(self, name: str, *, list_: str = "", version: str = "", code: int = 0) -> None:
        """A program that notes how it was called. `list` and the version are answered."""
        body = (
            "import sys\n"
            f"line = ' '.join([{name!r}, *sys.argv[1:]])\n"
            f"open({str(self.calls)!r}, 'a').write(line + '\\n')\n"
            f"if sys.argv[1:] == ['list']: print({list_!r})\n"
            f"elif sys.argv[1:2] in (['--version'], ['-p']): print({version!r})\n"
            f"sys.exit({code})\n"
        )
        script = self.bin / f"{name}.py"
        script.write_text(body, encoding="utf-8")
        if WINDOWS:
            cmd = self.bin / f"{name.removesuffix('.cmd')}.cmd"
            cmd.write_text(f'@"{sys.executable}" "{script}" %*\n@exit /b %ERRORLEVEL%\n')
        else:
            cmd = self.bin / name
            cmd.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
            cmd.chmod(0o755)

    def with_node(self, version: str = "22.12.0") -> PC:
        self.stub("node", version=version)
        self.stub("npm.cmd")
        return self

    def run(self, script: str, *args: str, stdin: str = "", **env: str):
        shell = "powershell" if WINDOWS else shutil.which("pwsh")
        own = {k: v for k, v in os.environ.items() if not k.upper().startswith(
            ("GROUNDCV_", "ONEDRIVE", "PROGRAMFILES", "PROGRAMW6432", "PATH"))}  # fmt: skip
        system = [os.path.join(os.environ["SYSTEMROOT"], "System32")] if WINDOWS else []
        path = os.pathsep.join([str(self.bin), *system])
        options = ["-NoProfile", "-NonInteractive"]
        options += ["-ExecutionPolicy", "Bypass"] if WINDOWS else []
        if WINDOWS:
            own["PATHEXT"] = ".COM;.EXE;.BAT;.CMD"
        return subprocess.run(
            [shell, *options, "-File", str(self.root / script), *args],
            input=stdin, capture_output=True, text=True, timeout=240,
            env={**own, **self.env, "PATH": path, "POWERSHELL_TELEMETRY_OPTOUT": "1", **env},
        )  # fmt: skip

    def listing(self) -> list[Path]:
        """Everything in the home folder. PowerShell itself makes empty folders in AppData, so
        only files count there."""
        return sorted(
            p for p in self.home.rglob("*")
            if p.is_file() or "AppData" not in p.relative_to(self.home).parts
        )  # fmt: skip

    def changes(self) -> list[str]:
        """Calls that would change something on a real computer."""
        lines = self.calls.read_text().splitlines() if self.calls.exists() else []
        verbs = ("winget install", "uv sync", "uv run", "ollama pull", "npm.cmd ")
        return [c for c in lines if c.startswith(verbs)]


def test_s16_t09_dry_run(tmp_path) -> None:
    """S16-T09: the dry run lists the packages, the models with sizes and the shortcut, and
    changes nothing."""
    pc = PC(tmp_path)
    before = pc.listing()
    got = pc.run("install.ps1", "-DryRun", "-Yes")
    assert got.returncode == 0, got.stdout + got.stderr
    for text in (
        "winget install --id OpenJS.NodeJS.LTS --exact",
        "winget install --id TheDocumentFoundation.LibreOffice --exact",
        "Would download gemma4:e4b (6.6 GB).",
        "qwen3-embedding:0.6b: installed.",
        "download_models.py --yes --dry-run",
        "run build",
        "GroundCV.lnk",
        "pythonw.exe -m core.background groundcv",
        "http://127.0.0.1:8080",
    ):
        assert text in got.stdout, text
    assert pc.changes() == [] and list(pc.startup.iterdir()) == []
    assert pc.listing() == before


@pytest.mark.parametrize(
    ("change", "words"),
    [
        ({"PROCESSOR_ARCHITECTURE": "ARM64"}, "Intel or AMD"),
        ({"GROUNDCV_TEST_BUILD": "19045"}, "needs Windows 11"),
        ("no ollama", "https://ollama.com/download"),
        ("ollama stopped", "Ollama is not running"),
        ("project in OneDrive", "The project folder is inside OneDrive"),
        ("data in OneDrive", "The GroundCV data folder is inside OneDrive"),
        ("old node", "too old"),
        ("no node", "without Node.js"),
        ("no uv", "without uv"),
    ],
)
def test_s16_t10_refuses_before_changing(tmp_path, change, words) -> None:
    """S16-T10: each unsupported set-up stops with a clear message before anything changes."""
    pc = PC(tmp_path).with_node()
    env = change if isinstance(change, dict) else {}
    if change == "no ollama":
        for file in pc.bin.glob("ollama*"):
            file.unlink()
    elif change == "ollama stopped":
        pc.stub("ollama", code=1)
    elif change == "project in OneDrive":
        env = {"OneDrive": str(pc.home / "CODE") if WINDOWS else str(pc.home / "code")}
    elif change == "data in OneDrive":
        cloud = pc.home / "OneDrive"
        env = {"OneDriveConsumer": str(cloud), "GROUNDCV_HOME": str(cloud / "data")}
    elif change == "old node":
        pc.with_node("22.11.0")
    elif change in ("no node", "no uv"):
        for file in pc.bin.glob("node*" if change == "no node" else "uv*"):
            file.unlink()
    got = pc.run("install.ps1", stdin="n\n" * 9, **env)
    assert got.returncode == 1 and words in got.stdout, got.stdout + got.stderr
    assert pc.changes() == []


@pytest.mark.parametrize(
    ("version", "ok"),
    [("18.20.4", False), ("20.18.3", False), ("20.19.0", True), ("21.7.3", False),
     ("22.11.0", False), ("22.12.0", True), ("23.0.0", True), ("24.1.0", True)],
)  # fmt: skip
def test_s16_t13_node_rule(tmp_path, version, ok) -> None:
    """S16-T13: the same Node.js versions as install.sh."""
    got = PC(tmp_path).with_node(version).run("install.ps1", "-DryRun", "-Yes")
    assert got.returncode == 0 and ("20.19 or newer" not in got.stdout) is ok, got.stdout


def test_s16_t12_uninstall(tmp_path) -> None:
    """S16-T12: the dry run removes nothing; a real run removes the shortcut and built files and
    keeps the profile unless the answer is yes."""
    pc = PC(tmp_path)
    data = pc.home / ".groundcv"
    data.mkdir()
    link = pc.startup / "GroundCV.lnk"
    for file in (link, data / "profile.db", data / "server.log"):
        file.write_text("x")
    assert pc.run("uninstall.ps1", "-DryRun", stdin="y\n").returncode == 0
    assert link.exists() and data.exists() and (pc.root / "backend/.venv").exists()
    got = pc.run("uninstall.ps1", stdin="n\n")
    assert got.returncode == 0 and "Kept." in got.stdout, got.stdout + got.stderr
    assert not link.exists() and not (data / "server.log").exists()
    assert not (pc.root / "backend/.venv").exists() and not (pc.root / "frontend/dist").exists()
    assert (data / "profile.db").exists()
    assert pc.run("uninstall.ps1", stdin="y\n").returncode == 0 and not data.exists()


@only_windows
def test_s16_t11_install(tmp_path) -> None:
    """S16-T11: a real run on Windows, with stubs, writes a shortcut that starts GroundCV without
    a window from the project folder, and says so when it does not answer."""
    pc = PC(tmp_path).with_node()
    shutil.copy(
        Path(os.environ["SYSTEMROOT"]) / "System32/where.exe",
        pc.root / "backend/.venv/Scripts/pythonw.exe",
    )  # a harmless program that ends at once
    home = str(tmp_path / "my data")
    got = pc.run("install.ps1", "-Yes", GROUNDCV_HOME=home)
    assert got.returncode == 1 and "did not start" in got.stdout, got.stdout + got.stderr
    steps = [c.split()[0] + " " + c.split()[1] for c in pc.changes()]
    assert steps == ["winget install", "ollama pull", "uv sync", "uv run", "npm.cmd --prefix",
                     "npm.cmd --prefix"]  # fmt: skip
    read = (
        "$l = (New-Object -ComObject WScript.Shell).CreateShortcut($env:LINK); "
        "$l.TargetPath; $l.Arguments; $l.WorkingDirectory"
    )
    shown = subprocess.run(
        ["powershell", "-NoProfile", "-Command", read], capture_output=True, text=True,
        env={**os.environ, "LINK": str(pc.startup / "GroundCV.lnk")}, check=True,
    ).stdout.splitlines()  # fmt: skip
    assert shown[0].lower().endswith(r"backend\.venv\scripts\pythonw.exe")
    assert shown[1] == f'-m core.background groundcv --home "{home}"'
    assert shown[2].lower().endswith("backend")


def test_s16_t09_plain_ascii() -> None:
    """Windows PowerShell 5.1 reads a file without a mark as the old Windows character set."""
    for script in ("install.ps1", "uninstall.ps1"):
        assert (REPO / script).read_bytes().isascii()


def test_path_does_not_grow_with_each_installed_program(tmp_path) -> None:
    """The installer reads the PATH again after each program. Each folder is added once: `cmd`
    finds no program at all when the PATH passes about 8,000 characters, and the web app was then
    not built ("tsc is not recognized", first real install on 2026-12-30)."""
    pc = PC(tmp_path)
    script = pc.root / "update-path.ps1"
    script.write_text(
        "$ast = [Management.Automation.Language.Parser]::ParseFile("
        f"'{pc.root / 'install.ps1'}', [ref]$null, [ref]$null)\n"
        "$found = $ast.Find({ param($n) $n.Name -eq 'Update-Path' }, $true)\n"
        ". ([ScriptBlock]::Create($found.Extent.Text))\n"
        "$env:OS = 'Windows_NT'\n"
        "$env:Path = 'C:\\First;C:\\Second\\;;c:\\first;C:\\Third'\n"
        "1..3 | ForEach-Object { Update-Path }\n"
        "Write-Output $env:Path\n",
        encoding="ascii",
    )
    got = pc.run("update-path.ps1")
    assert got.returncode == 0, got.stdout + got.stderr
    folders = [f.rstrip("\\").lower() for f in got.stdout.strip().split(";")]
    assert folders[:3] == ["c:\\first", "c:\\second", "c:\\third"]  # the order is kept
    assert len(folders) == len(set(folders)) and "" not in folders
