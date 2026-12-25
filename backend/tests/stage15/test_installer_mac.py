"""S15-T11 to T16: install.sh and uninstall.sh on a Mac, and unchanged steps on Linux.

The scripts run against a PATH that holds only harmless system tools and stubs, a temporary HOME
and a copy of the project folder, so no real installation is touched.
"""

from __future__ import annotations

import json
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tests.conftest import not_on_windows

pytestmark = not_on_windows  # shell scripts stand in for the programs

REPO = Path(__file__).resolve().parents[3]
TOOLS = ("sh", "sed", "awk", "grep", "head", "tr", "cat", "mkdir", "chmod", "dirname", "rm",
         "sleep", "id")  # fmt: skip
LABEL = "com.groundcv.app"
ON_A_MAC = sys.platform == "darwin"
NOT_ON_A_MAC = pytest.mark.skipif(ON_A_MAC, reason="the Linux steps read /etc/os-release")

# Steps of the Linux dry run (--dry-run --yes) before Stage 15, every package missing. Only
# poppler-utils was taken out (DECISIONS 52).
LINUX_STEPS = """\
== Checking the system
  Free disk space: 50 GB
== Ollama
  Found: ollama version is 0.40.17
== System packages
  $ sudo apt-get update
  $ sudo apt-get install -y libreoffice-writer fonts-crosextra-carlito fonts-crosextra-caladea \
fonts-liberation fontconfig nodejs npm curl
== uv (Python package manager)
  Found: uv 0.9
== Language models (Ollama)
  Would download gemma4:e4b (6.6 GB).
  qwen3-embedding:0.6b: installed.
== Python dependencies
  Optional: the MCP server lets an MCP assistant use GroundCV (groundcv mcp).
  Results it returns go to that assistant, which may run in the cloud.
  $ uv sync --project ROOT/backend --no-dev
== ONNX models (reranker and grounding check)
  $ uv run --project ROOT/backend python ROOT/backend/scripts/download_models.py --yes --dry-run
== Web app
  Node.js 20.19 or newer in version 20, or 22.12 or newer, is needed to build the web app \
(found: 0).
  Install a newer Node.js (for example from https://nodejs.org) and run this again.
== App folder and service
  $ mkdir -p HOME/.groundcv
  $ chmod 700 HOME/.groundcv
  Service file: HOME/.config/systemd/user/groundcv.service
  Launcher: HOME/.local/bin/groundcv-app
  No user systemd here; start GroundCV with: HOME/.local/bin/groundcv-app
== Done
  Open http://127.0.0.1:8080 in your browser."""


class Machine:
    """A simulated computer: stub programs, a temporary HOME and a copy of the project."""

    def __init__(self, tmp_path: Path, project: str = "code/groundcv") -> None:
        self.base = tmp_path.resolve()
        self.bin = self.base / "bin"
        self.home = self.base / "home"
        self.calls = self.base / "calls.log"
        self.loaded = self.base / "agent-loaded"
        self.root = self.home / project
        self.bin.mkdir()
        for folder in ("backend/.venv", "backend/scripts", "frontend/dist"):
            (self.root / folder).mkdir(parents=True)
        for script in ("install.sh", "uninstall.sh"):
            shutil.copy(REPO / script, self.root / script)
        for tool in TOOLS:
            (self.bin / tool).symlink_to(shutil.which(tool) or f"/bin/{tool}")
        self.stub("df", 'echo "Filesystem 1024-blocks Used Available Capacity Mounted"\n'
                        'echo "/dev/x 100000000 1 52428800 1% /"')  # fmt: skip
        self.stub("ollama", 'case "$1" in list) printf "NAME ID\\nqwen3-embedding:0.6b abc\\n" ;; '
                            '--version) echo "ollama version is 0.40.17" ;; esac')  # fmt: skip
        self.stub("uv", '[ "$1" = "--version" ] && echo "uv 0.9"; exit 0')

    def stub(self, name: str, body: str) -> None:
        path = self.bin / name
        path.write_text(f'#!/bin/sh\necho "{name} $*" >> "{self.calls}"\n{body}\n')
        path.chmod(0o755)

    def linux(self) -> Machine:
        self.stub("uname", "echo Linux")
        self.stub("sudo", "exit 0")
        return self

    def mac(self, chip: str = "arm64", version: str = "15.2", memory_gb: int = 16) -> Machine:
        self.stub("uname", f'if [ "$1" = "-m" ]; then echo {chip}; else echo Darwin; fi')
        self.stub("sw_vers", f"echo {version}")
        self.stub("sysctl", f'case "$2" in hw.memsize) echo {memory_gb * 1024**3} ;; *) exit 1 ;; '
                            "esac")  # fmt: skip
        self.stub("brew", '[ "$1" = "--version" ] && echo "Homebrew 5.0.0"; exit 0')
        self.stub("open", "exit 0")
        self.stub("curl", "exit 0")
        # The agent is loaded or not; loading it twice is an error, as with the real launchctl.
        self.stub(
            "launchctl",
            f'case "$1 $2" in\n'
            f'  "print "*/{LABEL}) [ -f "{self.loaded}" ] ;;\n'
            f'  "print "*) exit 0 ;;\n'
            f'  "bootout "*) rm "{self.loaded}" ;;\n'
            f'  "bootstrap "*) [ ! -f "{self.loaded}" ] && : > "{self.loaded}" ;;\n'
            f"esac",
        )
        return self

    def with_node(self) -> Machine:
        self.stub("node", "echo 22.12.0")
        self.stub("npm", "exit 0")
        return self

    def run(
        self, script: str, *args: str, stdin: str = "", bash: str = "", **env: str
    ) -> subprocess.CompletedProcess:
        return subprocess.run(
            [bash or shutil.which("bash") or "/bin/bash", str(self.root / script), *args],
            input=stdin,
            capture_output=True,
            text=True,
            env={"HOME": str(self.home), "PATH": str(self.bin), **env},
            timeout=60,
        )

    def called(self) -> list[str]:
        return self.calls.read_text().splitlines() if self.calls.exists() else []

    def changes(self) -> list[str]:
        """Calls that would change something on a real computer."""
        verbs = ("brew install", "uv sync", "uv run", "ollama pull", "npm ", "sudo ", "open ",
                 "launchctl bootstrap", "launchctl bootout", "launchctl enable")  # fmt: skip
        return [c for c in self.called() if c.startswith(verbs)]

    @property
    def plist(self) -> Path:
        return self.home / "Library/LaunchAgents" / f"{LABEL}.plist"

    @property
    def launcher(self) -> Path:
        return self.home / ".local/bin/groundcv-app"


def test_s15_t11_mac_dry_run(tmp_path: Path) -> None:
    """S15-T11: the dry run on a simulated Mac lists the Homebrew packages, the models with
    sizes and the agent, and changes nothing. No apt or systemctl appears."""
    pc = Machine(tmp_path).mac()
    got = pc.run("install.sh", "--dry-run", "--yes")
    assert got.returncode == 0, got.stdout + got.stderr
    assert got.stderr == ""
    if not Path("/Applications/LibreOffice.app").exists():
        assert "$ brew install --cask libreoffice" in got.stdout
    assert "$ brew install node" in got.stdout
    assert "Would download gemma4:e4b (6.6 GB)." in got.stdout
    assert "qwen3-embedding:0.6b: installed." in got.stdout
    assert str(pc.plist) in got.stdout and "$ launchctl bootstrap gui/" in got.stdout
    for word in ("apt", "systemctl", "systemd", "sudo", "poppler"):
        assert word not in got.stdout.replace(str(pc.home), "HOME")
    assert pc.changes() == []
    assert not pc.plist.exists() and not pc.launcher.exists()
    assert not (pc.home / ".groundcv").exists()


def test_s15_t11_mac_packages_only_when_missing_and_after_asking(tmp_path: Path) -> None:
    """S15-T11: nothing is asked for what is there; "n" installs nothing."""
    pc = Machine(tmp_path).mac().with_node()
    pc.stub("soffice", "exit 0")
    present = pc.run("install.sh", "--dry-run", "--yes")
    assert present.returncode == 0 and "brew install" not in present.stdout
    (pc.bin / "soffice").unlink()
    asked = pc.run("install.sh", "--dry-run", stdin="n\nn\nn\nn\n")
    assert asked.returncode == 0, asked.stdout + asked.stderr
    assert "brew install" not in asked.stdout
    if not Path("/Applications/LibreOffice.app").exists():
        assert "Install LibreOffice with Homebrew?" in asked.stdout


def test_s15_t11_memory_warning_does_not_stop(tmp_path: Path) -> None:
    pc = Machine(tmp_path).mac(memory_gb=8).with_node()
    got = pc.run("install.sh", "--dry-run", "--yes")
    assert got.returncode == 0
    assert "Memory: 8 GB" in got.stdout and "16 GB" in got.stdout


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("intel", "Apple silicon"),
        ("rosetta", "Rosetta"),
        ("macos13", "macOS 14"),
        ("no_brew", "https://brew.sh"),
        ("no_ollama", "https://ollama.com/download"),
        ("ollama_closed", "Open the Ollama app"),
        ("Desktop/groundcv", "Desktop"),
        ("desktop/groundcv", "Desktop"),
        ("Documents/code/groundcv", "Documents"),
        ("Downloads/groundcv", "Downloads"),
        ("Library/Mobile Documents/com~apple~CloudDocs/groundcv", "iCloud Drive"),
    ],
)
def test_s15_t12_mac_refusals(tmp_path: Path, case: str, message: str) -> None:
    """S15-T12: the installer stops with a clear message before changing anything."""
    pc = Machine(tmp_path, case if "/" in case else "code/groundcv").mac().with_node()
    if case == "no_ollama" and Path("/Applications/Ollama.app").exists():
        pytest.skip("this Mac has the Ollama app, and the installer finds it")
    if case == "no_brew" and Path("/opt/homebrew/bin/brew").exists():
        (pc.bin / "brew").unlink()
        assert "Homebrew" in pc.run("install.sh", "--dry-run", "--yes").stdout  # found there
        return
    if case in ("intel", "rosetta"):
        pc.mac(chip="x86_64")
        if case == "rosetta":
            pc.stub("sysctl", "echo 1")
    elif case == "macos13":
        pc.mac(version="13.7.1")
    elif case == "no_brew":
        (pc.bin / "brew").unlink()
    elif case == "no_ollama":
        (pc.bin / "ollama").unlink()
    elif case == "ollama_closed":
        pc.stub("ollama", '[ "$1" = "--version" ]')
    got = pc.run("install.sh", "--yes")
    assert got.returncode == 1, got.stdout + got.stderr
    assert message in got.stdout + got.stderr
    assert pc.changes() == []
    assert not pc.plist.exists() and not (pc.home / ".groundcv").exists()


def test_s15_t12_a_folder_with_a_similar_name_is_fine(tmp_path: Path) -> None:
    pc = Machine(tmp_path, "Documents-old/groundcv").mac().with_node()
    assert pc.run("install.sh", "--dry-run", "--yes").returncode == 0


@pytest.mark.parametrize("link", ["project", "data"])
def test_s15_t12_links_into_a_blocked_folder(tmp_path: Path, link: str) -> None:
    """S15-T12: a link does not hide that the real folder is in Documents."""
    pc = Machine(tmp_path, "Documents/groundcv" if link == "project" else "groundcv").mac()
    pc.with_node()
    env = {}
    if link == "project":
        (pc.home / "app").symlink_to(pc.root)
        pc.root = pc.home / "app"
    else:
        (pc.home / "Documents").mkdir()
        (pc.home / "docs").symlink_to(pc.home / "Documents")
        env["GROUNDCV_HOME"] = str(pc.home / "docs/not yet/there")
    got = pc.run("install.sh", "--yes", **env)
    assert got.returncode == 1 and "is inside Documents" in got.stderr
    assert pc.changes() == []


@pytest.mark.parametrize("node", ["old", "broken", "declined"])
def test_s15_t12_stops_without_node_before_downloading(tmp_path: Path, node: str) -> None:
    """S15-T12: without a usable Node.js the install stops before any package or model."""
    pc = Machine(tmp_path).mac()
    if node != "declined":
        pc.stub("node", "echo 22.11.0" if node == "old" else "exit 1")
    got = pc.run("install.sh", *([] if node == "declined" else ["--yes"]), stdin="n\n")
    assert got.returncode == 1 and "Node.js" in got.stdout
    assert pc.changes() == []


def test_s15_t11_ollama_app_without_its_command(tmp_path: Path) -> None:
    """The Ollama app is found when the user did not let it add `ollama` to the PATH."""
    pc = Machine(tmp_path).mac().with_node()
    inside = pc.home / "Applications/Ollama.app/Contents/Resources"
    inside.mkdir(parents=True)
    (pc.bin / "ollama").rename(inside / "ollama")
    got = pc.run("install.sh", "--dry-run", "--yes")
    assert got.returncode == 0, got.stdout + got.stderr
    assert "qwen3-embedding:0.6b: installed." in got.stdout


def test_s15_t11_homebrew_does_not_ask_again(tmp_path: Path) -> None:
    """Homebrew asks before installing dependencies; this script has already asked."""
    pc = Machine(tmp_path).mac().with_node()
    (pc.bin / "uv").unlink()
    pc.stub("brew", f'[ "$1" = install ] && echo "no-ask=$HOMEBREW_NO_ASK" >> "{pc.calls}"; exit 1')
    pc.run("install.sh", "--yes")
    assert "no-ask=1" in pc.called()


@NOT_ON_A_MAC
def test_s15_t13_linux_steps_unchanged(tmp_path: Path) -> None:
    """S15-T13: on simulated Ubuntu the dry run prints the same steps as before this stage,
    apart from Poppler."""
    pc = Machine(tmp_path).linux()
    got = pc.run("install.sh", "--dry-run", "--yes")
    assert got.returncode == 0, got.stdout + got.stderr
    text = got.stdout.replace(str(pc.root), "ROOT").replace(str(pc.home), "HOME")
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("  OS: ")]
    assert lines == LINUX_STEPS.splitlines()
    assert pc.changes() == []


def _install(pc: Machine, bash: str = "") -> None:
    """A run that is not dry, with every optional question answered no."""
    pc.with_node().stub("soffice", "exit 0")
    got = pc.run("install.sh", stdin="n\nn\n", bash=bash)
    assert got.returncode == 0, got.stdout + got.stderr
    assert "unbound variable" not in got.stderr


def test_s15_t14_agent_file(tmp_path: Path) -> None:
    """S15-T14: the agent file is valid, also with a space, `&` and `<` in the folder name; it
    starts `groundcv serve` and sets no address."""
    pc = Machine(tmp_path, "My apps & <tools>/groundcv").mac()
    _install(pc)
    agent = plistlib.loads(pc.plist.read_bytes())
    backend = str(pc.root / "backend")
    assert agent["Label"] == LABEL
    args = agent["ProgramArguments"]
    assert args[0] == str(pc.bin / "uv") and args[-2:] == ["groundcv", "serve"]
    assert args[args.index("--project") + 1] == backend == agent["WorkingDirectory"]
    assert agent["RunAtLoad"] is True and agent["KeepAlive"] == {"SuccessfulExit": False}
    log = pc.home / ".groundcv/server.log"
    assert agent["StandardOutPath"] == agent["StandardErrorPath"] == str(log)
    assert log.stat().st_mode & 0o777 == 0o600
    assert agent["EnvironmentVariables"] == {"GROUNDCV_HOME": str(pc.home / ".groundcv")}
    assert "0.0.0.0" not in pc.plist.read_text() and "HOST" not in pc.plist.read_text()
    assert pc.launcher.stat().st_mode & 0o100
    assert "groundcv serve" in pc.launcher.read_text()


def test_s15_t14_second_install_reloads_the_agent(tmp_path: Path) -> None:
    """S15-T14: installing again stops the old agent first, starts one agent and empties the log."""
    pc = Machine(tmp_path).mac()
    _install(pc)
    log = pc.home / ".groundcv/server.log"
    log.write_text("old\n")
    pc.calls.unlink()
    _install(pc)
    verbs = [c.split()[1] for c in pc.called() if c.startswith("launchctl")]
    assert verbs.index("bootout") < verbs.index("bootstrap")
    assert verbs.count("bootstrap") == 1 and pc.loaded.exists()
    assert log.read_text() == ""


def test_s15_t14_a_failed_start_is_explained(tmp_path: Path) -> None:
    pc = Machine(tmp_path).mac().with_node()
    pc.stub("launchctl", f'case "$1 $2" in bootstrap*|print*/{LABEL}) exit 5 ;; esac')
    pc.stub("soffice", "exit 0")
    got = pc.run("install.sh", stdin="n\nn\n")
    assert got.returncode == 1
    assert "macOS did not start GroundCV" in got.stderr and "== Done" not in got.stdout


def test_uninstall_on_a_mac_with_nothing_installed(tmp_path: Path) -> None:
    pc = Machine(tmp_path).mac()
    got = pc.run("uninstall.sh")
    assert got.returncode == 0, got.stderr
    assert "were left in place too" in got.stdout


@pytest.mark.parametrize(
    ("skipped", "passed", "code"), [({}, 2, 0), ({"needs_lo": ["a test"]}, 2, 1), ({}, 0, 1)]
)
def test_mac_ci_fails_on_a_skipped_test(
    tmp_path: Path, skipped: dict, passed: int, code: int
) -> None:
    """Build 9: the Mac job fails if a needs_mac test, or a program it needs, is missing."""
    jobs = yaml.safe_load((REPO / ".github/workflows/ci.yml").read_text())["jobs"]
    steps = jobs["python-mac"]["steps"]
    script = next(s["run"] for s in steps if s.get("name") == "No Mac test was skipped")
    python = script.split("<<'PY'\n", 1)[1].rsplit("PY", 1)[0]
    parts = [Path(s["env"]["GROUNDCV_GATE_SUMMARY"]).name for s in steps if "env" in s]
    assert len(parts) == 3
    for part in parts:
        data = {"outcomes": {"needs_mac": {"passed": passed}}, "skipped": skipped}
        (tmp_path / part).write_text(json.dumps(data))
    got = subprocess.run([sys.executable, "-c", python, str(tmp_path)], capture_output=True)
    assert got.returncode == code, got.stderr


@pytest.mark.parametrize("answer", ["n", "y"])
def test_s15_t15_uninstall_on_a_mac(tmp_path: Path, answer: str) -> None:
    """S15-T15: the dry run lists the agent and the launcher and removes nothing; a real run
    removes both, and the profile only when the answer is yes."""
    pc = Machine(tmp_path).mac()
    _install(pc)
    profile = pc.home / ".groundcv/profile.db"
    profile.write_text("x")
    dry = pc.run("uninstall.sh", "--dry-run", stdin=f"{answer}\n")
    assert dry.returncode == 0, dry.stderr
    assert "$ launchctl bootout gui/" in dry.stdout
    assert f"$ rm -f {pc.plist}" in dry.stdout and f"$ rm -f {pc.launcher}" in dry.stdout
    assert "systemctl" not in dry.stdout
    assert (f"$ rm -rf {pc.home}/.groundcv" in dry.stdout) is (answer == "y")
    assert pc.plist.exists() and pc.launcher.exists() and pc.loaded.exists() and profile.exists()

    done = pc.run("uninstall.sh", stdin=f"{answer}\n")
    assert done.returncode == 0, done.stderr
    assert not pc.plist.exists() and not pc.launcher.exists() and not pc.loaded.exists()
    assert not (pc.home / ".groundcv/server.log").exists()
    assert profile.exists() is (answer == "n")


@pytest.mark.needs_mac
def test_s15_t16_scripts_run_in_bash_3_2(tmp_path: Path) -> None:
    """S15-T16: both scripts run with the Mac's own /bin/bash 3.2, nothing optional chosen."""
    version = subprocess.run(["/bin/bash", "--version"], capture_output=True, text=True).stdout
    assert "version 3.2" in version
    pc = Machine(tmp_path).mac()
    dry = pc.run("install.sh", "--dry-run", stdin="n\n" * 5, bash="/bin/bash")
    assert dry.returncode == 0 and "unbound variable" not in dry.stderr, dry.stderr
    _install(pc, bash="/bin/bash")
    assert plistlib.loads(pc.plist.read_bytes())["Label"] == LABEL
    gone = pc.run("uninstall.sh", stdin="n\n", bash="/bin/bash")
    assert gone.returncode == 0, gone.stderr
    assert not pc.plist.exists()


@pytest.mark.parametrize("system", [pytest.param("linux", marks=NOT_ON_A_MAC), "mac"])
@pytest.mark.parametrize(
    ("version", "ok"),
    [
        ("18.20.4", False),
        ("20.18.3", False),
        ("20.19.0", True),
        ("21.7.3", False),
        ("22.11.0", False),
        ("22.12.0", True),
        ("23.0.0", True),
        ("24.1.0", True),
    ],
)
def test_node_version_that_can_build_the_web_app(
    tmp_path: Path, system: str, version: str, ok: bool
) -> None:
    """The installer accepts the Node.js versions the locked Vite accepts, and no others."""
    pc = Machine(tmp_path)
    pc = pc.mac() if system == "mac" else pc.linux()
    pc.stub("node", f"echo {version}")
    got = pc.run("install.sh", "--dry-run", "--yes")
    assert got.returncode == 0, got.stderr
    assert ("run build" in got.stdout) is ok
    assert ("22.12 or newer, is needed" in got.stdout) is not ok


@NOT_ON_A_MAC
def test_linux_update_restarts_the_running_app(tmp_path: Path) -> None:
    """`enable --now` leaves a running app alone, so after an update the old one would go on."""
    pc = Machine(tmp_path).linux().with_node()
    pc.stub("fc-list", "echo Carlito Caladea Liberation")
    for tool in ("soffice", "fc-match", "curl", "systemctl", "xdg-open"):
        pc.stub(tool, "exit 0")
    got = pc.run("install.sh", "--yes")
    assert got.returncode == 0, got.stdout + got.stderr
    calls = [c for c in pc.called() if c.startswith("systemctl")]
    assert calls[-3:] == [
        "systemctl --user daemon-reload",
        "systemctl --user enable groundcv.service",
        "systemctl --user restart groundcv.service",
    ]


@NOT_ON_A_MAC
@pytest.mark.parametrize("node", ["old", "broken", "old from apt"])
def test_linux_stops_without_a_usable_node_before_downloading(tmp_path: Path, node: str) -> None:
    """On Linux too, an unusable Node.js stops the install before uv and the models. One that is
    already there stops it before apt; one that apt brings is checked right after apt."""
    pc = Machine(tmp_path).linux()
    pc.stub("fc-list", "echo Carlito Caladea Liberation")
    for tool in ("soffice", "fc-match", "npm", "curl"):
        pc.stub(tool, "exit 0")
    if node == "old from apt":
        new = pc.bin / "node"
        pc.stub("sudo", f"printf '#!/bin/sh\\necho 18.19.1\\n' > '{new}'; chmod +x '{new}'")
    else:
        pc.stub("node", "echo 18.19.1" if node == "old" else "exit 1")
    got = pc.run("install.sh", "--yes")
    assert got.returncode == 1 and "too old or does not start" in got.stdout, got.stderr
    changed = pc.changes()
    if node == "old from apt":
        assert changed and all(c.startswith("sudo apt-get ") for c in changed)
    else:
        assert changed == []


def test_node_rule_matches_the_locked_vite() -> None:
    """A Vite update that needs another Node.js must also change install.sh."""
    lock = json.loads((REPO / "frontend/package-lock.json").read_text())
    assert lock["packages"]["node_modules/vite"]["engines"]["node"] == "^20.19.0 || >=22.12.0"
