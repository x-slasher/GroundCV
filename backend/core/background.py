"""`python -m core.background groundcv [--home FOLDER]`: the web app without a window (Stage 16).

On Windows the installer starts this with `pythonw.exe` when the user signs in. A program without
a window has no output, so everything it would print goes to GROUNDCV_HOME/server.log, which only
the user can open. The log is emptied at each start."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def main(argv: list[str]) -> None:
    if "--home" in argv[:-1]:
        os.environ["GROUNDCV_HOME"] = argv[argv.index("--home") + 1]
    from core.config import get_settings
    from core.store.private import private_dir, private_file

    home: Path = private_dir(get_settings().home_dir.expanduser())
    log = private_file(home / "server.log")
    with log.open("w", encoding="utf-8", buffering=1) as output:
        sys.stdout = sys.stderr = output
        from core.cli import serve_command
        from core.logging import setup_logging

        setup_logging()
        serve_command()


if __name__ == "__main__":
    main(sys.argv[1:])
