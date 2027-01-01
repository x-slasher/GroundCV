"""Start GroundCV from the shared project folder, inside the development container.

Runs `groundcv serve` and the web development server together: the page on
http://127.0.0.1:5173 reloads when a file in frontend/ changes. When one of the two ends, the
other is stopped too.
"""

from __future__ import annotations

import asyncio
import signal
import sys
from pathlib import Path

FRONTEND = Path(__file__).resolve().parents[2] / "frontend"


async def main() -> int:
    programs: list[asyncio.subprocess.Process] = []
    stopping = asyncio.Event()

    def stop() -> None:
        stopping.set()
        for program in programs:
            if program.returncode is None:
                program.terminate()

    loop = asyncio.get_running_loop()
    for name in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(name, stop)
    programs.append(await asyncio.create_subprocess_exec("groundcv", "serve"))
    programs.append(
        await asyncio.create_subprocess_exec("npx", "vite", "--strictPort", cwd=FRONTEND)
    )
    if stopping.is_set():
        stop()
    waits = [asyncio.create_task(program.wait()) for program in programs]
    done, _ = await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
    asked = stopping.is_set()
    stop()
    await asyncio.gather(*waits)
    return 0 if asked else max(1, *(task.result() for task in done))


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
