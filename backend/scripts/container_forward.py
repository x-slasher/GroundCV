"""Run GroundCV inside a container of Docker Desktop (compose.desktop.yaml).

There the container has a network of its own, so 127.0.0.1 is the container, not the computer.
GroundCV keeps its rules (it listens on 127.0.0.1 and talks to Ollama on 127.0.0.1); this
script passes two connections on, unchanged, and starts `groundcv serve`:

- container port 8081 -> GroundCV. compose.desktop.yaml opens it on the computer's 127.0.0.1 only.
- 127.0.0.1:11434 in the container -> Ollama on the computer, and nowhere else.

With a command after its name (service "dev") it runs that command instead, and the page it passes
on is the one of the web development server.
"""

from __future__ import annotations

import asyncio
import contextlib
import signal
import sys
from functools import partial

APP = ("127.0.0.1", 8080)
APP_DOOR = ("0.0.0.0", 8081)  # the container's own network
DEV_PAGE = ("127.0.0.1", 5173)
DEV_DOOR = ("0.0.0.0", 5174)
OLLAMA = ("host.docker.internal", 11434)
OLLAMA_DOOR = ("127.0.0.1", 11434)
CONNECT_TIMEOUT_S = 5.0

Address = tuple[str, int]


async def _copy(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    while data := await reader.read(65536):
        writer.write(data)
        await writer.drain()


async def _close(writer: asyncio.StreamWriter) -> None:
    writer.close()  # sends what is still waiting first
    with contextlib.suppress(OSError):
        await writer.wait_closed()


async def forward(
    target: Address, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
) -> None:
    """Join one connection to `target`. When either side ends, both are closed, so stopping a
    step in the browser also stops the model."""
    try:
        far_reader, far_writer = await asyncio.wait_for(
            asyncio.open_connection(*target), CONNECT_TIMEOUT_S
        )
    except OSError:  # nothing there (TimeoutError is an OSError)
        await _close(writer)
        return
    ways = [
        asyncio.create_task(_copy(reader, far_writer)),
        asyncio.create_task(_copy(far_reader, writer)),
    ]
    try:
        await asyncio.wait(ways, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for way in ways:
            way.cancel()
        await asyncio.gather(*ways, return_exceptions=True)
        await asyncio.gather(_close(writer), _close(far_writer))


async def listen(door: Address, target: Address) -> asyncio.Server:
    return await asyncio.start_server(partial(forward, target), *door)


async def main(command: list[str]) -> int:
    await (listen(DEV_DOOR, DEV_PAGE) if command else listen(APP_DOOR, APP))
    await listen(OLLAMA_DOOR, OLLAMA)
    app = await asyncio.create_subprocess_exec(*(command or ["groundcv", "serve"]))
    loop = asyncio.get_running_loop()
    for name in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(name, app.terminate)
    code = await app.wait()
    return code if code >= 0 else 128 - code  # ended by a signal: the usual shell number


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1:])))
