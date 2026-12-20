"""Only GroundCV's own page may use the API.

The server listens on 127.0.0.1, but a web page open in the user's browser can still send
requests there. Two checks stop that:

- `Host` must be a local name. With DNS rebinding a page reaches 127.0.0.1 under its own host
  name and could read every reply; its requests still carry that name.
- `Origin`, sent by browsers with every POST, must be the address the request was sent to, so
  no other page (or other local port) can upload a file or stop a step.

Every response also says that the page may not be framed and may load nothing from elsewhere.
Plain ASGI, so streamed replies pass through untouched.
"""

from __future__ import annotations

from urllib.parse import urlsplit

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

LOCAL_NAMES = frozenset({"127.0.0.1", "localhost"})
SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; "
        "frame-ancestors 'none'"
    ),
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Resource-Policy": "same-origin",
}


def is_local_host(host: str) -> bool:
    try:
        return urlsplit(f"//{host}").hostname in LOCAL_NAMES
    except ValueError:
        return False


def is_allowed(headers: Headers) -> bool:
    host = headers.get("host", "")
    origin = headers.get("origin")
    return is_local_host(host) and (origin is None or origin == f"http://{host}")


class LocalOnly:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message).update(SECURITY_HEADERS)
            await send(message)

        app = self.app
        if not is_allowed(Headers(scope=scope)):
            app = JSONResponse({"detail": "Open GroundCV at its own address."}, status_code=403)
        await app(scope, receive, send_with_headers)
