"""Stage UI (web app polish) checks that run in Python: UI-T01, T02, T11, T12, T13.

The component tests (UI-T03 to T10) are Vitest tests in frontend/src/ui.test.tsx, run by S6-T07
and by test_ui_t13 below.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
NPM = shutil.which("npm") or "npm"  # Windows: npm.cmd, only found by its full name
WEB = ROOT.parent / "frontend"
CSS = (WEB / "src" / "styles.css").read_text(encoding="utf-8")

LIGHT = re.compile(r"^:root \{(.*?)^\}", re.S | re.M)
DARK_MEDIA = re.compile(r':root:not\(\[data-theme="light"\]\) \{(.*?)\}', re.S)
DARK_ATTR = re.compile(r':root\[data-theme="dark"\] \{(.*?)\}', re.S)
TOKEN = re.compile(r"--([a-z0-9-]+):\s*([^;]+);")
COLOUR = re.compile(
    r"#[0-9a-fA-F]{3,8}\b|\b(?:rgba?|hsla?)\(|"
    r":\s*(?:white|black|red|blue|green|gray|grey|orange|yellow)\b"
)


def _tokens(block: str) -> dict[str, str]:
    return {name: value.strip() for name, value in TOKEN.findall(block)}


def _themes() -> dict[str, dict[str, str]]:
    light = _tokens(LIGHT.search(CSS).group(1))  # type: ignore[union-attr]
    media = _tokens(DARK_MEDIA.search(CSS).group(1))  # type: ignore[union-attr]
    attr = _tokens(DARK_ATTR.search(CSS).group(1))  # type: ignore[union-attr]
    return {"light": light, "dark": media, "dark_attr": attr}


def test_ui_t01_every_colour_is_a_token() -> None:
    """UI-T01: outside the light and dark token blocks, styles.css uses only var(--...)
    colours; the light, dark (system) and dark (toggle) blocks define the same token names."""
    themes = _themes()
    assert set(themes["light"]) == set(themes["dark"]) == set(themes["dark_attr"])
    assert themes["dark"] == themes["dark_attr"]
    rest = CSS
    for pattern in (DARK_MEDIA, DARK_ATTR):
        rest = pattern.sub("", rest)
    rest = LIGHT.sub("", rest, count=1)
    rest = re.sub(r"/\*.*?\*/", "", rest, flags=re.S)
    found = COLOUR.findall(rest)
    assert found == [], f"hard-coded colours outside the token blocks: {found}"


def _rgb(value: str) -> tuple[float, float, float]:
    value = value.strip()
    if value.startswith("#"):
        h = value[1:]
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        return tuple(int(h[i : i + 2], 16) / 255 for i in (0, 2, 4))  # type: ignore[return-value]
    nums = [float(n) for n in re.findall(r"[\d.]+", value)[:3]]
    return tuple(n / 255 for n in nums)  # type: ignore[return-value]


def _luminance(value: str) -> float:
    def channel(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (channel(c) for c in _rgb(value))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    la, lb = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


TEXT_PAIRS = [
    ("text", "bg"),
    ("text", "panel"),
    ("text", "panel-2"),
    ("text", "accent-soft"),
    ("muted", "bg"),
    ("muted", "panel"),
    ("matched", "panel"),
    ("partial", "panel"),
    ("missing", "panel"),
    ("accent", "panel"),
    ("on-accent", "accent"),
    ("on-danger", "missing"),
    ("alert-text", "alert-bg"),
    ("matched", "matched-soft"),
    ("partial", "partial-soft"),
    ("missing", "missing-soft"),
    ("text", "matched-soft"),
    ("on-brand", "brand"),
    ("on-brand", "brand-2"),
    ("on-brand-muted", "brand"),
    ("mark", "brand"),
    ("on-mark", "mark"),
    ("on-user", "user"),
]
CONTROL_PAIRS = [
    ("control-border", "panel"),
    ("control-border", "bg"),
    ("focus", "bg"),
    ("brand-border", "brand"),
]


def test_contrast_helper() -> None:
    assert round(contrast("#000000", "#ffffff"), 1) == 21.0
    assert round(contrast("#777777", "#ffffff"), 2) == 4.48


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_ui_t02_contrast(theme: str) -> None:
    """UI-T02: text, muted text, status colours and the accent reach 4.5:1 on their
    backgrounds; control borders and the focus ring reach 3:1 (both themes)."""
    tokens = _themes()[theme]
    low = [
        f"{fg} on {bg}: {contrast(tokens[fg], tokens[bg]):.2f}"
        for fg, bg in TEXT_PAIRS
        if contrast(tokens[fg], tokens[bg]) < 4.5
    ]
    low += [
        f"{fg} on {bg}: {contrast(tokens[fg], tokens[bg]):.2f}"
        for fg, bg in CONTROL_PAIRS
        if contrast(tokens[fg], tokens[bg]) < 3.0
    ]
    assert low == []


@pytest.fixture(scope="module")
def built() -> Path:
    if not (WEB / "node_modules").is_dir():
        subprocess.run([NPM, "ci", "--no-audit", "--no-fund"], cwd=WEB, check=True, timeout=600)
    out = subprocess.run(
        [NPM, "run", "build"], cwd=WEB, capture_output=True, text=True, timeout=300
    )
    assert out.returncode == 0, out.stdout[-2000:]
    return WEB / "dist"


# Absolute URLs allowed in the bundle: none of them is ever requested. XML namespace names are
# identifiers used by React DOM; react.dev/errors is text in React's error messages.
ALLOWED_URLS = (
    "http://www.w3.org/",
    "https://react.dev/errors/",
    "http://127.0.0.1",
    "http://localhost",
)


def test_ui_t11_nothing_loads_from_the_internet(built: Path) -> None:
    """UI-T11: the built app has no absolute URL except the allowed identifiers, and no
    @import or url() that points outside the bundle (no web fonts, no CDN)."""
    files = [p for p in built.rglob("*") if p.suffix in (".js", ".css", ".html")]
    assert files
    bad = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        for url in re.findall(r"https?://[^\s\"'`)\\]+", text):
            if not url.startswith(ALLOWED_URLS):
                bad.append(f"{path.name}: {url}")
        if path.suffix == ".css":
            bad += [f"{path.name}: @import" for _ in re.findall(r"@import", text)]
            bad += [f"{path.name}: {u}" for u in re.findall(r"url\(\s*['\"]?(?:https?:)?//", text)]
    assert bad == []
    html = (built / "index.html").read_text(encoding="utf-8")
    assert not re.search(r"(src|href)=\"(https?:)?//", html)


INTERNAL_TERMS = re.compile(
    r"\b(fact bank|router|edit list|embeddings?|json|pipeline|state machine)\b", re.I
)
STRING = re.compile(r"\"((?:[^\"\\\n]|\\.)*)\"|`((?:[^`\\]|\\.)*)`")
JSX_TEXT = re.compile(r">([^<>{}]+)<")


def test_ui_t12_wording_has_no_internal_terms() -> None:
    """UI-T12: no user-facing text in the web app (JSX text and string literals in the
    components and App) uses the internal terms. The built bundle itself is not searched,
    because React's own code contains words such as JSON."""
    found = []
    sources = [WEB / "src" / "App.tsx", *sorted((WEB / "src" / "components").glob("*.tsx"))]
    for path in sources:
        if path.name.endswith(".test.tsx"):
            continue
        text = path.read_text(encoding="utf-8")
        text = re.sub(r"^\s*(//|import ).*$", "", text, flags=re.M)
        pieces = [a or b for a, b in STRING.findall(text)] + JSX_TEXT.findall(text)
        found += [f"{path.name}: {p.strip()}" for p in pieces if INTERNAL_TERMS.search(p)]
    assert found == []


ALLOWED_PROD = {"MIT", "ISC", "BSD-2-Clause", "BSD-3-Clause", "Apache-2.0", "0BSD"}
# Build and test tools only, never shipped in the bundle: MPL-2.0 (lightningcss, used
# unmodified by Vite) and BlueOak-1.0.0 (a permissive licence).
ALLOWED_DEV = ALLOWED_PROD | {"MPL-2.0", "BlueOak-1.0.0"}


def test_ui_t13_build_tests_and_licences(built: Path) -> None:
    """UI-T13: npm test passes, the build succeeded (fixture), and every web package has an
    allowed licence: runtime packages MIT/BSD/ISC/Apache, build tools also MPL-2.0."""
    test = subprocess.run([NPM, "test"], cwd=WEB, capture_output=True, text=True, timeout=300)
    assert test.returncode == 0, test.stdout[-2000:]
    assert (built / "index.html").is_file()
    packages = json.loads((WEB / "package-lock.json").read_text(encoding="utf-8"))["packages"]
    bad = []
    for name, info in packages.items():
        if not name:
            continue
        allowed = ALLOWED_DEV if info.get("dev") else ALLOWED_PROD
        if str(info.get("license")) not in allowed:
            bad.append(f"{name}: {info.get('license')} ({'dev' if info.get('dev') else 'runtime'})")
    assert bad == []


def test_ui_t15_my_data_is_its_own_page(built: Path, tmp_path: Path) -> None:
    """UI-T15: the server serves "My data" at its own address, under the same rules as the chat."""
    from fastapi.testclient import TestClient

    from api.app import create_app
    from core.config import Settings

    client = TestClient(create_app(Settings(home_dir=tmp_path)), base_url="http://127.0.0.1")
    page = client.get("/my-data/")
    assert page.status_code == 200 and "<title>My data" in page.text
    assert "default-src 'self'" in page.headers["content-security-policy"]
    for asset in re.findall(r'(?:src|href)="(/[^"]+)"', page.text):
        assert client.get(asset).status_code == 200, asset
