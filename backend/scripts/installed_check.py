"""Use an installed GroundCV the way a person does, with a made-up CV and job post (Stages 15, 16).

Talks to the running web app: checks its health, uploads a CV, goes through one chat, downloads
the DOCX and the PDF and looks inside them. For a computer nobody has tested yet, for example
the Mac and Windows machines of .github/workflows/real-install.yml. It replaces the CV stored in
that app, so do not run it against one that is in use.

Usage: uv run --no-sync python scripts/installed_check.py --out FOLDER [--url http://127.0.0.1:8080]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import docx  # noqa: E402
import pdfplumber  # noqa: E402

from core.config import is_loopback_url  # noqa: E402
from tests.fixtures.build_fixtures import build_all  # noqa: E402

ANSWERS = (
    "10 yes, at company B for order events, about 50k a day. 12 no. 9 i led 4 devs on the "
    "payments project"
)
# What a person would type next; the chat stops as soon as both files are there.
REPLIES = [ANSWERS, "company B", "11: only locally", "go ahead", "approve"]
ASK_FILES = "give me the word file and the pdf"
MAX_ASKS = 3
STEP_TIMEOUT_S = 1800  # the slowest machines need many minutes for the first score
STAND_INS = ("Carlito", "Calibri", "Caladea", "Cambria", "Liberation", "Arial")


class App:
    def __init__(self, url: str) -> None:
        self.url = url.rstrip("/")
        self.session = self.call("/api/sessions", b"")["session_id"]

    def open(self, path: str, body: bytes | None = None, kind: str = "application/json") -> Any:
        request = urllib.request.Request(self.url + path, data=body)
        if body is not None:
            request.add_header("Content-Type", kind)
        return urllib.request.urlopen(request, timeout=STEP_TIMEOUT_S)

    def call(self, path: str, body: bytes | None = None) -> dict[str, Any]:
        with self.open(path, body) as response:
            return json.load(response)

    def upload(self, path: Path) -> str:
        edge = "groundcv-installed-check"
        head = (
            f'--{edge}\r\nContent-Disposition: form-data; name="file"; '
            f'filename="{path.name}"\r\n\r\n'
        )
        body = head.encode() + path.read_bytes() + f"\r\n--{edge}--\r\n".encode()
        kind = f"multipart/form-data; boundary={edge}"
        with self.open(f"/api/sessions/{self.session}/files", body, kind) as response:
            return json.load(response)["file_id"]

    def say(self, text: str, file_id: str | None = None) -> list[dict[str, Any]]:
        message = {"text": text, "file_id": file_id, "new_chat": file_id is not None}
        events = []
        path = f"/api/sessions/{self.session}/messages"
        with self.open(path, json.dumps(message).encode()) as response:
            for line in response.read().decode("utf-8").splitlines():
                if line.startswith("data:"):
                    events.append(json.loads(line[5:]))
        return [e for e in events if e]


def lines_of(path: Path) -> list[str]:
    document = docx.Document(str(path))
    return [p.text.strip() for p in document.paragraphs if p.text.strip()]


def check_files(cv: Path, word: Path, pdf: Path) -> list[str]:
    """Problems with the delivered files. The CV is made up, so counts are enough to print."""
    problems = []
    before, after = lines_of(cv), lines_of(word)
    kept = sum(line in after for line in before)
    print(f"  Word file: {len(after)} lines, {kept} of the {len(before)} original lines unchanged")
    if kept < len(before) * 0.6:
        problems.append("most of the original lines are gone from the Word file")
    if word.read_bytes() == cv.read_bytes():
        problems.append("the Word file is the uploaded CV, nothing was tailored")
    with pdfplumber.open(pdf) as opened:
        fonts = {c["fontname"].split("+")[-1] for page in opened.pages for c in page.chars}
        text = " ".join((page.extract_text() or "") for page in opened.pages)
        print(f"  PDF: {len(opened.pages)} pages, fonts: {', '.join(sorted(fonts))}")
        if not 1 <= len(opened.pages) <= 3:
            problems.append(f"the PDF has {len(opened.pages)} pages")
    if not any(font.startswith(STAND_INS) for font in fonts):
        problems.append("the PDF uses none of the expected fonts")
    name = before[0].split()[0]
    if name.lower() not in text.lower():
        problems.append("the PDF does not show the name at the top of the CV")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not is_loopback_url(args.url):
        parser.error("--url must be on this computer")
    args.out.mkdir(parents=True, exist_ok=True)
    app = App(args.url)
    health = app.call("/api/health")
    print(f"Health: {json.dumps(health)}")
    if not health["ok"]:
        return 1

    build_all(args.out / "made-up")
    cv = args.out / "made-up" / "cv_reference.docx"
    post = (args.out / "made-up" / "jd_reference.txt").read_text(encoding="utf-8")
    files: dict[str, Path] = {}
    scored = False
    turns = [(post, app.upload(cv)), *((r, None) for r in [*REPLIES, *[ASK_FILES] * MAX_ASKS])]
    for number, (text, file_id) in enumerate(turns, 1):
        started = time.monotonic()
        events = app.say(text, file_id)
        kinds = [e.get("kind") or e["type"] for e in events if e.get("type") != "progress"]
        print(
            f"Message {number}: {time.monotonic() - started:.0f} s, {', '.join(kinds)}", flush=True
        )
        scored = scored or "results" in kinds
        for event in events:
            if event.get("type") == "file":
                name = Path(event["name"])
                target = args.out / f"tailored{name.suffix}"
                with app.open(f"/api/files/{event['file_id']}?session={app.session}") as response:
                    target.write_bytes(response.read())
                files[name.suffix] = target
        if not scored:
            print("FAILED: no score for the job post")
            return 1
        if {".docx", ".pdf"} <= files.keys():
            break
    if missing := {".docx", ".pdf"} - files.keys():
        print(f"FAILED: not delivered: {', '.join(sorted(missing))}")
        return 1
    problems = check_files(cv, files[".docx"], files[".pdf"])
    for problem in problems:
        print(f"FAILED: {problem}")
    if not problems:
        print("INSTALLED CHECK PASSED")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
