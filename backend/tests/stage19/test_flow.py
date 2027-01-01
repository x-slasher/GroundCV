"""S19-T09, T10, T11: a PDF CV in the chat, over MCP and in the terminal. The reader itself has its
own tests; here it is replaced by one that hands over a ready Word file."""

from __future__ import annotations

import hashlib
import logging
import shutil
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

import core.ingest.pdf as pdf_cv
import core.render as render
from conversation.router import copy_reply
from conversation.states import State
from core.cli import app as cli
from core.ingest.safe_unzip import UnsafeDocument
from core.store.session import SessionState
from core.tools import PreconditionFailed, call_tool
from tests.stage3.helpers import jd_reply, scripted
from tests.stage3.helpers import make_ctx as make_tool_ctx
from tests.stage5.helpers import make_engine, replies, say, state_of

PDF = b"%PDF-1.7 made-up bytes"
YES = "Yes, use it"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def reader(cv_fixtures, monkeypatch) -> dict:
    """Stands in for the PDF reader and for LibreOffice. `hidden` and `reason` can be set."""
    options = {"hidden": 0, "reason": "", "calls": 0, "cv": "cv_reference"}

    def read(pdf, out, settings=None):
        options["calls"] += 1
        if options["reason"]:
            raise UnsafeDocument(options["reason"])
        shutil.copyfile(cv_fixtures.path(options["cv"]), out)
        return pdf_cv.PdfCopy(Path(out), 2, options["hidden"])

    async def no_libreoffice(docx, out_dir, settings=None):
        raise render.RenderError("not here")

    monkeypatch.setattr(pdf_cv, "pdf_to_docx", read)
    monkeypatch.setattr(render, "to_pdf", no_libreoffice)
    return options


@pytest.fixture
def pdf(tmp_path) -> Path:
    path = tmp_path / "mine" / "sam_cv.pdf"
    path.parent.mkdir()
    path.write_bytes(PDF)
    return path


@pytest.fixture
def engine(tmp_path, reader):
    return make_engine(tmp_path)


@pytest.fixture
def jd(cv_fixtures) -> str:
    return (cv_fixtures.dir / "jd_reference.txt").read_text()


def _options(events) -> list[str]:
    return next((e.options for e in reversed(events) if e.type == "quick_replies"), [])


def _files(events) -> list[str]:
    return [e.path for e in events if e.type == "file"]


def _asked(events) -> bool:
    return _options(events) == [YES, "No"]


def _analysed(events) -> bool:
    return any(e.kind == "results" for e in events)


def _model_says(engine, *items: tuple[str, str]) -> None:
    intents = [{"intent": i, "text": "", "items": [], "option": o} for i, o in items]
    engine.ctx.llm.respond("route", lambda m: {"intents": intents})


# -- S19-T09: the chat ---------------------------------------------------------


async def test_s19_t09_the_copy_is_shown_and_yes_uses_it(engine, reader, pdf, jd) -> None:
    """S19-T09: the copy is shown with the question; yes takes it; the job post then scores it."""
    reader["hidden"] = 12
    events = await say(engine, "", [str(pdf)])
    text = replies(events)[0]
    assert "Word copy" in text and "simpler" in text and ".docx" in text
    assert "12 characters" in text and text.endswith("?") and len(text.split()) <= 80
    (copy,) = _files(events)
    assert Path(copy).name == "sam_cv.docx" and Path(copy).is_file()
    assert not any(e.type == "preview" for e in events)  # no LibreOffice: left out, no error
    assert _asked(events)
    state = state_of(engine)
    assert state.pdf_copy == copy and state.new_cv is None and state.cv_path is None
    events = await say(engine, YES)
    state = state_of(engine)
    assert state.new_cv == copy and state.pdf_copy is None and state.pending is None
    assert "job post" in replies(events)[0]
    assert engine.ctx.llm.calls_for("route") == []  # code reads the answer
    events = await say(engine, jd)
    assert _analysed(events) and engine.ctx.profile.get_setting("cv_name") == "sam_cv.docx"


async def test_s19_t09_page_picture(engine, pdf, monkeypatch, tmp_path) -> None:
    """S19-T09: with LibreOffice the first page is shown next to the file."""
    import core.tools as tools

    async def to_pdf(docx, out_dir, settings=None):
        return tmp_path / "printed.pdf"

    async def preview(printed, out_dir):
        return str(tmp_path / "page-1.png")

    monkeypatch.setattr(render, "to_pdf", to_pdf)
    monkeypatch.setattr(tools, "_preview", preview)
    events = await say(engine, "", [str(pdf)])
    types = [e.type for e in events]
    assert types == ["progress", "reply", "file", "preview", "quick_replies"]


async def test_s19_t09_job_post_in_the_same_message_waits(engine, pdf, jd) -> None:
    """S19-T09: a job post sent with the PDF is scored after the yes, and not before."""
    events = await say(engine, jd, [str(pdf)])
    assert not _analysed(events) and len(_files(events)) == 1 and _asked(events)
    assert state_of(engine).jd_waiting and engine.ctx.llm.calls_for("extract_jd") == []
    events = await say(engine, "looks good")
    assert _analysed(events) and state_of(engine).conv_state == State.GAP_QA
    assert state_of(engine).jd_waiting is None


async def test_s19_t09_job_post_never_meets_an_older_cv(engine, pdf, jd, cv_fixtures) -> None:
    """S19-T09: while the question is open a job post waits, though another CV is stored."""
    await say(engine, jd, [str(cv_fixtures.path("cv_single_column"))])
    before = len(engine.ctx.llm.calls_for("extract_jd"))
    await say(engine, "", [str(pdf)])
    events = await say(engine, jd + "\nRequirements: must have Rust.")
    assert not _analysed(events) and _asked(events) and _files(events)
    assert len(engine.ctx.llm.calls_for("extract_jd")) == before
    assert "Rust" in state_of(engine).jd_waiting
    events = await say(engine, "yes")
    assert _analysed(events) and engine.ctx.profile.get_setting("cv_name") == "sam_cv.docx"
    assert "Rust" in state_of(engine).jd_text


async def test_s19_t09_try_again_waits_too(engine, pdf, jd) -> None:
    """S19-T09: "try again" for an analysis that failed before the PDF came is held as well."""
    state = state_of(engine)
    state.interrupted = {"step": "analyze", "jd": jd}
    engine.ctx.sessions.save(state)
    await say(engine, "", [str(pdf)])
    events = await say(engine, "try again")
    assert not _analysed(events)
    assert _analysed(await say(engine, "yes"))


async def test_s19_t09_no_keeps_the_stored_cv(engine, pdf, jd, cv_fixtures) -> None:
    """S19-T09: no changes nothing that is stored and says what to do instead."""
    await say(engine, jd, [str(cv_fixtures.path("cv_single_column"))])
    before = engine.ctx.profile.load_base_cv()[0].read_bytes()
    score = state_of(engine).score
    await say(engine, "", [str(pdf)])
    events = await say(engine, "No")
    state = state_of(engine)
    assert ".docx" in replies(events)[0] and "correct" in replies(events)[0]
    assert state.pdf_copy is None and state.pending is None and state.new_cv is None
    assert state.score == score and engine.ctx.profile.load_base_cv()[0].read_bytes() == before
    assert engine.ctx.profile.get_setting("cv_name") == "cv_single_column.docx"
    _model_says(engine, ("confirm", "yes"))
    await say(engine, YES)  # too late: the question is gone
    assert state_of(engine).new_cv is None


async def test_s19_t09_a_new_word_file_ends_the_question(engine, pdf, jd, cv_fixtures) -> None:
    """S19-T09: the .docx is used at once, with the job post that was waiting."""
    await say(engine, jd, [str(pdf)])
    events = await say(engine, "", [str(cv_fixtures.path("cv_reference"))])
    state = state_of(engine)
    assert _analysed(events) and state.pdf_copy is None and state.pending is None
    assert engine.ctx.profile.get_setting("cv_name") == "cv_reference.docx"


async def test_s19_t09_the_model_alone_cannot_say_yes(engine, pdf) -> None:
    """S19-T09: whatever the routing model returns, only the user's own words take the copy."""
    await say(engine, "", [str(pdf)])
    _model_says(engine, ("confirm", "yes"), ("approve", ""), ("choose_option", "yes"))
    for text in (
        "yes but the phone number is wrong",
        "what happens to the layout now?",
        "my second job ended in May",
    ):
        events = await say(engine, text)
        state = state_of(engine)
        assert state.new_cv is None and state.pdf_copy and _asked(events), text


async def test_s19_t09_one_message_cannot_ask_and_answer(engine, pdf) -> None:
    """S19-T09: "yes" sent with the PDF was written before the copy was seen."""
    _model_says(engine, ("confirm", "yes"))
    for _ in range(2):  # the second time an earlier copy is waiting
        events = await say(engine, "yes", [str(pdf)])
        assert state_of(engine).new_cv is None and state_of(engine).pdf_copy and _asked(events)


async def test_s19_t09_other_messages_leave_the_question_open(engine, pdf) -> None:
    """S19-T09: another message gets its answer, and the question is still there."""
    await say(engine, "", [str(pdf)])
    events = await say(engine, "what's the weather?")
    assert "only help with your CV" in replies(events)[0] and _asked(events)
    await say(engine, "yes")
    assert state_of(engine).new_cv


async def test_s19_t09_another_question_in_between(engine, pdf) -> None:
    """S19-T09: a yes to another question is no yes to the copy."""
    await say(engine, "", [str(pdf)])
    events = await say(engine, "forget Kafka")
    assert "Forget everything" in replies(events)[0]
    events = await say(engine, "yes")
    assert state_of(engine).new_cv is None and _asked(events)  # asked once more
    await say(engine, "yes")
    assert state_of(engine).new_cv


async def test_s19_t09_gap_answers_are_not_about_the_copy(engine, pdf, jd, cv_fixtures) -> None:
    """S19-T09: once the talk is back on the job's questions, a bare yes or no answers those."""
    await say(engine, jd, [str(cv_fixtures.path("cv_reference"))])
    await say(engine, "", [str(pdf)])
    await say(engine, "what's the weather?")
    state = state_of(engine)
    assert state.pdf_copy and copy_reply("go ahead", state) is None
    assert copy_reply("no", state) is None
    assert copy_reply(YES, state) == "yes"


@pytest.mark.parametrize(
    ("text", "reads"),
    [
        ("yes", "yes"),
        (YES, "yes"),
        ("looks good", "yes"),
        ("It looks right, thanks!", "yes"),
        ("correct", "yes"),
        ("that\u2019s right", "yes"),
        ("yes, everything looks right to me, please use it", "yes"),
        ("go ahead", "yes"),
        ("No", "no"),
        ("nope", "no"),
        ("no, the phone number is wrong", "no"),
        ("not right", "no"),
        ("don't use it", "no"),
        ("yes but the phone number is wrong", "unsure"),
        ("the second job is missing", "unsure"),
        ("yes, is it ok?", "unsure"),
        ("thanks", None),
        ("what does simpler mean?", None),
    ],
)
def test_s19_t09_reading_the_answer(text, reads) -> None:
    """S19-T09: every word of a yes must belong to a yes."""
    state = SessionState(pdf_copy="x", pending={"kind": "pdf_copy", "id": "1", "fresh": True})
    assert copy_reply(text, state) == reads
    assert copy_reply(text, SessionState(pdf_copy="x")) is None


async def test_s19_t09_a_no_with_a_second_request(engine, pdf) -> None:
    """S19-T09: "no, but ..." is a no, and the other request is still handled."""
    await say(engine, "", [str(pdf)])
    _model_says(engine, ("confirm", "yes"), ("profile_view", ""))
    events = await say(engine, "no, but tell me what you have stored about me please")
    assert state_of(engine).pdf_copy is None and state_of(engine).new_cv is None
    assert any(e.kind == "profile" for e in events)


@pytest.mark.parametrize("reason", ["This PDF is a scan.", "Too big. Please send a .docx."])
async def test_s19_t09_a_refused_pdf(engine, reader, pdf, jd, reason) -> None:
    """S19-T09: the reason and the request for the .docx; the job post waits for that file."""
    reader["reason"] = reason
    events = await say(engine, jd, [str(pdf)])
    (text,) = replies(events)
    assert text.startswith(reason) and text.count(".docx") == 1
    state = state_of(engine)
    assert state.jd_waiting and not state.pdf_copy and not state.pending and not state.interrupted


async def test_s19_t09_too_large(engine, pdf, reader) -> None:
    """S19-T09: the size limit holds before the file is copied or read."""
    with pdf.open("wb") as handle:
        handle.truncate(200 * 1024 * 1024)
    events = await say(engine, "", [str(pdf)])
    assert "10 MB" in replies(events)[0] and reader["calls"] == 0


async def test_s19_t09_new_chat_and_deleted_profile(engine, pdf, jd) -> None:
    """S19-T09: a new chat still asks before the copy is used; deleting everything drops it."""
    await say(engine, "", [str(pdf)])
    events = [e async for e in engine.handle("default", jd, [], new_chat=True)]
    assert not _analysed(events) and _files(events) and _asked(events)
    await say(engine, "delete my profile")
    events = await say(engine, "yes, delete")
    assert state_of(engine).pdf_copy is None and not _asked(events)


async def test_s19_t09_a_stopped_reading_can_be_repeated(engine, pdf, jd, monkeypatch) -> None:
    """S19-T09: after Stop, "try again" reads the PDF again and the job post still waits."""
    import asyncio

    async def stopped(*args, **kwargs):
        raise asyncio.CancelledError

    with monkeypatch.context() as patch:
        patch.setattr("core.tools.in_thread", stopped)
        events = await say(engine, jd, [str(pdf)])
    assert state_of(engine).conv_state == State.PAUSED and _options(events) == ["Try again"]
    events = await say(engine, "try again")
    assert _asked(events) and _files(events) and state_of(engine).jd_waiting


def test_s19_t09_older_saved_sessions_load() -> None:
    """S19-T09: a session saved before this stage has no such field."""
    data = SessionState().model_dump()
    del data["pdf_copy"]
    state = SessionState.model_validate(data)
    assert state.pdf_copy is None
    state.pdf_copy = "x"
    state.new_job()
    assert state.pdf_copy is None


# -- S19-T10: no caller can skip the check --------------------------------------


async def test_s19_t10_analyze_refuses_a_pdf(tmp_path, pdf, jd) -> None:
    """S19-T10: the analysis itself takes no PDF, in any spelling of the ending."""
    ctx = make_tool_ctx(tmp_path)
    for path in (pdf, pdf.with_suffix(".PDF")):
        with pytest.raises(PreconditionFailed) as refused:
            await call_tool("analyze", ctx, {"jd_text": jd, "cv_path": str(path)})
        assert "PDF" in refused.value.reason and "CV yet" not in refused.value.reason
    assert ctx.llm.calls_for("extract_cv") == [] and ctx.profile.load_base_cv() is None


async def test_s19_t10_the_copy_replaces_nothing(tmp_path, reader, pdf, cv_fixtures) -> None:
    """S19-T10: another file with the name of the copy stays as it is; the same copy is reused."""
    ctx = make_tool_ctx(tmp_path)
    uploads = ctx.settings.home_dir / "sessions" / "default" / "uploads"
    uploads.mkdir(parents=True)
    own = uploads / "sam_cv.docx"
    own.write_bytes(b"the user's own file")
    first = await call_tool("read_pdf", ctx, {"path": str(pdf)})
    again = await call_tool("read_pdf", ctx, {"path": str(pdf)})
    assert own.read_bytes() == b"the user's own file"
    assert Path(first.docx).parent == uploads and first.docx == again.docx != str(own)
    assert (first.pages, first.hidden_chars, first.preview) == (2, 0, None)
    with pytest.raises(PreconditionFailed):
        await call_tool("read_pdf", ctx, {"path": str(cv_fixtures.path("cv_reference"))})


@pytest.mark.needs_mcp
async def test_s19_t10_mcp_gives_the_path_of_the_copy(tmp_path, reader, pdf, jd) -> None:
    """S19-T10: the assistant gets the path to show; the analysis runs with that path only."""
    from mcp import Client

    from mcp_server.server import build_server

    ctx = make_tool_ctx(tmp_path, scripted())
    link = tmp_path / "link.pdf"
    link.symlink_to(pdf)
    before = _sha(pdf)
    async with Client(build_server(ctx)) as client:
        bad = await client.call_tool("analyze", {"jd_text": jd, "cv_path": str(link)})
        assert bad.is_error and "link" in bad.content[0].text
        got = await client.call_tool("analyze", {"jd_text": jd, "cv_path": str(pdf)})
        assert not got.is_error and not got.structured_content["ok"]
        text = got.content[0].text
        copy = next(Path(w.rstrip(".,")) for w in text.split() if w.startswith("/"))
        assert copy.is_file() and copy.name == "sam_cv.docx" and "analyze" in text
        assert ctx.llm.calls_for("extract_cv") == []
        content = copy.read_bytes()
        done = await client.call_tool("analyze", {"jd_text": jd, "cv_path": str(copy)})
        assert not done.is_error and done.structured_content["ok"]
        assert copy.read_bytes() == content and _sha(pdf) == before
        reader["reason"] = "This PDF is a scan."
        bad = await client.call_tool("analyze", {"jd_text": jd, "cv_path": str(pdf)})
        assert bad.is_error and "scan" in bad.content[0].text
        tools = (await client.list_tools()).tools
        assert "read_pdf" not in {t.name for t in tools}
        assert "PDF" in next(t for t in tools if t.name == "analyze").description


@pytest.fixture
def terminal(tmp_path, reader, pdf, jd, monkeypatch):
    """Runs a command with a scripted model and its own home folder."""
    script = tmp_path / "script.yaml"
    script.write_text(
        yaml.safe_dump(
            {
                "defaults": {
                    "jd_check": {"multiple": False, "titles": ["Backend Engineer"]},
                    "extract_jd": jd_reply(),
                    "extract_cv": {"facts": []},
                    "match_judge": {"results": []},
                    "score_reason": {"reason": "Fine."},
                }
            }
        )
    )
    monkeypatch.setenv("GROUNDCV_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("GROUNDCV_TESTING", "1")
    monkeypatch.setenv("GROUNDCV_LLM", f"fake:{script}")
    (tmp_path / "jd.txt").write_text(jd)

    def run(command: str, *args: str, typed: str = ""):
        words = [command, str(pdf), str(tmp_path / "jd.txt"), *args]
        return CliRunner().invoke(cli, words, input=typed)

    return run


@pytest.mark.parametrize("typed", ["", "\n", "n\n"])
def test_s19_t10_tailor_asks_first(terminal, tmp_path, typed) -> None:
    """S19-T10: no answer or a no stops before anything is analysed; the copy's path is shown."""
    out = tmp_path / "result" / "tailored.docx"
    result = terminal("tailor", "--out", str(out), typed=typed)
    (copy,) = out.parent.iterdir()
    assert result.exit_code == 1 and not out.exists()
    assert copy.suffix == ".docx" and str(copy) in result.output.replace("\n", "")
    assert "Reading your CV" not in result.output


def test_s19_t10_tailor_goes_on_after_a_yes(terminal, tmp_path, monkeypatch) -> None:
    """S19-T10: after a yes the copy is the CV, and the user's files next to --out stay."""
    import core.tools as core_tools

    seen = []

    async def analyze(name, ctx, payload=None, session_id="default"):
        seen.append((name, payload["cv_path"]))
        raise PreconditionFailed("stop here")

    monkeypatch.setattr(core_tools, "call_tool", analyze)
    first = terminal("tailor", "--out", str(tmp_path / "r" / "t.docx"), typed="y\n")
    ((name, copy),) = seen
    assert name == "analyze" and "stop here" in first.output
    own = Path(copy)
    own.write_bytes(b"corrected by the user")
    terminal("tailor", "--out", str(tmp_path / "r" / "t.docx"), typed="y\n")
    assert own.read_bytes() == b"corrected by the user" and seen[1][1] != copy
    terminal("tailor", "--out", seen[1][1], typed="y\n")
    assert len(seen) == 3 and seen[2][1] != seen[1][1]


def test_s19_t10_gaps_asks_only_for_the_real_profile(terminal, tmp_path) -> None:
    """S19-T10: `gaps --keep-profile` asks; plain `gaps` and `analyze` only say so."""
    result = terminal("gaps", "--keep-profile", typed="n\n")
    assert result.exit_code == 1 and "Your match" not in result.output
    (copy,) = (tmp_path / "home" / "sessions" / "default" / "uploads").iterdir()
    assert str(copy) in result.output.replace("\n", "")
    result = terminal("gaps", typed="done\n")
    assert "Your match" in result.stdout and "Word copy" in result.stderr
    result = terminal("analyze", "--json")
    assert result.exit_code == 0 and "Word copy" in result.stderr
    assert "Word copy" not in result.stdout


def test_s19_t10_terminal_refusals(terminal, reader, tmp_path) -> None:
    """S19-T10: a PDF that can't be read ends every command with the reason."""
    reader["reason"] = "This PDF is a scan."
    for command in (("analyze",), ("gaps",), ("tailor", "--out", str(tmp_path / "t.docx"))):
        result = terminal(*command)
        assert result.exit_code == 1 and "This PDF is a scan." in result.stderr, command


# -- S19-T11: the user's file and the logs --------------------------------------


async def test_s19_t11_the_pdf_is_unchanged_and_logs_are_quiet(
    tmp_path, reader, pdf, jd, caplog
) -> None:
    """S19-T11: the uploaded PDF is byte-identical after the whole path, also in the session
    folder, and the logs hold neither CV text nor file names."""
    caplog.set_level(logging.DEBUG)
    engine = make_engine(tmp_path)
    before = _sha(pdf)
    await say(engine, jd, [str(pdf)])
    assert _analysed(await say(engine, YES))
    uploads = engine.ctx.settings.home_dir / "sessions" / "default" / "uploads"
    assert _sha(pdf) == before == _sha(uploads / pdf.name)
    reader["reason"] = "This PDF is a scan."
    await say(engine, "", [str(pdf)])
    assert "tool run name=read_pdf" in caplog.text
    for private in ("sam_cv", "Mentored", "Company B", "This PDF is a scan"):
        assert private not in caplog.text, private
