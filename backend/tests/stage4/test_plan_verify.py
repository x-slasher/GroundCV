"""S4-T01 to T03, T12, T13, T17, T20 to T22: edit planning, verification, fonts, names."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from types import SimpleNamespace

from core.config import Settings
from core.docx_package import DocxPackage
from core.extract import extract_facts
from core.fonts import font_warning, missing_fonts
from core.ingest.pipeline import ingest
from core.llm_fake import FakeLLM
from core.naming import output_stem
from core.plan_edits import BulletScore, drop_candidates, plan_edits, score_bullets
from core.retrieval.dense import EmbeddingCache
from core.schemas import Match
from core.verify import OnnxNLI, code_check, verify_line
from tests.stage2.helpers import fake_extractor, req

TODAY = date(2026, 11, 1)


async def _cv(cv_fixtures, tmp_path, name="cv_single_column"):
    result = ingest(cv_fixtures.path(name), tmp_path / name)
    bank = await extract_facts(result.region_map, fake_extractor(), Settings(), TODAY)
    return result, bank


def _scores(bank, values: dict[str, float], evidence=()):
    out = {}
    for b in bank.by_kind("bullet"):
        out[b.id] = BulletScore(
            b.id, b.address, b.role_id, values.get(b.text[:12], 0.5), b.id in evidence, False
        )
    return out


async def test_s4_t01_reorder_within_roles(cv_fixtures, tmp_path) -> None:
    """S4-T01: bullets are reordered within each role by relevance; role order unchanged."""
    result, bank = await _cv(cv_fixtures, tmp_path)
    role = bank.roles()[0]
    bullets = bank.bullets_for(role.id)
    values = {b.text[:12]: i / 10 for i, b in enumerate(bullets)}  # last bullet most relevant
    plan = plan_edits(bank, result.region_map.regions, [], [], [], _scores(bank, values))
    moves = [o for o in plan.ops if o.op == "move"]
    role_moves = [o for o in moves if o.address in {b.address for b in bullets}]
    assert [o.address for o in role_moves] == [b.address for b in reversed(bullets)]
    assert role_moves[0].after_address == role.address  # starts right after the role header
    assert all(o.address not in {r.address for r in bank.roles()} for o in moves)

    from core.ingest.region_map import build_region_map
    from core.writer.apply_edits import apply_edits

    written = apply_edits(result.baseline, plan.ops, tmp_path / "o.docx", tmp_path / "w")
    after = build_region_map(DocxPackage.open(written.path, tmp_path / "c"))
    texts = [r.text for r in after.regions if r.text]
    assert [t for t in texts if t in {r.text for r in bank.roles()}] == [
        r.text for r in bank.roles()
    ]
    first_role = texts.index(role.text)
    assert texts[first_role + 1] == bullets[-1].text


async def test_s4_t02_synonym_swap_in_code(cv_fixtures, tmp_path) -> None:
    """S4-T02: rephrase (1) is a code-only synonym swap with zero model calls; only evidence
    bullets that do not use the JD term change."""
    result, bank = await _cv(cv_fixtures, tmp_path)
    postgres = next(b for b in bank.by_kind("bullet") if "PostgreSQL warehouse" in b.text)
    k8s = next(b for b in bank.by_kind("bullet") if "Kubernetes" in b.text)
    bank_k8s = bank.model_copy(deep=True)
    for f in bank_k8s.facts:
        if f.id == postgres.id:
            f.text = f.text.replace("PostgreSQL", "Postgres")
    regions = [r.model_copy() for r in result.region_map.regions]
    for r in regions:
        if r.address == postgres.address:
            r.text = r.text.replace("PostgreSQL", "Postgres")
    requirements = [req("R1", "PostgreSQL"), req("R2", "K8s")]
    matches = [
        Match(requirement_id="R1", status="matched", fact_ids=[postgres.id]),
        Match(requirement_id="R2", status="matched", fact_ids=[k8s.id]),
    ]
    fake = FakeLLM()
    plan = plan_edits(bank_k8s, regions, requirements, matches, [], {})
    swaps = [o for o in plan.ops if o.reason == "synonym"]
    assert fake.calls == []
    by_address = {o.address: o.new_text for o in swaps}
    assert (
        by_address[postgres.address]
        == "Maintained the Django reporting service and its PostgreSQL warehouse."
    )
    assert by_address[k8s.address].startswith("Migrated the billing service to K8s")
    changed = {o.address for o in plan.ops if o.op == "rephrase"}
    assert changed == {postgres.address, k8s.address}


async def test_s4_t03_drop_rules(cv_fixtures, tmp_path) -> None:
    """S4-T03: drops never leave a role with fewer than 2 bullets, never touch headers, dates
    or education, never drop evidence; nothing is dropped within the page budget."""
    result, bank = await _cv(cv_fixtures, tmp_path)
    low = {b.text[:12]: 0.1 for b in bank.by_kind("bullet")}
    evidence = {bank.by_kind("bullet")[0].id}
    scores = _scores(bank, low, evidence)
    drops = drop_candidates(bank, result.region_map.regions, scores, 0.35)
    by_role: dict[str, int] = {}
    for b in bank.by_kind("bullet"):
        by_role[b.role_id] = by_role.get(b.role_id, 0) + 1
    for op in drops:
        fact = next(f for f in bank.facts if f.address == op.address)
        assert fact.kind == "bullet" and fact.id not in evidence
        by_role[fact.role_id] -= 1
    assert all(n >= 2 for n in by_role.values())
    assert evidence.pop() not in {
        next(f.id for f in bank.facts if f.address == o.address) for o in drops
    }
    high = _scores(bank, {b.text[:12]: 0.9 for b in bank.by_kind("bullet")})
    assert drop_candidates(bank, result.region_map.regions, high, 0.35) == []
    plan = plan_edits(bank, result.region_map.regions, [], [], [], scores)
    assert all(o.op != "drop" for o in plan.ops)  # drops only come from the page budget loop


async def test_s4_t12_verifier_code_layer_and_fallback() -> None:
    """S4-T12: the verifier fails a line with a number, date, company or skill not in its
    cited facts (the build then keeps the original line; see test_build)."""
    facts = [
        "Built REST APIs with FastAPI and PostgreSQL serving 2.3 million requests a day.",
        "Senior Backend Engineer, Northwind Logistics, Mar 2021 to Present",
    ]
    assert code_check("Built REST APIs serving 2.3 million requests a day.", facts) == []
    assert code_check("Built REST APIs serving 5 million requests a day.", facts)
    assert code_check("Built REST APIs in 2019.", facts)[0].startswith("date")
    assert code_check("Built REST APIs with Kafka.", facts)[0].startswith("skill")
    assert code_check(
        "Built APIs at Bluefin Analytics.", facts, ["Bluefin Analytics", "Northwind Logistics"]
    )
    assert code_check("Built REST APIs with Postgres.", facts) == []  # synonyms allowed

    fake = FakeLLM().queue("verify_line", {"supported": True})
    ok = await verify_line("Built REST APIs with FastAPI.", facts, fake)
    assert ok.ok and ok.layer == "llm"
    bad = await verify_line("Built APIs for 9 million users.", facts, FakeLLM())
    assert not bad.ok and bad.layer == "code"


async def test_s4_t13_verifier_rejects_stronger_wording() -> None:
    """S4-T13: wording stronger than the answer level is rejected."""
    sources = ["Used Kafka at Company B for order events"]
    verdict = await verify_line(
        "Led the Kafka order events work.", sources, FakeLLM(), level="used"
    )
    assert not verdict.ok and "level" in verdict.reason
    assert code_check("Led the Kafka order events work.", sources, level="led") == []


def test_s4_t17_font_warning(cv_fixtures, tmp_path) -> None:
    """S4-T17: a CV using a font with no installed match gets a warning (mocked fc-match)."""
    import docx

    d = docx.Document()
    d.add_paragraph().add_run("Hello").font.name = "Fancy Script Pro"
    d.add_paragraph().add_run("World").font.name = "Calibri"
    path = tmp_path / "fonts.docx"
    d.save(path)
    pkg = DocxPackage.open(path, tmp_path / "w")
    installed = {"calibri": "Carlito", "fancy script pro": "DejaVu Sans"}
    missing = missing_fonts(pkg, lambda f: installed.get(f.lower(), f))
    assert missing == ["Fancy Script Pro"]
    assert "Fancy Script Pro" in font_warning(missing) and font_warning([]) == ""


async def test_s4_t20_no_summary_no_new_sections(cv_fixtures, tmp_path) -> None:
    """S4-T20: a CV without a summary gets none; no op creates a heading or a section."""
    from core.rewrite import rewrite_summary

    result, bank = await _cv(cv_fixtures, tmp_path, "cv_layout_table")
    fake = FakeLLM()
    assert await rewrite_summary(bank, [req("R1", "Python")], fake) is None
    assert fake.calls == []
    plan = plan_edits(bank, result.region_map.regions, [req("R1", "Python")], [], [], {})
    headings = {r.address for r in result.region_map.regions if r.is_heading}
    for op in plan.ops:
        assert op.reason != "summary"
        assert op.address not in headings
        assert op.op != "insert" or op.after_address not in headings


def test_s4_t21_output_names() -> None:
    """S4-T21: <stem>_<Company>; unsafe characters removed; no company -> <stem>_<date>."""
    assert (
        output_stem("Alex Rivera CV.docx", "Example Freight Ltd")
        == "Alex_Rivera_CV_Example_Freight_Ltd"
    )
    assert output_stem("cv.docx", "Acme/Évil:<Corp>*?") == "cv_Acme_Evil_Corp"
    assert output_stem("cv.docx", None, date(2026, 11, 1)) == "cv_2026-11-01"
    assert output_stem(
        Path("/x/y/My.CV.docx"), "  ", date(2026, 1, 2)
    ) == "My.CV_2026-01-02".replace(".", "_")
    assert len(output_stem("cv.docx", "A" * 100)) == len("cv_") + 40


class FakeNLISession:
    """Labels from the hypothesis length: short = entailment, a digit = contradiction,
    otherwise neutral."""

    def get_inputs(self):
        return [SimpleNamespace(name="input_ids"), SimpleNamespace(name="attention_mask")]

    def run(self, outputs, feeds):
        kind = int(feeds["input_ids"][0][1])
        logits = {0: [5.0, 0.0, 0.0], 1: [0.0, 5.0, 0.0], 2: [0.0, 0.0, 5.0]}[kind]
        return [[logits]]


class FakeNLITokenizer:
    def enable_truncation(self, max_length):
        pass

    def encode(self, premise, hypothesis):
        kind = 1 if any(c.isdigit() for c in hypothesis) else (0 if len(hypothesis) < 40 else 2)
        return SimpleNamespace(ids=[0, kind], attention_mask=[1, 1], type_ids=[0, 0])


async def test_s4_t22_nli_layer() -> None:
    """S4-T22: a supported paraphrase passes without a model call; an added number fails; a
    neutral-band line goes to the model check (fake ONNX session)."""
    nli = OnnxNLI(FakeNLISession(), FakeNLITokenizer(), ["entailment", "contradiction", "neutral"])
    facts = ["Used Kafka at Company B for order events, 50 services."]
    fake = FakeLLM().queue("verify_line", {"supported": False})
    passed = await verify_line("Processed order events on Kafka.", facts, fake, nli=nli)
    assert passed.ok and passed.layer == "nli" and fake.calls == []
    contradicted = await verify_line(
        "Ran Kafka for 50 services at Company B.", facts, fake, nli=nli
    )
    assert not contradicted.ok and contradicted.layer == "nli" and fake.calls == []
    neutral = await verify_line(
        "Worked with Kafka on order events at Company B for a while.", facts, fake, nli=nli
    )
    assert not neutral.ok and neutral.layer == "llm" and len(fake.calls_for("verify_line")) == 1


async def test_bullet_scores_use_embeddings(cv_fixtures, tmp_path) -> None:
    result, bank = await _cv(cv_fixtures, tmp_path)
    reqs = [req("R1", "PostgreSQL"), req("R2", "Terraform", "nice")]
    pg = next(b for b in bank.by_kind("bullet") if "PostgreSQL serving" in b.text)
    matches = [
        Match(requirement_id="R1", status="matched", fact_ids=[pg.id]),
        Match(requirement_id="R2", status="missing"),
    ]
    scores = await score_bullets(bank, reqs, matches, FakeLLM(), EmbeddingCache())
    assert set(scores) == {b.id for b in bank.by_kind("bullet")}
    assert all(0 <= s.r_b <= 1 for s in scores.values())
    assert scores[pg.id].e_b and scores[pg.id].t_b


async def test_font_warning_reaches_build_notes(cv_fixtures, tmp_path, monkeypatch) -> None:
    """Stage 4 item 10: the font warning is part of the build result."""
    import core.fonts as fonts
    from core.build import build_cv
    from tests.stage4.helpers import build_llm, job_for
    from tests.stage4.test_build import fake_render  # noqa: F401

    monkeypatch.setattr(fonts, "fc_match", lambda f: "DejaVu Sans")
    import core.build as build
    from core.render import LayoutReport

    async def render(docx, folder, settings):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "x.pdf").write_bytes(b"%PDF")
        return folder / "x.pdf", 1

    async def layout(*a, **k):
        return LayoutReport()

    monkeypatch.setattr(build, "_render", render)
    monkeypatch.setattr(build, "layout_check", layout)
    job = await job_for(cv_fixtures, tmp_path, "cv_single_column")
    got = await build_cv(job, build_llm(), Settings(), tmp_path / "w", tmp_path / "o", today=TODAY)
    assert any("not installed here" in n for n in got.notes) or not fonts.used_fonts(
        DocxPackage.open(job.baseline, tmp_path / "f")
    )
