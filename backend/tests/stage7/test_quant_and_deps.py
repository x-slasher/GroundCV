"""Stage 7: quantization study script (S7-T09) and dependency licenses (S7-T10)."""

from __future__ import annotations

import importlib.metadata
import io

import pytest

from scripts import check_licenses
from scripts import quant_study as qs


@pytest.fixture
def no_ollama(monkeypatch):
    """Installed tags are mocked; any real pull is recorded instead of run."""
    pulls: list[list[str]] = []

    def fake_run(cmd, *args, **kwargs):
        if cmd[:2] == ["ollama", "pull"]:
            pulls.append(cmd)

            class Done:
                returncode = 0

            return Done()
        raise AssertionError(f"unexpected command {cmd}")

    monkeypatch.setattr(qs, "installed_tags", lambda settings: {"gemma4:e4b": "Q4_K_M"})
    monkeypatch.setattr(qs.subprocess, "run", fake_run)
    return pulls


def test_s7_t09_dry_run_lists_tags_and_pulls_nothing(no_ollama, capsys, tmp_path) -> None:
    """S7-T09: --dry-run lists the tags, sizes and steps and downloads nothing."""
    out_file = tmp_path / "PERFORMANCE.md"
    code = qs.main(["--dry-run", "--tags", "gemma4:e4b,qwen3.5:4b", "--out", str(out_file)])
    out = capsys.readouterr().out
    assert code == 0
    assert "gemma4:e4b" in out and "qwen3.5:4b" in out
    assert "Would download qwen3.5:4b (3.3 GB)" in out
    assert "Steps per tag" in out
    assert no_ollama == [] and not out_file.exists()


def test_s7_t09_no_pull_without_yes(no_ollama, monkeypatch, capsys, tmp_path) -> None:
    """S7-T09: without --yes and with "n" on stdin, nothing is pulled."""
    monkeypatch.setattr("sys.stdin", io.StringIO("n\n"))
    out_file = tmp_path / "PERFORMANCE.md"
    code = qs.main(["--tags", "qwen3.5:4b", "--out", str(out_file)])
    assert code == 0
    assert no_ollama == []
    assert "Skipped qwen3.5:4b" in capsys.readouterr().out
    assert not out_file.exists()


@pytest.mark.needs_models
def test_s7_t09_replay_writes_report(tmp_path) -> None:
    """S7-T09: with recorded replies the study runs the evals and writes a valid
    PERFORMANCE.md table with one row per tag and a recommendation. The recordings were made
    with the reranker on, so the reranker model must be present (as in S6-T15)."""
    out_file = tmp_path / "PERFORMANCE.md"
    code = qs.main(
        [
            "--replay",
            str(qs.ROOT / "tests/eval/replay"),
            "--tags",
            "a:q4,b:q8",
            "--out",
            str(out_file),
        ]
    )
    assert code == 0
    text = out_file.read_text()
    table = [line for line in text.splitlines() if line.startswith("|")]
    assert len(table) == 4  # header, separator, two tags
    assert all(line.count("|") == table[0].count("|") for line in table)
    assert "`a:q4`" in text and "`b:q8`" in text
    assert "## Recommendation" in text and "Replay run" in text
    agreement = float(table[2].split("|")[3])
    assert agreement > 0.8  # the replayed Stage 2 eval really ran


def _result(tag: str, seconds: float, memory: float, agreement: float = 0.92) -> qs.TagResult:
    return qs.TagResult(
        tag,
        metrics={
            "label_agreement": agreement,
            "recall_at_5": 0.97,
            "schema_errors": 0.0,
            "answer_mapping": 0.8,
            "median_seconds_per_jd": seconds,
        },
        model_mem_gb=memory,
    )


def test_s7_t09_recommendation_rule() -> None:
    """S7-T09: another tag is recommended only if it passes every gated metric and is faster
    or smaller; otherwise the default stays."""
    baseline = {"label_agreement": 0.92, "recall_at_5": 0.965, "schema_errors": 0.0}
    default = _result("d", 30, 8)
    assert qs.recommend([default, _result("slow", 40, 9)], "d", baseline)[0] == "d"
    assert qs.recommend([default, _result("fast", 20, 9)], "d", baseline)[0] == "fast"
    assert qs.recommend([default, _result("small", 35, 5)], "d", baseline)[0] == "small"
    worse = _result("fast_but_worse", 10, 4, agreement=0.85)
    assert qs.recommend([default, worse], "d", baseline)[0] == "d"
    failed = qs.TagResult("broken", error="run failed (LLMError)")
    assert qs.recommend([default, failed], "d", baseline)[0] == "d"


def test_s7_t10_license_check_with_new_dependencies() -> None:
    """S7-T10: the license check passes with the Stage 7 dependencies installed, and they are
    permissively licensed."""
    for name in ("opentelemetry-api", "opentelemetry-sdk"):
        dist = importlib.metadata.distribution(name)
        assert check_licenses.classify(check_licenses.license_of(dist)) == "ok", name
    assert check_licenses.check() == []


async def test_study_wrapper_passes_stats_through() -> None:
    """The eval runner times calls through `last_stats`; the study's wrapper must expose it
    (the first live report had an empty prompt-eval column)."""

    class Inner:
        last_stats = "stats"

        async def chat(self, *args, **kwargs):
            return "ok"

    assert qs.StatsLLM(Inner()).last_stats == "stats"


def test_incomplete_openvino_ir_is_detected(tmp_path) -> None:
    """An interrupted download leaves `.xml` files without weights; the benchmark must not
    treat that folder as a model (the first live run recorded a load error as a decision)."""
    from scripts import bench_openvino as bo

    assert bo.ir_missing(tmp_path) == ["openvino_language_model.bin"]
    (tmp_path / "openvino_language_model.xml").write_text("<net/>")
    (tmp_path / "openvino_tokenizer.xml").write_text("<net/>")
    (tmp_path / "openvino_tokenizer.bin").write_bytes(b"\0")
    assert bo.ir_missing(tmp_path) == ["openvino_language_model.bin"]
    (tmp_path / "openvino_language_model.bin").write_bytes(b"")
    assert not bo.ir_complete(tmp_path)
    (tmp_path / "openvino_language_model.bin").write_bytes(b"\0")
    assert bo.ir_complete(tmp_path)
