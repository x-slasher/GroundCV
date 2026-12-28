"""S0-T01, S0-T02: package layout, CLI entry point, settings."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from core.config import Settings


def test_s0_t01_imports_and_cli_help() -> None:
    """S0-T01: `import core, conversation, api` works and `groundcv --help` exits 0."""
    import api
    import conversation
    import core

    assert core and conversation and api
    script = shutil.which("groundcv", path=Path(sys.executable).parent)  # .exe on Windows
    assert script, "console script `groundcv` is not installed"
    result = subprocess.run([script, "--help"], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert "groundcv" in result.stdout.lower()


def test_s0_t02_config_overrides_and_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """S0-T02: env overrides and defaults; no `uncertain_band`."""
    for name in ("GROUNDCV_MODEL", "OLLAMA_HOST", "GROUNDCV_HOME", "GROUNDCV_EMBED_MODEL"):
        monkeypatch.delenv(name, raising=False)
    defaults = Settings()
    assert defaults.model == "gemma4:e4b"  # benchmark choice (R20)
    assert defaults.embed_model == "qwen3-embedding:0.6b"
    assert defaults.ollama_host == "http://127.0.0.1:11434"
    assert defaults.home == Path("~/.groundcv")
    assert (defaults.rerank_low, defaults.rerank_high) == (0.55, 0.60)  # tuned in Stage 2 (R19)
    assert (defaults.nli_pass, defaults.nli_fail) == (0.80, 0.50)
    assert (defaults.num_ctx, defaults.num_thread, defaults.tau_low) == (4096, 6, 0.35)
    assert defaults.session_ttl_hours == 24
    assert (defaults.max_upload_mb, defaults.max_unzipped_mb, defaults.soffice_timeout_s) == (
        10,
        50,
        60,
    )
    assert "uncertain_band" not in Settings.model_fields

    monkeypatch.setenv("GROUNDCV_MODEL", "qwen3.5:4b")
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:9999")
    monkeypatch.setenv("GROUNDCV_HOME", "/tmp/somewhere")
    monkeypatch.setenv("GROUNDCV_EMBED_MODEL", "other-embed")
    overridden = Settings()
    assert overridden.model == "qwen3.5:4b"
    assert overridden.ollama_host == "http://127.0.0.1:9999"
    assert overridden.home == Path("/tmp/somewhere")
    assert overridden.embed_model == "other-embed"

    # Hard rule 5: Ollama must be on this machine.
    for given, expected in (
        ("http://localhost:11434", "http://localhost:11434"),
        ("http://[::1]:11434", "http://[::1]:11434"),
        ("127.0.0.1:11434", "http://127.0.0.1:11434"),
        ("0.0.0.0:11434", "http://127.0.0.1:11434"),
    ):
        monkeypatch.setenv("OLLAMA_HOST", given)
        assert Settings().ollama_host == expected
    for remote in ("http://192.168.1.20:11434", "https://ollama.example.com"):
        monkeypatch.setenv("OLLAMA_HOST", remote)
        with pytest.raises(ValidationError, match="this machine"):
            Settings()
