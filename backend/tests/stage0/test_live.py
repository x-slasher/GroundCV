"""S0-T10 (live): Ollama reachable, models pulled, one schema call, token reference counts."""

from __future__ import annotations

import json

import httpx
import pytest
import yaml

from core.config import Settings
from core.llm import OllamaClient, build_messages
from tests.stage0.helpers import SAMPLES_PATH, TOKEN_REFS_PATH, Ping

pytestmark = pytest.mark.live


async def _raw_count(client: httpx.AsyncClient, model: str, text: str, num_ctx: int) -> int:
    """Tokens Ollama evaluates for `text` with no chat template (raw mode)."""
    response = await client.post(
        "/api/generate",
        json={
            "model": model,
            "prompt": text,
            "raw": True,
            "stream": False,
            "think": False,
            "options": {"num_predict": 1, "num_ctx": num_ctx, "temperature": 0},
        },
    )
    response.raise_for_status()
    return int(response.json()["prompt_eval_count"])


async def write_token_refs(settings: Settings) -> dict:
    samples = yaml.safe_load(SAMPLES_PATH.read_text())["samples"]
    async with httpx.AsyncClient(base_url=settings.ollama_host, timeout=300) as client:
        # Overhead of an (almost) empty raw prompt: "a" is one token, the rest is fixed cost
        # such as a BOS token. Subtracted from every count (R63).
        overhead = max(0, await _raw_count(client, settings.model, "a", settings.num_ctx) - 1)
        counts = {}
        for name, text in samples.items():
            raw = await _raw_count(client, settings.model, text, settings.num_ctx)
            counts[name] = raw - overhead
    data = {"model": settings.model, "overhead": overhead, "counts": counts}
    TOKEN_REFS_PATH.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    return data


async def test_s0_t10_live_ollama_models_schema_call_and_token_refs() -> None:
    """S0-T10: Ollama reachable, chat and embedding models pulled, one valid schema call,
    and tests/stage0/token_refs.json written if missing."""
    settings = Settings()
    async with httpx.AsyncClient(base_url=settings.ollama_host, timeout=10) as client:
        response = await client.get("/api/tags")
    assert response.status_code == 200, "Ollama is not reachable"
    installed = {m["name"] for m in response.json()["models"]}
    assert settings.model in installed, f"run: ollama pull {settings.model}"
    assert settings.embed_model in installed, f"run: ollama pull {settings.embed_model}"

    async with OllamaClient(settings) as llm:
        result = await llm.chat("ping", build_messages("ping", {"word": "ready"}), Ping, 0.0)
        assert isinstance(result, Ping)
        assert result.ok is True and result.word == "ready"
        vectors = await llm.embed(["Python developer", "Kafka streaming"])
        assert len(vectors) == 2 and len(vectors[0]) == len(vectors[1]) > 0

    if not TOKEN_REFS_PATH.exists():
        data = await write_token_refs(settings)
        assert all(count > 0 for count in data["counts"].values())
