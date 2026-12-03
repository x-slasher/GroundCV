"""App context factory (R44): the one place that builds the LLM client, stores and config.

`GROUNDCV_LLM=fake:<script.yaml>` selects FakeLLM, and `GROUNDCV_LLM=replay:<dir>` selects
ReplayLLM, but only when `GROUNDCV_TESTING=1`. Otherwise the setting is ignored and the real
Ollama client is used.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from core.config import Settings, get_settings
from core.llm import LLMClient, OllamaClient

log = logging.getLogger(__name__)


@dataclass
class AppContext:
    settings: Settings
    llm: LLMClient

    async def aclose(self) -> None:
        close = getattr(self.llm, "aclose", None)
        if close is not None:
            await close()


def build_llm(settings: Settings) -> LLMClient:
    choice = settings.llm.strip()
    if choice and not settings.testing:
        log.warning("GROUNDCV_LLM is ignored because GROUNDCV_TESTING is not set")
        choice = ""
    if choice.startswith("fake:"):
        from core.llm_fake import FakeLLM

        fake = FakeLLM.from_script(Path(choice.removeprefix("fake:")))
        fake.num_ctx = settings.num_ctx
        fake.chars_per_token = settings.chars_per_token
        return fake
    if choice.startswith("replay:"):
        from core.llm_replay import ReplayLLM

        return ReplayLLM(Path(choice.removeprefix("replay:")), embed_model=settings.embed_model)
    if choice:
        raise ValueError(f"Unknown GROUNDCV_LLM value: {choice!r}")
    return OllamaClient(settings)


def build_app_context(settings: Settings | None = None) -> AppContext:
    settings = settings or get_settings()
    return AppContext(settings=settings, llm=build_llm(settings))
