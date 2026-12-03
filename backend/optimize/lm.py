"""The proposer model for DSPy: the configured local Ollama model, nothing else (Stage 8,
owner decision 4). A small engine speaks Ollama's /api/chat directly, so no provider SDK and no
litellm are involved. Every call counts against the run's call budget.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

import httpx

from core.budget import prompt_tokens
from core.config import Settings

log = logging.getLogger(__name__)
PROPOSER_NUM_CTX = 8192  # the proposer reads summaries and examples; the app keeps num_ctx


class CallBudget:
    """A hard cap on model calls for one optimization run (S8-T09)."""

    def __init__(self, max_calls: int) -> None:
        self.max_calls = max_calls
        self.used = 0
        self.refused = 0
        self._lock = threading.Lock()

    def take(self) -> bool:
        """Count one call; False once the cap is reached (the caller must not call)."""
        with self._lock:
            if self.used >= self.max_calls:
                if not self.refused:
                    log.info("call budget reached max_calls=%d", self.max_calls)
                self.refused += 1
                return False
            self.used += 1
            return True

    @property
    def exhausted(self) -> bool:
        return self.used >= self.max_calls

    def __deepcopy__(self, memo: dict) -> CallBudget:
        return self  # DSPy copies programs; the budget must stay shared


def _text(parts: Any) -> str:
    from dspy.lm15 import TextPart

    if isinstance(parts, str):
        return parts
    return "".join(p.text for p in parts if isinstance(p, TextPart))


class OllamaEngine:
    """`complete(Request) -> Response` against the local Ollama (DSPy engine contract)."""

    def __init__(
        self, settings: Settings, budget: CallBudget, num_ctx: int = PROPOSER_NUM_CTX
    ) -> None:
        self.settings = settings
        self.budget = budget
        self.num_ctx = num_ctx
        self.client = httpx.Client(
            base_url=settings.ollama_host,
            timeout=httpx.Timeout(settings.llm_timeout_s, connect=settings.llm_connect_timeout_s),
            trust_env=False,
        )

    def complete(self, request: Any) -> Any:
        from dspy.lm15 import Message, Response, TextPart, Usage

        messages = []
        if request.system is not None:
            messages.append({"role": "system", "content": _text(request.system)})
        messages += [{"role": m.role, "content": _text(m.parts)} for m in request.messages]
        if not self.budget.take():
            text, usage = "", Usage(input_tokens=0, output_tokens=0, total_tokens=0)
        else:
            max_tokens = request.config.max_tokens or 1024
            needed = prompt_tokens(messages, self.settings.chars_per_token) + max_tokens
            if needed > self.num_ctx:  # never let Ollama truncate silently (hard rule 11)
                raise ValueError(f"proposer prompt needs {needed} tokens (num_ctx {self.num_ctx})")
            temperature = request.config.temperature
            body = {
                "model": self.settings.model,
                "messages": messages,
                "stream": False,
                "think": False,
                "options": {
                    "temperature": 0.7 if temperature is None else temperature,
                    "num_ctx": self.num_ctx,
                    "num_thread": self.settings.num_thread,
                    "num_predict": max_tokens,
                },
            }
            reply = self.client.post("/api/chat", json=body)
            reply.raise_for_status()
            data = reply.json()
            text = data.get("message", {}).get("content", "")
            usage = Usage(
                input_tokens=data.get("prompt_eval_count", 0),
                output_tokens=data.get("eval_count", 0),
                total_tokens=data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
            )
        return Response(
            id=None,
            model=self.settings.model,
            message=Message.assistant([TextPart(text)]),
            finish_reason="stop",
            usage=usage,
        )

    def close(self) -> None:
        self.client.close()

    def __deepcopy__(self, memo: dict) -> OllamaEngine:
        return self


def make_proposer_lm(settings: Settings, budget: CallBudget) -> Any:
    import dspy

    class OllamaLM(dspy.BaseLM):
        pass

    engine = OllamaEngine(settings, budget)
    return OllamaLM(settings.model, "chat", 0.7, 1024, False, engine=engine)
