"""FakeLLM: a scripted `LLMClient` for tests (re-exported by tests/conftest.py).

It lives in `core` so the CLI can load it through the app context (R44) when
`GROUNDCV_LLM=fake:<script.yaml>` and `GROUNDCV_TESTING=1`.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from core import tracing
from core.budget import DEFAULT_CHARS_PER_TOKEN, ensure_fits
from core.llm import DEFAULT_MAX_OUTPUT_TOKENS, LLMError, Schema, parse_reply

EMBED_DIM = 32


class UnqueuedPrompt(AssertionError):
    """A test made an LLM call it did not queue a response for."""


@dataclass
class FakeCall:
    prompt_name: str
    messages: list[dict]
    schema: Schema | None
    temperature: float
    prompt_tokens: int


@dataclass
class FakeLLM:
    num_ctx: int = 4096
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN
    calls: list[FakeCall] = field(default_factory=list)
    embed_calls: list[list[str]] = field(default_factory=list)
    _queues: dict[str, deque] = field(default_factory=lambda: defaultdict(deque))
    _responders: dict[str, Callable[[list[dict]], Any]] = field(default_factory=dict)
    _vectors: deque = field(default_factory=deque)

    # -- scripting ---------------------------------------------------------

    def queue(self, prompt_name: str, response: Any) -> FakeLLM:
        """Queue one response for `prompt_name`.

        A response can be a string, a dict, a Pydantic model, an Exception to raise, or a
        callable that takes the messages and returns one of those. For schema calls, strings
        and dicts are validated against the schema like a real reply, so a test can queue
        invalid output on purpose.
        """
        self._queues[prompt_name].append(response)
        return self

    def respond(self, prompt_name: str, responder: Callable[[list[dict]], Any]) -> FakeLLM:
        """Answer every call of `prompt_name` (after its queue is empty) with
        `responder(messages)`."""
        self._responders[prompt_name] = responder
        return self

    def queue_embeddings(self, vectors: list[list[float]]) -> FakeLLM:
        """Queue vectors to return, in order, instead of the hash-based ones."""
        self._vectors.extend(vectors)
        return self

    def pending(self) -> dict[str, int]:
        return {k: len(v) for k, v in self._queues.items() if v}

    def calls_for(self, prompt_name: str) -> list[FakeCall]:
        return [c for c in self.calls if c.prompt_name == prompt_name]

    @classmethod
    def from_script(cls, path: str | Path) -> FakeLLM:
        """Load a YAML script: `{responses: {prompt_name: [response, ...]},
        defaults: {prompt_name: response}, embeddings: [...]}`. A default answers every call
        of that prompt once its queued responses are used up."""
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        fake = cls()
        for name, responses in (data.get("responses") or {}).items():
            for response in responses:
                fake.queue(name, response)
        for name, response in (data.get("defaults") or {}).items():
            fake.respond(name, lambda messages, r=response: r)
        if data.get("embeddings"):
            fake.queue_embeddings(data["embeddings"])
        return fake

    # -- LLMClient ---------------------------------------------------------

    async def chat(
        self,
        prompt_name: str,
        messages: list[dict],
        schema: Schema | None = None,
        temperature: float = 0.1,
        *,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    ) -> str | BaseModel | dict:
        with tracing.span(
            "llm.chat",
            prompt=prompt_name,
            model="fake",
            schema_call=schema is not None,
            max_output_tokens=max_output_tokens,
        ) as span:
            result = await self._chat(prompt_name, messages, schema, temperature, max_output_tokens)
            span.set(attempts=1, retries=0, prompt_tokens_est=self.calls[-1].prompt_tokens)
            return result

    async def _chat(
        self,
        prompt_name: str,
        messages: list[dict],
        schema: Schema | None,
        temperature: float,
        max_output_tokens: int,
    ) -> str | BaseModel | dict:
        tokens = ensure_fits(messages, max_output_tokens, self.num_ctx, self.chars_per_token)
        self.calls.append(FakeCall(prompt_name, list(messages), schema, temperature, tokens))
        queue = self._queues.get(prompt_name)
        if queue:
            response = queue.popleft()
        elif prompt_name in self._responders:
            response = self._responders[prompt_name]
        else:
            raise UnqueuedPrompt(f"FakeLLM has no queued response for prompt '{prompt_name}'.")
        if callable(response) and not isinstance(response, (BaseModel, BaseException)):
            response = response(list(messages))
        if isinstance(response, BaseException):
            raise response
        if schema is None:
            if isinstance(response, str):
                return response
            if isinstance(response, BaseModel):
                return response.model_dump_json()
            return json.dumps(response)
        if isinstance(response, BaseModel):
            response = response.model_dump(mode="json")
        content = response if isinstance(response, str) else json.dumps(response)
        try:
            return parse_reply(content, schema)
        except ValueError as exc:
            raise LLMError(f"FakeLLM response for '{prompt_name}' is invalid: {exc}") from None

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.embed_calls.append(list(texts))
        with tracing.span("llm.embed", model="fake", count=len(texts)):
            pass
        return [self._vectors.popleft() if self._vectors else hash_vector(t) for t in texts]


def hash_vector(text: str, dim: int = EMBED_DIM) -> list[float]:
    """Deterministic unit vector derived from the text."""
    digest = b""
    counter = 0
    while len(digest) < dim * 2:
        digest += hashlib.sha256(f"{counter}:{text}".encode()).digest()
        counter += 1
    raw = [(int.from_bytes(digest[i * 2 : i * 2 + 2], "big") / 65535.0) * 2 - 1 for i in range(dim)]
    norm = sum(x * x for x in raw) ** 0.5 or 1.0
    return [x / norm for x in raw]
