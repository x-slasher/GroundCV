"""Stage 11 test helpers: a scripted model whose replies take time, and an Ollama mock that
answers through the same scripted responders (so `OllamaClient` and `llm_parallel` run)."""

from __future__ import annotations

import asyncio
import json
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from core.llm import load_prompt, prompt_names
from core.llm_fake import FakeLLM, hash_vector


@dataclass
class Interval:
    prompt: str
    start: float
    end: float = 0.0


@dataclass
class SlowFake(FakeLLM):
    """FakeLLM whose chat calls take `delays[prompt]` seconds (default `delay`). Records the
    start and end of every call and how many are running at once."""

    delay: float = 0.05
    delays: dict[str, float] = field(default_factory=dict)
    intervals: list[Interval] = field(default_factory=list)
    running: int = 0

    async def chat(self, prompt_name: str, messages: list[dict], *args: Any, **kwargs: Any):
        interval = Interval(prompt_name, time.monotonic())
        self.intervals.append(interval)
        self.running += 1
        try:
            await asyncio.sleep(self.delays.get(prompt_name, self.delay))
            return await super().chat(prompt_name, messages, *args, **kwargs)
        finally:
            self.running -= 1
            interval.end = time.monotonic()

    def of(self, prompt: str) -> list[Interval]:
        return [i for i in self.intervals if i.prompt == prompt]


def overlap(a: list[Interval], b: list[Interval]) -> bool:
    """Some call in `a` was running while some call in `b` was."""
    return any(x.start < y.end and y.start < x.end for x in a for y in b)


def prompt_of(messages: list[dict]) -> str:
    """The prompt name whose fixed text is this request's system message."""
    system = messages[0]["content"]
    for name in prompt_names():
        if load_prompt(name) == system:
            return name
    raise AssertionError("request with an unknown system prompt")


@dataclass
class OllamaMock:
    """An async MockTransport handler: /api/chat answers with `responders[prompt](messages)`,
    /api/embed with hash vectors. Each chat reply waits a random short time (seeded), so
    concurrent replies arrive out of order. Counts requests in flight."""

    responders: dict[str, Callable[[list[dict]], Any]]
    seed: int = 7
    max_wait: float = 0.02
    in_flight: int = 0
    peak: int = 0
    chats: list[str] = field(default_factory=list)
    bodies: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._random = random.Random(self.seed)

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path == "/api/embed":
            return httpx.Response(200, json={"embeddings": [hash_vector(t) for t in body["input"]]})
        self.bodies.append(body)
        name = prompt_of(body["messages"])
        self.chats.append(name)
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        try:
            await asyncio.sleep(self._random.uniform(0, self.max_wait))
            reply = self.responders[name](body["messages"])
        finally:
            self.in_flight -= 1
        content = reply if isinstance(reply, str) else json.dumps(reply)
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "message": {"role": "assistant", "content": content},
                "done": True,
                "prompt_eval_count": 10,
                "eval_count": 5,
            },
        )

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)
