"""Ollama client: chat with JSON schema, embeddings, retries, budget checks, cancellation.

All LLM calls go through an `LLMClient`. Tests use `FakeLLM` (core/llm_fake.py, re-exported
by tests/conftest.py). Prompts live in core/prompts/<name>.md and are combined with the
variable parts by `build_messages`: the fixed prompt text first (system message), the
variable parts last, so Ollama can reuse the cached prefix.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import httpx
from pydantic import BaseModel, ValidationError

from core import tracing
from core.budget import ContextTooLarge, ensure_fits, estimate_messages, fits
from core.config import Settings, get_settings

__all__ = [
    "Cancelled",
    "CallStats",
    "ContextTooLarge",
    "LLMClient",
    "LLMError",
    "LLMSchemaError",
    "LLMUnavailable",
    "OllamaClient",
    "PromptNotFound",
    "build_messages",
    "load_prompt",
    "prompt_names",
]

log = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).parent / "prompts"
# The JSON tasks an optional helper model may serve (DECISIONS 40, Stage 9 amendment A1).
HELPER_PROMPTS = frozenset({"route", "parse_answers", "extract_jd"})
DEFAULT_MAX_OUTPUT_TOKENS = 1024
OUTPUT_CAP_FACTOR = 2  # num_predict = 2x the planned output budget (measured use is 3-5x below)
# Reading a CV or a job post and judging a match: no randomness, so the same input gives the
# same score. A retry after an unusable reply adds the error to the prompt, so it can differ.
READING_TEMPERATURE = 0.0
SCHEMA_RETRIES = 2  # retries after the first attempt (3 requests in total)

Schema = type[BaseModel] | dict[str, Any]


class LLMError(Exception):
    """Base class for LLM failures."""


class LLMUnavailable(LLMError):
    """Ollama could not be reached or did not answer in time."""


class LLMSchemaError(LLMError):
    """The model kept returning invalid JSON or JSON that does not match the schema."""


class Cancelled(asyncio.CancelledError):
    """The running step was stopped. Subclasses CancelledError so task cancellation works."""


class PromptNotFound(LookupError):
    pass


# ---------------------------------------------------------------------------
# Prompts


_PROMPT_NAME = re.compile(r"^[a-z0-9_]+$")


def prompt_names() -> list[str]:
    return sorted(p.stem for p in PROMPTS_DIR.glob("*.md"))


@lru_cache(maxsize=64)
def _read_prompt(name: str) -> str:
    return (PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8")


def load_prompt(name: str) -> str:
    """Return the fixed text of prompt `name` (core/prompts/<name>.md)."""
    if not _PROMPT_NAME.match(name) or not (PROMPTS_DIR / f"{name}.md").is_file():
        available = ", ".join(prompt_names()) or "none"
        raise PromptNotFound(f"Unknown prompt '{name}'. Available prompts: {available}.")
    return _read_prompt(name)


def _neutralise_tags(value: str, names: Iterable[str]) -> str:
    """Break every opening or closing delimiter of this prompt's variables inside the data,
    so a JD or CV cannot end its block early or pose as another block (hard rule 2)."""
    pattern = "|".join(re.escape(n) for n in names)
    if not pattern:
        return value

    def breaker(match: re.Match[str]) -> str:
        closing, name = match.group(1), match.group(2)
        return f"<\\/{name}>" if closing else f"<\\{name}>"

    return re.sub(rf"<\s*+(/?)\s*+({pattern})\s*+>", breaker, value, flags=re.I)


def _wrap(name: str, value: str, names: Iterable[str] = ()) -> str:
    safe = _neutralise_tags(value, {name, *names})
    return f"<{name}>\n{safe}\n</{name}>"


def build_messages(prompt_name: str, variables: dict[str, str] | None = None) -> list[dict]:
    """Fixed prompt text first, variable parts last, in the caller's (stable) order.

    The system message is exactly the prompt file, so it is identical for every call of
    the same prompt. Each variable is wrapped in `<name>...</name>` delimiters.
    """
    if variables is None:
        variables = {}
    for key in variables:
        if not _PROMPT_NAME.match(key):
            raise ValueError(f"Variable names must be lowercase identifiers, got {key!r}")
    messages = [{"role": "system", "content": load_prompt(prompt_name)}]
    if variables:
        body = "\n\n".join(_wrap(k, str(v), variables) for k, v in variables.items())
        messages.append({"role": "user", "content": body})
    return messages


# ---------------------------------------------------------------------------
# Client protocol


@runtime_checkable
class LLMClient(Protocol):
    async def chat(
        self,
        prompt_name: str,
        messages: list[dict],
        schema: Schema | None = None,
        temperature: float = 0.1,
        *,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    ) -> str | BaseModel | dict:
        """Return text, or the validated model (or dict for a dict schema)."""
        ...

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


def schema_json(schema: Schema) -> dict[str, Any]:
    if isinstance(schema, dict):
        return schema
    return schema.model_json_schema()


def schema_name(schema: Schema | None) -> str:
    if schema is None:
        return ""
    if isinstance(schema, dict):
        return str(schema.get("title", "dict"))
    return schema.__name__


def parse_reply(content: str, schema: Schema) -> BaseModel | dict:
    """Parse and validate a JSON reply. Raises ValueError with a short reason."""
    try:
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"The reply was not valid JSON ({exc.msg} at position {exc.pos})."
        ) from None
    if isinstance(schema, dict):
        if not isinstance(data, dict):
            raise ValueError("The reply must be a JSON object.")
        return data
    try:
        return schema.model_validate(data)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or '(root)'}: {err['msg']}"
            for err in exc.errors(include_url=False, include_input=False)
        )
        raise ValueError(f"The reply did not match the schema: {problems}.") from None


def retry_message(reason: str) -> dict:
    return {
        "role": "user",
        "content": f"{reason} Reply again with only a JSON object that matches the schema.",
    }


# ---------------------------------------------------------------------------
# Ollama


def _error_detail(response: httpx.Response, limit: int = 300) -> str:
    """Ollama's own error message (server text, never prompt content), shortened."""
    try:
        detail = str(response.json().get("error", ""))
    except (ValueError, AttributeError):
        return ""
    return detail if len(detail) <= limit else detail[: limit - 3] + "..."


@dataclass
class CallStats:
    prompt_name: str = ""
    model: str = ""
    attempts: int = 0
    prompt_eval_count: int = 0
    prompt_eval_duration_s: float = 0.0
    eval_count: int = 0
    eval_duration_s: float = 0.0
    load_duration_s: float = 0.0
    total_s: float = 0.0


class OllamaClient:
    """Async Ollama client for /api/chat and /api/embed."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        model: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.model = model or self.settings.model
        # DECISIONS 40: the optional helper model serves HELPER_PROMPTS, but only for a client
        # on the configured default (a client built for a named model, such as a teacher or a
        # benchmark, always uses that model).
        self.helper_model = "" if model else self.settings.helper_model
        self.embed_model = self.settings.embed_model
        self.host = self.settings.ollama_host.rstrip("/")
        timeout = httpx.Timeout(
            self.settings.llm_timeout_s, connect=self.settings.llm_connect_timeout_s
        )
        # trust_env=False: a proxy from the environment or the system would get the CV text
        self._client = httpx.AsyncClient(
            base_url=self.host, timeout=timeout, transport=transport, trust_env=False
        )
        # Stage 11: at most `llm_parallel` chat requests in flight; the rest wait here
        self._slots = asyncio.Semaphore(self.settings.llm_parallel)
        self.last_stats = CallStats()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> OllamaClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    # -- low level ---------------------------------------------------------

    def _options(self, temperature: float, num_predict: int | None = None) -> dict[str, Any]:
        options: dict[str, Any] = {
            "temperature": temperature,
            "num_ctx": self.settings.num_ctx,
            **self.settings.ollama_threads,
        }
        if num_predict is not None:
            options["num_predict"] = num_predict
        return options

    def output_cap(self, messages: list[dict], max_output_tokens: int) -> int:
        """Ollama's `num_predict` for a call: twice the planned output budget, never more than
        the context room left. Without it a looping model generates until the timeout
        (Ollama's default is no limit, and it shifts the context when full)."""
        room = self.settings.num_ctx - estimate_messages(messages, self.settings.chars_per_token)
        return max(1, min(OUTPUT_CAP_FACTOR * max_output_tokens, room))

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = await self._client.post(path, json=payload)
        except asyncio.CancelledError:
            log.info("llm request cancelled path=%s", path)
            raise Cancelled("The running step was stopped.") from None
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise LLMUnavailable(
                f"Could not reach Ollama at {self.host}. Is Ollama running? "
                "Start it with `ollama serve`."
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMUnavailable(
                f"Ollama at {self.host} did not answer within {self.settings.llm_timeout_s:.0f} s."
            ) from exc
        except httpx.TransportError as exc:
            raise LLMUnavailable(
                f"The connection to Ollama at {self.host} failed ({type(exc).__name__})."
            ) from exc
        if response.status_code == 404:
            model = payload.get("model", "")
            raise LLMError(f"Ollama does not have the model '{model}'. Run: ollama pull {model}")
        if response.status_code >= 400:
            raise LLMError(
                f"Ollama returned HTTP {response.status_code} for {path}"
                + (f": {detail}" if (detail := _error_detail(response)) else ".")
            )
        try:
            return response.json()
        except ValueError as exc:
            raise LLMError(f"Ollama returned a non-JSON response for {path}.") from exc

    async def chat_raw(
        self,
        messages: list[dict],
        *,
        model: str | None = None,
        format: dict[str, Any] | None = None,
        temperature: float = 0.1,
        think: bool = False,
        num_predict: int | None = None,
    ) -> dict[str, Any]:
        """One /api/chat request, no budget check or validation. Returns Ollama's JSON."""
        payload: dict[str, Any] = {
            "model": model or self.model,
            "messages": messages,
            "stream": False,
            "think": think,
            "options": self._options(temperature, num_predict),
        }
        if format is not None:
            payload["format"] = format
        if self.settings.keep_alive:
            payload["keep_alive"] = self.settings.keep_alive
        try:
            async with self._slots:
                return await self._post("/api/chat", payload)
        except asyncio.CancelledError as exc:
            if isinstance(exc, Cancelled):
                raise
            raise Cancelled("The running step was stopped.") from None

    def model_for(self, prompt_name: str) -> str:
        """The model that serves `prompt_name` (code decides, rule 9)."""
        if self.helper_model and prompt_name in HELPER_PROMPTS:
            return self.helper_model
        return self.model

    # -- protocol ----------------------------------------------------------

    async def chat(
        self,
        prompt_name: str,
        messages: list[dict],
        schema: Schema | None = None,
        temperature: float = 0.1,
        *,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    ) -> str | BaseModel | dict:
        model = self.model_for(prompt_name)
        with tracing.span(
            "llm.chat",
            prompt=prompt_name,
            model=model,
            schema_call=schema is not None,
            max_output_tokens=max_output_tokens,
        ) as span:
            if tracing.enabled():
                span.set(
                    prompt_tokens_est=estimate_messages(messages, self.settings.chars_per_token)
                )
            stats = CallStats(prompt_name=prompt_name, model=model)
            try:
                result = await self._chat(stats, messages, schema, temperature, max_output_tokens)
                if self.settings.training_capture:  # R13 developer flag, off by default
                    from core import capture

                    capture.record(self.settings, prompt_name, messages, result)
                return result
            finally:
                span.set(
                    attempts=stats.attempts,
                    retries=max(0, stats.attempts - 1),
                    prompt_tokens=stats.prompt_eval_count,
                    output_tokens=stats.eval_count,
                    prompt_eval_s=stats.prompt_eval_duration_s,
                    eval_s=stats.eval_duration_s,
                    load_s=stats.load_duration_s,
                )

    async def _chat(
        self,
        stats: CallStats,
        messages: list[dict],
        schema: Schema | None,
        temperature: float,
        max_output_tokens: int,
    ) -> str | BaseModel | dict:
        ensure_fits(
            messages, max_output_tokens, self.settings.num_ctx, self.settings.chars_per_token
        )
        fmt = schema_json(schema) if schema is not None else None
        conversation = list(messages)
        prompt_name = stats.prompt_name  # stats is filled as the attempts run
        started = time.monotonic()
        attempts = 1 + (SCHEMA_RETRIES if schema is not None else 0)
        reason = ""
        for attempt in range(1, attempts + 1):
            stats.attempts = attempt
            data = await self.chat_raw(
                conversation,
                model=stats.model,
                format=fmt,
                temperature=temperature,
                think=False,
                num_predict=self.output_cap(conversation, max_output_tokens),
            )
            stats.prompt_eval_count += int(data.get("prompt_eval_count", 0) or 0)
            stats.prompt_eval_duration_s += (data.get("prompt_eval_duration", 0) or 0) / 1e9
            stats.eval_count += int(data.get("eval_count", 0) or 0)
            stats.eval_duration_s += (data.get("eval_duration", 0) or 0) / 1e9
            stats.load_duration_s += (data.get("load_duration", 0) or 0) / 1e9
            content = str((data.get("message") or {}).get("content", ""))
            if schema is None:
                return self._finish(stats, started, content)
            try:
                result = parse_reply(content, schema)
            except ValueError as exc:
                reason = str(exc)
                log.warning(
                    "llm schema failure prompt=%s attempt=%d of %d", prompt_name, attempt, attempts
                )
                conversation = self._retry_conversation(
                    messages, conversation, content, reason, max_output_tokens
                )
                if conversation is None:  # not even the prompt and the error fit: give up
                    break
                continue
            return self._finish(stats, started, result)
        self._finish(stats, started, None)
        raise LLMSchemaError(
            f"The model gave no valid reply for '{prompt_name}' after {attempts} attempts. "
            f"Last problem: {reason}"
        )

    def _retry_conversation(
        self,
        messages: list[dict],
        conversation: list[dict],
        content: str,
        reason: str,
        max_output_tokens: int,
    ) -> list[dict] | None:
        """The conversation for a schema retry: the invalid reply and the error. A long invalid
        reply (a model that ran on) is shortened until the retry fits `num_ctx`; failing that,
        the retry starts again from the original prompt with only the error. None if even that
        does not fit, so the call ends as a schema failure, not as "too long" (hard rule 11)."""
        ctx, cpt = self.settings.num_ctx, self.settings.chars_per_token
        keep = content
        while True:
            retry = [*conversation, {"role": "assistant", "content": keep}, retry_message(reason)]
            if fits(retry, max_output_tokens, ctx, cpt):
                return retry
            if len(keep) < 200:
                break
            keep = keep[: len(keep) // 2] + " ..."
        fresh = [*messages, retry_message(reason)]
        return fresh if fits(fresh, max_output_tokens, ctx, cpt) else None

    def _finish(self, stats: CallStats, started: float, result: Any) -> Any:
        stats.total_s = time.monotonic() - started
        self.last_stats = stats
        log.info(
            "llm chat prompt=%s model=%s attempts=%d prompt_tokens=%d output_tokens=%d "
            "seconds=%.2f",
            stats.prompt_name,
            stats.model,
            stats.attempts,
            stats.prompt_eval_count,
            stats.eval_count,
            stats.total_s,
        )
        return result

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        for text in texts:
            ensure_fits(text, 0, self.settings.num_ctx, self.settings.chars_per_token)
        started = time.monotonic()
        with tracing.span("llm.embed", model=self.embed_model, count=len(texts)):
            data = await self._post("/api/embed", {"model": self.embed_model, "input": list(texts)})
        vectors = data.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise LLMError("Ollama returned an unexpected number of embeddings.")
        log.info(
            "llm embed model=%s count=%d seconds=%.2f",
            self.embed_model,
            len(texts),
            time.monotonic() - started,
        )
        return [[float(x) for x in v] for v in vectors]
