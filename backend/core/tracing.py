"""Local tracing with OpenTelemetry (Stage 7, PLAN 12.1): per-step timings without content.

Developer mode only: on when `GROUNDCV_TRACE=1` (the CLI flag `--trace` sets it). When off,
`span()` is a no-op and the OpenTelemetry SDK is never imported.

Spans are written as JSON lines to the session folder (`sessions/<id>/trace.jsonl`), so they
are deleted with the session: after 24 hours of inactivity, when a new JD arrives, or when the
profile is deleted (hard rule 6). There is no network exporter and `OTEL_*` environment
variables are not read (hard rule 5).

Attributes come from a fixed allowlist. Values are numbers, booleans or short identifiers
(tool names, prompt names, model tags, status, exception class names). Anything else is
dropped and only its key is logged, so free text (CV or JD content) can never reach a trace.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import inspect
import json
import logging
import os
import re
import threading
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, TypeVar

log = logging.getLogger(__name__)
F = TypeVar("F", bound=Callable[..., Any])

TRACE_FILE = "trace.jsonl"
_TRUE = {"1", "true", "yes", "on"}

# Span names (fixed). Tool spans are "tool.<tool name>".
SPAN_NAMES = frozenset(
    {
        "turn",
        "route",
        "llm.chat",
        "llm.embed",
        "ingest",
        "extract",
        "jd.check",
        "jd.parse",
        "match",
        "retrieval.prepare",
        "retrieval.rank",
        "retrieval.rerank",
        "judge",
        "verify",
        "nli",
        "docx.write",
        "render",
        "agent.step",
        "other",
    }
)

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_MODEL = re.compile(r"^[a-z0-9][a-z0-9._:/-]{0,63}$")
_STATUS = frozenset({"ok", "error", "cancelled", "precondition"})

INT, FLOAT, BOOL, IDENT, MODEL, STATUS = "int", "float", "bool", "ident", "model", "status"

ALLOWED_ATTRS: dict[str, str] = {
    # identifiers
    "tool": IDENT,
    "prompt": IDENT,
    "schema": IDENT,
    "intent": IDENT,
    "action": IDENT,
    "error": IDENT,
    "method": IDENT,
    "model": MODEL,
    "status": STATUS,
    # counts
    "attempts": INT,
    "retries": INT,
    "prompt_tokens": INT,
    "prompt_tokens_est": INT,
    "output_tokens": INT,
    "max_output_tokens": INT,
    "count": INT,
    "chunks": INT,
    "intents": INT,
    "candidates": INT,
    "requirements": INT,
    "facts": INT,
    "regions": INT,
    "judged": INT,
    "judge_calls": INT,
    "ops": INT,
    "lines": INT,
    "pages": INT,
    "step": INT,
    # durations (seconds) and flags
    "prompt_eval_s": FLOAT,
    "eval_s": FLOAT,
    "load_s": FLOAT,
    "passed": BOOL,
    "schema_call": BOOL,
}

_target: contextvars.ContextVar[Path | None] = contextvars.ContextVar(
    "groundcv_trace_target", default=None
)
_lock = threading.Lock()
_tracer: Any = None


def enabled() -> bool:
    return os.environ.get("GROUNDCV_TRACE", "").strip().lower() in _TRUE


def default_target() -> Path:
    from core.config import get_settings

    return get_settings().home_dir / "sessions" / "default" / TRACE_FILE


def session_trace(home: Path, session_id: str = "default") -> Path:
    return Path(home) / "sessions" / session_id / TRACE_FILE


@contextlib.contextmanager
def bind(path: Path) -> Iterator[None]:
    """Spans that end inside this block are written to `path`."""
    token = _target.set(Path(path))
    try:
        yield
    finally:
        _target.reset(token)


def clean_value(key: str, value: Any) -> Any:
    """The value if the allowlist accepts it for this key, else None."""
    kind = ALLOWED_ATTRS.get(key)
    if kind is None or value is None:
        return None
    if kind == BOOL:
        return value if isinstance(value, bool) else None
    if isinstance(value, bool):
        return None
    if kind == INT:
        return int(value) if isinstance(value, int) else None
    if kind == FLOAT:
        return round(float(value), 4) if isinstance(value, (int, float)) else None
    if not isinstance(value, str):
        return None
    if kind == IDENT:
        return value if _IDENT.match(value) else None
    if kind == MODEL:
        return value if _MODEL.match(value) else None
    if kind == STATUS:
        return value if value in _STATUS else None
    return None  # pragma: no cover


def clean_name(name: str) -> str:
    if name in SPAN_NAMES:
        return name
    if name.startswith("tool.") and _IDENT.match(name[5:]):
        return name
    log.warning("trace span name not allowed; recorded as other")
    return "other"


class _Noop:
    status: str | None = None

    def set(self, **attrs: Any) -> None:
        return None


NOOP = _Noop()


class SpanHandle:
    def __init__(self, span: Any) -> None:
        self._span = span
        self.status: str | None = None

    def set(self, **attrs: Any) -> None:
        for key, value in attrs.items():
            clean = clean_value(key, value)
            if clean is None:
                if value is not None:
                    log.warning("trace attribute dropped key=%s", key)
                continue
            if key == "status":
                self.status = clean
            self._span.set_attribute(key, clean)


def _get_tracer() -> Any:
    """Build the private tracer provider once. Every SDK setting is passed explicitly so
    no OTEL_* environment variable is read (sampler, resource, limits, exporter)."""
    global _tracer
    with _lock:
        if _tracer is None:
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import SpanLimits, TracerProvider
            from opentelemetry.sdk.trace.export import SimpleSpanProcessor
            from opentelemetry.sdk.trace.id_generator import RandomIdGenerator
            from opentelemetry.sdk.trace.sampling import ALWAYS_ON

            provider = TracerProvider(
                sampler=ALWAYS_ON,
                resource=Resource({}),
                span_limits=SpanLimits(
                    max_attributes=64,
                    max_events=0,
                    max_links=0,
                    max_span_attributes=64,
                    max_event_attributes=0,
                    max_link_attributes=0,
                    max_attribute_length=64,
                    max_span_attribute_length=64,
                ),
                id_generator=RandomIdGenerator(),
                shutdown_on_exit=False,
            )
            provider.add_span_processor(SimpleSpanProcessor(_exporter()))
            _tracer = provider.get_tracer("groundcv")
        return _tracer


def _exporter() -> Any:
    from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

    class JsonlExporter(SpanExporter):
        """Keeps the finished spans of a trace in memory and appends them to the bound trace
        file when the trace's root span (a turn, or a top-level step) ends. Writing per root
        means a new JD, which deletes the previous job's files part-way through a turn, never
        drops the spans of the turn that brought it. Runs synchronously inside `span.end()`,
        so the caller's context variable is visible."""

        def __init__(self) -> None:
            self._pending: dict[int, list[dict[str, Any]]] = {}

        def export(self, spans: Sequence[Any]) -> Any:
            ready: list[dict[str, Any]] = []
            with _lock:
                for span in spans:
                    trace_id = span.context.trace_id
                    self._pending.setdefault(trace_id, []).append(_record(span))
                    if span.parent is None:
                        ready.extend(self._pending.pop(trace_id))
            if not ready:
                return SpanExportResult.SUCCESS
            target = _target.get() or default_target()
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                with _lock, target.open("a", encoding="utf-8") as handle:
                    for record in ready:
                        handle.write(json.dumps(record, sort_keys=True) + "\n")
            except OSError as exc:
                log.warning("trace write failed kind=%s", type(exc).__name__)
                return SpanExportResult.FAILURE
            return SpanExportResult.SUCCESS

        def shutdown(self) -> None:
            return None

    return JsonlExporter()


def _record(span: Any) -> dict[str, Any]:
    start, end = span.start_time or 0, span.end_time or 0
    attrs = {k: v for k, v in (span.attributes or {}).items() if clean_value(k, v) is not None}
    return {
        "name": clean_name(span.name),
        "trace_id": f"{span.context.trace_id:032x}",
        "span_id": f"{span.context.span_id:016x}",
        "parent_id": f"{span.parent.span_id:016x}" if span.parent is not None else None,
        "start": round(start / 1e9, 6),
        "seconds": round(max(0, end - start) / 1e9, 6),
        "attrs": attrs,
    }


@contextlib.contextmanager
def span(name: str, **attrs: Any) -> Iterator[SpanHandle | _Noop]:
    """A timed span. Status is set to ok, cancelled or error (exception class name only;
    exception messages are never recorded because they may hold CV text)."""
    if not enabled():
        yield NOOP
        return
    tracer = _get_tracer()
    with tracer.start_as_current_span(
        clean_name(name), record_exception=False, set_status_on_exception=False
    ) as raw:
        handle = SpanHandle(raw)
        handle.set(**attrs)
        try:
            yield handle
        except BaseException as exc:
            if handle.status is None:
                import asyncio

                cancelled = isinstance(exc, asyncio.CancelledError)
                handle.set(status="cancelled" if cancelled else "error")
                if not cancelled:
                    handle.set(error=type(exc).__name__)
            raise
        if handle.status is None:
            handle.set(status="ok")


def traced(name: str) -> Callable[[F], F]:
    """Decorator: run the whole function (sync or async) inside `span(name)`."""

    def wrap(func: F) -> F:
        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def run_async(*args: Any, **kwargs: Any) -> Any:
                if not enabled():
                    return await func(*args, **kwargs)
                with span(name):
                    return await func(*args, **kwargs)

            return run_async  # type: ignore[return-value]

        @functools.wraps(func)
        def run(*args: Any, **kwargs: Any) -> Any:
            if not enabled():
                return func(*args, **kwargs)
            with span(name):
                return func(*args, **kwargs)

        return run  # type: ignore[return-value]

    return wrap


# ---------------------------------------------------------------------------
# Report


def read_trace(path: Path) -> list[dict[str, Any]]:
    spans = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            spans.append(json.loads(line))
    return spans


def _pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return ordered[index]


def summarise(spans: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Per step: count, total, median, p95 seconds. Per prompt: calls and tokens."""
    import statistics

    steps: dict[str, list[float]] = {}
    prompts: dict[str, dict[str, float]] = {}
    for item in spans:
        name = clean_name(str(item.get("name", "other")))
        steps.setdefault(name, []).append(float(item.get("seconds", 0.0)))
        attrs = item.get("attrs", {})
        if name == "llm.chat":
            prompt = clean_value("prompt", attrs.get("prompt")) or "unknown"
            row = prompts.setdefault(
                prompt,
                {"calls": 0, "prompt_tokens": 0, "output_tokens": 0, "seconds": 0.0},
            )
            row["calls"] += 1
            tokens = attrs.get("prompt_tokens") or attrs.get("prompt_tokens_est", 0)
            row["prompt_tokens"] += int(tokens)
            row["output_tokens"] += int(attrs.get("output_tokens", 0))
            row["seconds"] += float(item.get("seconds", 0.0))
    return {
        "steps": {
            name: {
                "count": len(values),
                "total": sum(values),
                "median": statistics.median(values),
                "p95": _pct(values, 0.95),
            }
            for name, values in sorted(steps.items())
        },
        "prompts": dict(sorted(prompts.items())),
    }


def render_report(summary: dict[str, Any]) -> str:
    lines = [f"{'step':<22}{'count':>7}{'total s':>10}{'median s':>10}{'p95 s':>9}"]
    for name, row in summary["steps"].items():
        lines.append(
            f"{name:<22}{row['count']:>7}{row['total']:>10.2f}"
            f"{row['median']:>10.3f}{row['p95']:>9.3f}"
        )
    if summary["prompts"]:
        lines.append("")
        lines.append(f"{'prompt':<26}{'calls':>6}{'prompt tok':>12}{'output tok':>12}{'s':>9}")
        for name, row in summary["prompts"].items():
            lines.append(
                f"{name:<26}{row['calls']:>6}{row['prompt_tokens']:>12}"
                f"{row['output_tokens']:>12}{row['seconds']:>9.2f}"
            )
    return "\n".join(lines)
