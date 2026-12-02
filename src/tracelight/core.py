"""Recording: runs, spans and events, written to an append-only JSONL file.

One run is one file, ``<dir>/<run_id>/events.jsonl``. Every line is one event:

    run_start   name, meta, stages, lanes, lane_labels
    run_update  stages, lanes, lane_labels, meta   (declared after the start)
    span_start  id, parent, name, kind, lane, stage, input, attrs
    span_update id, attrs
    span_event  id, msg, attrs               (a log line inside a span)
    span_end    id, status, output, error, attrs, duration
    run_end     status, attrs

Rules:
- Recording must never break the workflow. Every write swallows its own errors,
  and with no active run every call is a cheap no-op.
- Nothing is buffered: the monitor (another process) reads the file as it grows.
- ``lane`` and ``stage`` are optional layout hints. A lane is "what is being
  processed" (a document, a user request, a variant); a stage is "which step of
  the workflow" (planner, search, critic). Spans that have both are drawn as a
  grid; every span appears on the timeline.
"""

from __future__ import annotations

import contextvars
import functools
import inspect
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, TypeVar

F = TypeVar("F", bound=Callable[..., Any])

STATUSES = ("running", "ok", "warn", "error", "skipped")
MAX_TEXT = 60_000  # characters kept per string value; prompts beyond this are truncated

_run_var: contextvars.ContextVar[Run | None] = contextvars.ContextVar("tracelight_run", default=None)
_span_var: contextvars.ContextVar[Span | None] = contextvars.ContextVar("tracelight_span", default=None)
_active: list[Run] = []
_active_lock = threading.Lock()
_MISSING = object()


def default_dir() -> Path:
    return Path(os.environ.get("TRACELIGHT_DIR", "runs"))


def enabled() -> bool:
    return os.environ.get("TRACELIGHT_DISABLE", "").strip().lower() not in ("1", "true", "yes")


def jsonable(value: Any, limit: int = MAX_TEXT, _depth: int = 0) -> Any:
    """Turn anything into JSON-safe data, truncating long strings."""
    if _depth > 12:
        return "…"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + f"… [{len(value) - limit} more characters]"
    if isinstance(value, dict):
        return {str(k): jsonable(v, limit, _depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [jsonable(v, limit, _depth + 1) for v in value]
    dump = getattr(value, "model_dump", None)  # pydantic
    if callable(dump):
        try:
            return jsonable(dump(mode="json"), limit, _depth + 1)
        except Exception:
            pass
    return jsonable(str(value), limit, _depth + 1)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "run"


class Run:
    """One execution of a workflow. Use as a context manager, or call ``end()``."""

    def __init__(
        self,
        name: str,
        *,
        dir: str | Path | None = None,
        meta: dict[str, Any] | None = None,
        stages: list[str] | None = None,
        lanes: list[str] | None = None,
        lane_labels: dict[str, str] | None = None,
        run_id: str | None = None,
    ) -> None:
        self.name = name
        self.id = run_id or f"{time.strftime('%Y%m%d-%H%M%S')}-{_slug(name)}-{uuid.uuid4().hex[:4]}"
        self.dir = Path(dir) if dir is not None else default_dir()
        self.path = self.dir / self.id / "events.jsonl"
        self.started = time.time()
        self.ended = False
        self._lock = threading.Lock()
        self._token: contextvars.Token | None = None
        self._errors = 0
        self._spans_failed = 0
        self.span_count = 0
        with _active_lock:
            _active.append(self)
        self._write("run_start", name=name, meta=meta or {}, stages=list(stages or []), lanes=list(lanes or []),
                    lane_labels=lane_labels or {}, pid=os.getpid())

    # -- writing -----------------------------------------------------------------
    def _write(self, ev: str, **data: Any) -> None:
        try:
            line = json.dumps(jsonable({"ev": ev, "t": time.time(), **data}), ensure_ascii=False)
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
        except Exception:
            self._errors += 1  # observability must not break the workflow

    # -- API -----------------------------------------------------------------------
    def declare(
        self,
        *,
        stages: list[str] | None = None,
        lanes: list[str] | None = None,
        lane_labels: dict[str, str] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        """Announce columns and rows up front (queued work shows before it starts), name
        rows (``lane_labels={"rs334": "HBB E7V"}``) or add run metadata learned later."""
        self._write("run_update", stages=list(stages or []), lanes=list(lanes or []),
                    lane_labels=lane_labels or {}, **({"meta": meta} if meta else {}))

    def span(self, name: str, **kw: Any) -> Span:
        parent = kw.pop("parent", _MISSING)
        if parent is _MISSING:
            cur = _span_var.get()
            parent = cur if isinstance(cur, Span) and cur.run is self else None
        return Span(self, name, parent=parent, **kw)

    def event(self, msg: str, **attrs: Any) -> None:
        self._write("span_event", id=None, msg=msg, attrs=attrs)

    def end(self, status: str | None = None, **attrs: Any) -> None:
        if self.ended:
            return
        self.ended = True
        with _active_lock:
            if self in _active:
                _active.remove(self)
        if self._token is not None:
            try:
                _run_var.reset(self._token)
            except ValueError:
                pass  # ended from another context
            self._token = None
        self._write("run_end", status=status or ("warn" if self._spans_failed else "ok"),
                    attrs=attrs, duration=time.time() - self.started)

    def activate(self) -> Run:
        """Make this the current run for the calling context (``with`` does this)."""
        self._token = _run_var.set(self)
        return self

    def __enter__(self) -> Run:
        return self.activate()

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.end("error" if exc else None, **({"error": f"{exc_type.__name__}: {exc}"} if exc else {}))
        return False


class Span:
    """One step: an agent turn, a tool call, an LLM call, a fetch. Context manager or ``end()``."""

    def __init__(
        self,
        run: Run,
        name: str,
        *,
        kind: str = "step",
        lane: str | None = None,
        stage: str | None = None,
        parent: Span | None = None,
        input: Any = None,
        attrs: dict[str, Any] | None = None,
    ) -> None:
        self.run = run
        self.id = uuid.uuid4().hex[:12]
        self.name = name
        self.kind = kind
        self.parent = parent if isinstance(parent, Span) else None
        self.lane = lane if lane is not None else (self.parent.lane if self.parent else None)
        self.stage = stage
        self.attrs: dict[str, Any] = dict(attrs or {})
        self.started = time.time()
        self.ended = False
        self._status: str | None = None
        self._output: Any = _MISSING
        self._token: contextvars.Token | None = None
        run.span_count += 1
        run._write(
            "span_start", id=self.id, parent=self.parent.id if self.parent else None, name=name, kind=kind,
            lane=self.lane, stage=stage, input=input, attrs=self.attrs,
        )

    def set(self, **attrs: Any) -> Span:
        """Attach or update attributes (shown in the detail panel; ``badge`` is shown in the grid cell)."""
        self.attrs.update(attrs)
        self.run._write("span_update", id=self.id, attrs=attrs)
        return self

    def event(self, msg: str, **attrs: Any) -> Span:
        """A log line inside this span (a retry, a cache hit, a decision)."""
        self.run._write("span_event", id=self.id, msg=msg, attrs=attrs)
        return self

    def output(self, value: Any) -> Span:
        self._output = value
        return self

    def status(self, status: str) -> Span:
        """Set the final status now; ``end()`` without a status keeps it."""
        if status in STATUSES:
            self._status = status
        return self

    def warn(self, msg: str | None = None) -> Span:
        if msg:
            self.event(msg, level="warn")
        return self.status("warn")

    def skip(self, reason: str | None = None) -> Span:
        if reason:
            self.set(reason=reason)
        return self.status("skipped")

    def span(self, name: str, **kw: Any) -> Span:
        """A child span, explicitly parented (useful across threads and callbacks)."""
        return Span(self.run, name, parent=self, **kw)

    def end(self, status: str | None = None, *, output: Any = _MISSING, error: Any = None, **attrs: Any) -> None:
        if self.ended:
            return
        self.ended = True
        if output is not _MISSING:
            self._output = output
        if attrs:
            self.attrs.update(attrs)
        final = status or ("error" if error else self._status) or "ok"
        if final == "error":
            self.run._spans_failed += 1
        self.run._write(
            "span_end", id=self.id, status=final, error=str(error) if error else None, attrs=attrs,
            output=None if self._output is _MISSING else self._output, duration=time.time() - self.started,
        )

    def __enter__(self) -> Span:
        self._token = _span_var.set(self)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if self._token is not None:
            try:
                _span_var.reset(self._token)
            except ValueError:
                pass
        self.end(error=f"{exc_type.__name__}: {exc}" if exc else None)
        return False


class _NullSpan:
    """Returned when nothing is being recorded. Accepts every call and does nothing."""

    id = None
    lane = None
    stage = None
    ended = True
    attrs: dict[str, Any] = {}

    def __getattr__(self, _name: str) -> Callable[..., _NullSpan]:
        return lambda *a, **k: self

    def __enter__(self) -> _NullSpan:
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False

    def __bool__(self) -> bool:
        return False


NULL_SPAN = _NullSpan()


# -- module-level API -------------------------------------------------------------------

def start_run(name: str, **kw: Any) -> Run:
    """Start a run and make it current for this context. Pair with ``run.end()``."""
    return Run(name, **kw).activate()


def run(name: str, **kw: Any) -> Run:
    """``with tracelight.run("my workflow"):`` records everything inside it."""
    return Run(name, **kw)


def current_run() -> Run | None:
    r = _run_var.get()
    if r is not None and not r.ended:
        return r
    # Threads started without the caller's context: fall back to the only active
    # run. With several runs active in one process, use bind() instead.
    with _active_lock:
        return _active[0] if len(_active) == 1 else None


def current_span() -> Span | None:
    s = _span_var.get()
    return s if isinstance(s, Span) and not s.ended else None


def span(name: str, **kw: Any) -> Span | _NullSpan:
    """A step in the current run; a no-op object when no run is active."""
    r = kw.pop("run", None) or current_run()
    if r is None or not enabled():
        return NULL_SPAN
    return r.span(name, **kw)


start_span = span  # same object; the name reads better when you call .end() yourself


def event(msg: str, **attrs: Any) -> None:
    """Log a line on the current span (or on the run if no span is open)."""
    s = current_span()
    if s is not None:
        s.event(msg, **attrs)
        return
    r = current_run()
    if r is not None and enabled():
        r.event(msg, **attrs)


def bind(fn: F) -> F:
    """Carry the current run and span into another thread: ``pool.submit(bind(work), x)``."""
    ctx = contextvars.copy_context()

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        return ctx.copy().run(fn, *args, **kwargs)

    return wrapper  # type: ignore[return-value]


def trace(
    name: str | Callable[..., Any] | None = None,
    *,
    kind: str = "step",
    stage: str | None = None,
    lane: str | None = None,
    capture_args: bool = False,
    capture_result: bool = False,
) -> Any:
    """Decorator: record each call of a function as a span. Works on sync and async functions.

    @trace                          -> span named after the function
    @trace("planner", kind="agent", stage="plan", capture_result=True)
    """

    def deco(fn: F) -> F:
        label = name if isinstance(name, str) else fn.__qualname__

        def _input(args: tuple, kwargs: dict) -> Any:
            if not capture_args:
                return None
            try:
                bound = inspect.signature(fn).bind_partial(*args, **kwargs)
                return {k: v for k, v in bound.arguments.items() if k not in ("self", "cls")}
            except (TypeError, ValueError):
                return {"args": args, "kwargs": kwargs}

        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def awrapper(*args: Any, **kwargs: Any) -> Any:
                with span(label, kind=kind, stage=stage, lane=lane, input=_input(args, kwargs)) as s:
                    out = await fn(*args, **kwargs)
                    if capture_result:
                        s.output(out)
                    return out

            return awrapper  # type: ignore[return-value]

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            with span(label, kind=kind, stage=stage, lane=lane, input=_input(args, kwargs)) as s:
                out = fn(*args, **kwargs)
                if capture_result:
                    s.output(out)
                return out

        return wrapper  # type: ignore[return-value]

    if callable(name) and not isinstance(name, str):
        fn, name = name, None
        return deco(fn)
    return deco
