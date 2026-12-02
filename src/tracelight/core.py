"""Recording: a run is one append-only file of flat events, ``<dir>/<run_id>/live.jsonl``.

The event model is the upmc Node Monitor's, generalised. Every step of the
workflow is a **node**; a node belongs to an **agent** (a group of steps) and,
optionally, to an **item** (the thing being worked on: an idea, a ticket, a
variant). Items get their own workflow card in the monitor; nodes without an
item go to the shared (before) or final (after) section.

Events written (every record has ``event`` and ``time``; node events have ``id``):

    run        name, meta, steps, items, labels      once, first line
    items      items, labels, steps                   declare / name items later
    start      id, node, agent, item, model, messages, inputs
    inputs     id, inputs
    request    id, model, messages, response_format   an exact model request
    delta      id, channel ("output" | "reasoning"), text   streamed tokens
    response   id, finish_reason, usage
    log        id, msg, level, attrs                   a line inside a node (or the run)
    say        id, who, text                           narration: the node explains itself
    end        id, status, detail, result, output, attrs, skipped
    error      id, error
    run_end    status

Files written by the upmc project (``hid`` instead of ``item``, no ``run``
line) are read by the same monitor.

Rules: recording never raises into the workflow, nothing is buffered, and
with no active run every call is a no-op.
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
from typing import Any, Callable, Iterable, TypeVar

F = TypeVar("F", bound=Callable[..., Any])

FILE_NAME = "live.jsonl"
STATUSES = ("running", "done", "warn", "failed", "skipped")
MAX_TEXT = 60_000

_run_var: contextvars.ContextVar[Run | None] = contextvars.ContextVar("tracelight_run", default=None)
_node_var: contextvars.ContextVar[Node | None] = contextvars.ContextVar("tracelight_node", default=None)
_active: list[Run] = []
_active_lock = threading.Lock()
_MISSING = object()


def default_dir() -> Path:
    return Path(os.environ.get("TRACELIGHT_DIR", "runs"))


def enabled() -> bool:
    return os.environ.get("TRACELIGHT_DISABLE", "").strip().lower() not in ("1", "true", "yes")


def jsonable(value: Any, limit: int = MAX_TEXT, _depth: int = 0) -> Any:
    """JSON-safe copy of anything; long strings truncated."""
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
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        try:
            return jsonable(dump(mode="json"), limit, _depth + 1)
        except Exception:
            pass
    return jsonable(str(value), limit, _depth + 1)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "run"


class Run:
    """One execution. Use as a context manager, or ``start_run(...)`` + ``run.end()``."""

    def __init__(
        self,
        name: str,
        *,
        dir: str | Path | None = None,
        run_id: str | None = None,
        steps: Iterable[str] | None = None,
        items: Iterable[str] | None = None,
        labels: dict[str, str] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.id = run_id or f"{time.strftime('%Y%m%d-%H%M%S')}-{_slug(name)}-{uuid.uuid4().hex[:4]}"
        self.dir = Path(dir) if dir is not None else default_dir()
        self.path = self.dir / self.id / FILE_NAME
        self.started = time.time()
        self.ended = False
        self.node_count = 0
        self.failed = 0
        self._errors = 0
        self._lock = threading.Lock()
        self._token: contextvars.Token | None = None
        with _active_lock:
            _active.append(self)
        self.write("run", name=name, meta=meta or {}, steps=list(steps or []), items=list(items or []),
                   labels=labels or {}, pid=os.getpid())

    def write(self, event: str, **data: Any) -> None:
        """Append one raw event. Never raises."""
        try:
            line = json.dumps(jsonable({"event": event, "time": time.time(), **data}), ensure_ascii=False)
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
        except Exception:
            self._errors += 1

    def items(self, items: Iterable[str] = (), labels: dict[str, str] | None = None,
              steps: Iterable[str] | None = None) -> None:
        """Declare items (their cards appear, queued, before work starts), name them, or add step names."""
        self.write("items", items=list(items), labels=labels or {}, steps=list(steps or []))

    def label(self, item: str, text: str) -> None:
        self.items(labels={item: text})

    def node(self, node: str, **kw: Any) -> Node:
        return Node(self, node, **kw)

    def log(self, msg: str, level: str | None = None, **attrs: Any) -> None:
        self.write("log", id=None, msg=msg, level=level, attrs=attrs)

    def end(self, status: str | None = None) -> None:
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
                pass
            self._token = None
        self.write("run_end", status=status or ("warn" if self.failed else "done"),
                   duration=time.time() - self.started)

    def activate(self) -> Run:
        self._token = _run_var.set(self)
        return self

    def __enter__(self) -> Run:
        return self.activate()

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.end("failed" if exc else None)
        return False


class Node:
    """One step. Context manager (ends on exit; an exception records ``error``) or call ``end()``."""

    def __init__(
        self,
        run: Run,
        node: str,
        *,
        agent: str | None = None,
        item: str | None = None,
        model: str | None = None,
        messages: list[dict] | None = None,
        inputs: Any = None,
    ) -> None:
        self.run = run
        self.id = uuid.uuid4().hex[:12]
        self.node = node
        self.agent = agent
        self.item = item
        self.model = model
        self.started = time.time()
        self.ended = False
        self.attrs: dict[str, Any] = {}
        self._status: str | None = None
        self._output: Any = _MISSING
        self._token: contextvars.Token | None = None
        run.node_count += 1
        self._send("start", node=node, agent=agent, item=item, model=model, messages=messages or [],
                   **({"inputs": inputs} if inputs is not None else {}))

    def _send(self, event: str, **data: Any) -> Node:
        # Every event repeats the node's identity, as the upmc observer did, so any
        # line can be understood on its own.
        ident = {"node": self.node, "agent": self.agent, "item": self.item}
        self.run.write(event, id=self.id, **{**ident, **data})
        return self

    # -- the upmc observer's events ------------------------------------------------------
    def messages(self, messages: list[dict]) -> Node:
        """The prompt this step sends (shown as System / User prompt sections)."""
        return self._send("messages", messages=messages)

    def inputs(self, inputs: Any) -> Node:
        return self._send("inputs", inputs=inputs)

    def request(self, messages: list[dict], *, model: str | None = None, response_format: Any = None,
                **params: Any) -> Node:
        """An exact model request. Several per node are fine (retries); each is listed."""
        if model:
            self.model = model
        return self._send("request", model=model or self.model, messages=messages,
                          response_format=response_format, params=params)

    def delta(self, text: str, channel: str = "output") -> Node:
        """Streamed text; ``channel`` is ``output`` or ``reasoning``."""
        if text:
            self._send("delta", channel=channel, text=text)
        return self

    def response(self, finish_reason: str | None = None, usage: dict | None = None, **extra: Any) -> Node:
        return self._send("response", finish_reason=finish_reason, usage=usage, **extra)

    def say(self, text: str, who: str | None = None) -> Node:
        """Narration: a plain-language sentence about what this step did."""
        return self._send("say", who=who or self.node, text=text)

    # -- additions ------------------------------------------------------------------------
    def log(self, msg: str, level: str | None = None, **attrs: Any) -> Node:
        """A log line inside the step: a cache hit, a retry, a decision."""
        return self._send("log", msg=msg, level=level, attrs=attrs)

    def set(self, **attrs: Any) -> Node:
        """Attributes, shown as a table on the step card; ``badge`` is the grid cell text."""
        self.attrs.update(attrs)
        return self

    def output(self, value: Any) -> Node:
        self._output = value
        return self

    def status(self, status: str) -> Node:
        if status in STATUSES:
            self._status = status
        return self

    def warn(self, msg: str | None = None) -> Node:
        if msg:
            self.log(msg, level="warn")
        return self.status("warn")

    def skip(self, reason: str | None = None) -> Node:
        if reason:
            self.set(reason=reason)
        return self.status("skipped")

    def end(
        self,
        detail: str | None = None,
        result: Any = None,
        *,
        status: str | None = None,
        output: Any = _MISSING,
        badge: str | None = None,
        error: str | None = None,
        fixture: str | None = None,
        **attrs: Any,
    ) -> None:
        """Finish the step. ``detail`` is the one-line summary on the card; ``result`` the
        structured result (shown as a readable tree); ``output`` the model's answer."""
        if self.ended:
            return
        self.ended = True
        self.attrs.update(attrs)
        if badge is not None:
            self.attrs["badge"] = badge
        if output is not _MISSING:
            self._output = output
        duration = time.time() - self.started
        if error:
            self.run.failed += 1
            self._send("error", error=str(error), detail=detail, attrs=self.attrs, duration=duration)
            return
        final = status or self._status or "done"
        if final == "failed":
            self.run.failed += 1
        self._send("end", status=final, skipped=final == "skipped", detail=detail, result=result,
                   output=None if self._output is _MISSING else self._output, attrs=self.attrs,
                   duration=duration, **({"fixture": fixture} if fixture else {}))

    def fail(self, error: str, detail: str | None = None) -> None:
        self.end(detail, error=error)

    def child(self, node: str, **kw: Any) -> Node:
        """A further step for the same agent and item (handy across threads)."""
        kw.setdefault("agent", self.agent)
        kw.setdefault("item", self.item)
        return Node(self.run, node, **kw)

    def __enter__(self) -> Node:
        self._token = _node_var.set(self)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if self._token is not None:
            try:
                _node_var.reset(self._token)
            except ValueError:
                pass
        self.end(error=f"{exc_type.__name__}: {exc}" if exc else None)
        return False


class _NullNode:
    """Returned when nothing is being recorded: accepts every call, does nothing."""

    id = None
    node = agent = item = model = None
    ended = True
    attrs: dict[str, Any] = {}

    def __getattr__(self, _name: str) -> Callable[..., _NullNode]:
        return lambda *a, **k: self

    def __enter__(self) -> _NullNode:
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False

    def __bool__(self) -> bool:
        return False


NULL = _NullNode()


# -- module-level API -------------------------------------------------------------------------

def run(name: str, **kw: Any) -> Run:
    """``with tracelight.run("my workflow"):`` records everything inside."""
    return Run(name, **kw)


def start_run(name: str, **kw: Any) -> Run:
    return Run(name, **kw).activate()


def current_run() -> Run | None:
    r = _run_var.get()
    if r is not None and not r.ended:
        return r
    with _active_lock:  # threads without the caller's context: the only active run, if exactly one
        return _active[0] if len(_active) == 1 else None


def current_node() -> Node | None:
    n = _node_var.get()
    return n if isinstance(n, Node) and not n.ended else None


def node(name: str, **kw: Any) -> Node | _NullNode:
    """A step in the current run; a no-op object when no run is active.

    Without ``agent``/``item``, a node inherits them from the node it is nested in."""
    r = kw.pop("run", None) or current_run()
    if r is None or not enabled():
        return NULL
    parent = current_node()
    if parent is not None and parent.run is r:
        if kw.get("agent") is None:
            kw["agent"] = parent.agent
        if kw.get("item") is None:
            kw["item"] = parent.item
    return r.node(name, **kw)


def log(msg: str, level: str | None = None, **attrs: Any) -> None:
    """Log a line on the current node (or on the run if no node is open)."""
    n = current_node()
    if n is not None:
        n.log(msg, level, **attrs)
        return
    r = current_run()
    if r is not None and enabled():
        r.log(msg, level, **attrs)


def bind(fn: F) -> F:
    """Carry the current run and node into another thread: ``pool.submit(bind(work), x)``."""
    ctx = contextvars.copy_context()

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        return ctx.copy().run(fn, *args, **kwargs)

    return wrapper  # type: ignore[return-value]


def step(
    name: str | Callable[..., Any] | None = None,
    *,
    agent: str | None = None,
    item: str | Callable[..., str] | None = None,
    capture_args: bool = False,
    capture_result: bool = False,
) -> Any:
    """Decorator: record each call as a node. ``item`` may be a function of the call's arguments.

    @step                                          -> node named after the function
    @step("profile_llm", agent="profile", item=lambda state: state["current"], capture_result=True)
    """

    def deco(fn: F) -> F:
        label = name if isinstance(name, str) else fn.__name__
        sig = inspect.signature(fn)

        def _args(args: tuple, kwargs: dict) -> dict[str, Any]:
            try:
                bound = sig.bind_partial(*args, **kwargs)
                return {k: v for k, v in bound.arguments.items() if k not in ("self", "cls")}
            except (TypeError, ValueError):
                return {"args": args, "kwargs": kwargs}

        def _open(args: tuple, kwargs: dict) -> Any:
            it = item(*args, **kwargs) if callable(item) else item
            return node(label, agent=agent, item=it, inputs=_args(args, kwargs) if capture_args else None)

        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def awrapper(*args: Any, **kwargs: Any) -> Any:
                with _open(args, kwargs) as n:
                    out = await fn(*args, **kwargs)
                    if capture_result:
                        n.end(result=out)
                    return out

            return awrapper  # type: ignore[return-value]

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            with _open(args, kwargs) as n:
                out = fn(*args, **kwargs)
                if capture_result:
                    n.end(result=out)
                return out

        return wrapper  # type: ignore[return-value]

    if callable(name) and not isinstance(name, str):
        fn, name = name, None
        return deco(fn)
    return deco


def observer(run_id: str | dict, node: str, agent: str | None = None, hid: str | None = None,
             model: str | None = None, *, dir: str | Path | None = None) -> Callable[..., None]:
    """Drop-in for the upmc project's ``live.observer(state, node, agent, hid, model)``.

    Returns ``send(event, data=None)``; events go to ``<dir>/<run_id>/live.jsonl``."""
    rid = str(run_id["run_id"] if isinstance(run_id, dict) else run_id)
    path = (Path(dir) if dir else default_dir()) / rid / FILE_NAME
    ident = {"id": uuid.uuid4().hex, "node": node, "agent": agent, "item": hid, "model": model}
    lock = threading.Lock()

    def send(event: str, data: dict | None = None) -> None:
        if not re.fullmatch(r"[\w.-]+", rid) or not enabled():
            return
        try:
            line = json.dumps(jsonable({"event": event, "time": time.time(), **ident, **(data or {})}))
            with lock:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
        except Exception:
            pass

    return send
