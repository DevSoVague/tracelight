"""LangChain / LangGraph callback handler.

    from tracelight.integrations.langchain import TracelightHandler
    agent.invoke(inputs, config={"callbacks": [TracelightHandler()]})

Chains and graph nodes become ``chain`` spans, tools become ``tool`` spans and
model calls become ``llm`` spans, nested exactly as LangChain nests them. If no
run is active, the handler starts one on the first callback and ends it when
the outermost chain finishes.

Layout: the stage of a span is the tool name, the LangGraph node name
(``metadata["langgraph_node"]``) or ``llm``. The lane is taken from
``metadata[lane_key]`` when present (default key ``"lane"``), so callers can
pass ``config={"metadata": {"lane": "ticket-42"}}`` to get one row per item.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID

try:
    from langchain_core.callbacks import BaseCallbackHandler
except ImportError as exc:  # pragma: no cover
    raise ImportError("TracelightHandler needs langchain-core: pip install 'tracelight[langchain]'") from exc

from ..core import Run, Span, current_run, enabled


def _messages(batch: Any) -> Any:
    try:
        return [[{"role": getattr(m, "type", "?"), "content": m.content} for m in msgs] for msgs in batch]
    except (AttributeError, TypeError):
        return batch


class TracelightHandler(BaseCallbackHandler):
    """Records LangChain callbacks as tracelight spans. Thread-safe enough for LangGraph's executors."""

    raise_error = False  # a monitoring failure must never stop the agent

    def __init__(self, run_name: str = "langchain run", *, lane_key: str = "lane", lane: str | None = None,
                 skip_internal: bool = True) -> None:
        self.run_name = run_name
        self.lane_key = lane_key
        self.lane = lane
        self.skip_internal = skip_internal
        self._spans: dict[UUID, Span] = {}
        self._own_run: Run | None = None
        self._root: UUID | None = None
        self._alias: set[UUID] = set()  # internal runnables folded into their parent

    # -- helpers -----------------------------------------------------------------------
    def _run(self, run_id: UUID) -> Run | None:
        if not enabled():
            return None
        r = current_run()
        if r is None and self._own_run is None:
            self._own_run = Run(self.run_name)
            self._root = run_id
        return r or self._own_run

    def _open(self, run_id: UUID, parent_run_id: UUID | None, name: str, kind: str, stage: str | None,
              metadata: dict[str, Any] | None, input: Any) -> None:
        r = self._run(run_id)
        if r is None:
            return
        parent = self._spans.get(parent_run_id) if parent_run_id else None
        meta = metadata or {}
        lane = meta.get(self.lane_key) or self.lane
        self._spans[run_id] = r.span(name, kind=kind, stage=stage, lane=lane, parent=parent, input=input)

    def _close(self, run_id: UUID, output: Any = None, error: BaseException | None = None) -> None:
        s = self._spans.pop(run_id, None)
        if s is not None:
            s.end(output=output, error=f"{type(error).__name__}: {error}" if error else None)
        if run_id == self._root and self._own_run is not None:
            self._own_run.end("error" if error else None)
            self._own_run, self._root = None, None

    # -- chains / graph nodes -------------------------------------------------------
    def on_chain_start(self, serialized: dict[str, Any] | None, inputs: Any, *, run_id: UUID,
                       parent_run_id: UUID | None = None, tags: list[str] | None = None,
                       metadata: dict[str, Any] | None = None, **kw: Any) -> None:
        meta = metadata or {}
        node = meta.get("langgraph_node")
        name = kw.get("name") or node or (serialized or {}).get("name") or "chain"
        if self.skip_internal and parent_run_id is not None and name.startswith(("Runnable", "ChannelWrite", "Branch")):
            # Internal plumbing: map its children onto its parent instead of drawing it.
            parent = self._spans.get(parent_run_id)
            if parent is not None:
                self._spans[run_id] = parent
                self._alias.add(run_id)
            return
        self._open(run_id, parent_run_id, name, "agent" if node else "chain", node, meta, inputs)

    def on_chain_end(self, outputs: Any, *, run_id: UUID, **kw: Any) -> None:
        if run_id in self._alias:
            self._alias.discard(run_id)
            self._spans.pop(run_id, None)
            return
        self._close(run_id, outputs)

    def on_chain_error(self, error: BaseException, *, run_id: UUID, **kw: Any) -> None:
        if run_id in self._alias:
            self._alias.discard(run_id)
            self._spans.pop(run_id, None)
            return
        self._close(run_id, error=error)

    # -- tools ----------------------------------------------------------------------
    def on_tool_start(self, serialized: dict[str, Any] | None, input_str: str, *, run_id: UUID,
                      parent_run_id: UUID | None = None, metadata: dict[str, Any] | None = None,
                      inputs: dict[str, Any] | None = None, **kw: Any) -> None:
        name = kw.get("name") or (serialized or {}).get("name") or "tool"
        self._open(run_id, parent_run_id, name, "tool", name, metadata, inputs if inputs is not None else input_str)

    def on_tool_end(self, output: Any, *, run_id: UUID, **kw: Any) -> None:
        self._close(run_id, getattr(output, "content", output))

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kw: Any) -> None:
        self._close(run_id, error=error)

    # -- models ---------------------------------------------------------------------
    def on_chat_model_start(self, serialized: dict[str, Any] | None, messages: Any, *, run_id: UUID,
                            parent_run_id: UUID | None = None, metadata: dict[str, Any] | None = None,
                            **kw: Any) -> None:
        model = (metadata or {}).get("ls_model_name") or (serialized or {}).get("name") or "chat model"
        self._open(run_id, parent_run_id, model, "llm", "llm", metadata, _messages(messages))

    def on_llm_start(self, serialized: dict[str, Any] | None, prompts: list[str], *, run_id: UUID,
                     parent_run_id: UUID | None = None, metadata: dict[str, Any] | None = None, **kw: Any) -> None:
        model = (metadata or {}).get("ls_model_name") or (serialized or {}).get("name") or "llm"
        self._open(run_id, parent_run_id, model, "llm", "llm", metadata, prompts)

    def on_llm_end(self, response: Any, *, run_id: UUID, **kw: Any) -> None:
        s = self._spans.get(run_id)
        out: Any = None
        try:
            gen = response.generations[0][0]
            msg = getattr(gen, "message", None)
            out = getattr(msg, "content", None) or gen.text
            calls = getattr(msg, "tool_calls", None)
            if calls:
                out = {"content": out, "tool_calls": [{"name": c.get("name"), "args": c.get("args")} for c in calls]}
            usage = (response.llm_output or {}).get("token_usage") if response.llm_output else None
            if s is not None and usage:
                s.set(prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"))
        except (AttributeError, IndexError, TypeError):
            out = str(response)
        self._close(run_id, out)

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kw: Any) -> None:
        self._close(run_id, error=error)
