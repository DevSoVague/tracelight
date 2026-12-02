"""LangChain / LangGraph callback handler.

    from tracelight.integrations.langchain import TracelightHandler
    graph.invoke(inputs, config={"callbacks": [TracelightHandler("support agent")],
                                 "metadata": {"item": "ticket-42"}})

- LangGraph nodes become nodes whose **agent** is the graph node name.
- Tools become nodes (agent = the enclosing graph node, or the tool name).
- Model calls become nodes with the exact messages as a request; with a
  streaming model, tokens arrive live (``on_llm_new_token``).
- The **item** comes from ``metadata[item_key]`` (default ``"item"``), so one
  invocation per ticket/document gives one workflow card per item.
- With no active run, the handler starts one and ends it with the outermost chain.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID

try:
    from langchain_core.callbacks import BaseCallbackHandler
except ImportError as exc:  # pragma: no cover
    raise ImportError("TracelightHandler needs langchain-core: pip install 'tracelight[langchain]'") from exc

from ..core import Node, Run, current_run, enabled

_INTERNAL = ("Runnable", "ChannelWrite", "ChannelRead", "Branch", "LangGraph", "__start__", "__end__")


def _messages(batch: Any) -> list[dict]:
    try:
        msgs = batch[0] if batch and isinstance(batch[0], list) else batch
        return [{"role": {"human": "user", "ai": "assistant"}.get(getattr(m, "type", ""), getattr(m, "type", "?")),
                 "content": m.content} for m in msgs]
    except (AttributeError, TypeError, IndexError):
        return [{"role": "user", "content": str(batch)}]


class TracelightHandler(BaseCallbackHandler):
    """Records LangChain callbacks as tracelight nodes."""

    raise_error = False  # monitoring must never stop the agent

    def __init__(self, run_name: str = "langchain run", *, item_key: str = "item", item: str | None = None) -> None:
        self.run_name = run_name
        self.item_key = item_key
        self.item = item
        self._nodes: dict[UUID, Node] = {}
        self._ctx: dict[UUID, tuple[str | None, str | None]] = {}  # run_id -> (agent, item) for children
        self._own_run: Run | None = None
        self._root: UUID | None = None

    def _run(self, run_id: UUID) -> Run | None:
        if not enabled():
            return None
        r = current_run()
        if r is None and self._own_run is None:
            self._own_run = Run(self.run_name)
            self._root = run_id
        return r or self._own_run

    def _inherit(self, parent_run_id: UUID | None, metadata: dict | None) -> tuple[str | None, str | None]:
        agent, item = self._ctx.get(parent_run_id, (None, None)) if parent_run_id else (None, None)
        meta = metadata or {}
        return meta.get("langgraph_node") or agent, meta.get(self.item_key) or item or self.item

    def _open(self, run_id: UUID, name: str, agent: str | None, item: str | None, **kw: Any) -> Node | None:
        r = self._run(run_id)
        if r is None:
            return None
        n = r.node(name, agent=agent, item=item, **kw)
        self._nodes[run_id] = n
        return n

    def _close(self, run_id: UUID, detail: str | None = None, output: Any = None, error: BaseException | None = None) -> None:
        n = self._nodes.pop(run_id, None)
        self._ctx.pop(run_id, None)
        if n is not None:
            if error is not None:
                n.end(error=f"{type(error).__name__}: {error}")
            else:
                n.end(detail, output=output)
        if run_id == self._root and self._own_run is not None:
            self._own_run.end("failed" if error else None)
            self._own_run, self._root = None, None

    # -- chains and graph nodes ------------------------------------------------------
    def on_chain_start(self, serialized: dict[str, Any] | None, inputs: Any, *, run_id: UUID,
                       parent_run_id: UUID | None = None, metadata: dict[str, Any] | None = None, **kw: Any) -> None:
        agent, item = self._inherit(parent_run_id, metadata)
        name = kw.get("name") or (serialized or {}).get("name") or "chain"
        self._ctx[run_id] = (agent, item)
        if self._own_run is None and current_run() is None:
            self._run(run_id)  # the outermost chain starts the run; it is the run, not a step
            return
        if name.startswith(_INTERNAL):
            return  # plumbing: its children inherit agent/item through _ctx
        self._open(run_id, name, agent or name, item, inputs=inputs)

    def on_chain_end(self, outputs: Any, *, run_id: UUID, **kw: Any) -> None:
        self._close(run_id, "Finished", output=outputs)

    def on_chain_error(self, error: BaseException, *, run_id: UUID, **kw: Any) -> None:
        self._close(run_id, error=error)

    # -- tools --------------------------------------------------------------------------
    def on_tool_start(self, serialized: dict[str, Any] | None, input_str: str, *, run_id: UUID,
                      parent_run_id: UUID | None = None, metadata: dict[str, Any] | None = None,
                      inputs: dict[str, Any] | None = None, **kw: Any) -> None:
        agent, item = self._inherit(parent_run_id, metadata)
        name = kw.get("name") or (serialized or {}).get("name") or "tool"
        self._ctx[run_id] = (agent, item)
        self._open(run_id, name, agent or name, item, inputs=inputs if inputs is not None else input_str)

    def on_tool_end(self, output: Any, *, run_id: UUID, **kw: Any) -> None:
        self._close(run_id, "Tool returned", output=getattr(output, "content", output))

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kw: Any) -> None:
        self._close(run_id, error=error)

    # -- models ---------------------------------------------------------------------------
    def _model_start(self, run_id: UUID, parent_run_id: UUID | None, metadata: dict | None, serialized: dict | None,
                     msgs: list[dict]) -> None:
        agent, item = self._inherit(parent_run_id, metadata)
        model = (metadata or {}).get("ls_model_name") or (serialized or {}).get("name") or "model"
        self._ctx[run_id] = (agent, item)
        n = self._open(run_id, "llm", agent or "llm", item, model=model)
        if n is not None:
            n.request(msgs, model=model)

    def on_chat_model_start(self, serialized: dict[str, Any] | None, messages: Any, *, run_id: UUID,
                            parent_run_id: UUID | None = None, metadata: dict[str, Any] | None = None, **kw: Any) -> None:
        self._model_start(run_id, parent_run_id, metadata, serialized, _messages(messages))

    def on_llm_start(self, serialized: dict[str, Any] | None, prompts: list[str], *, run_id: UUID,
                     parent_run_id: UUID | None = None, metadata: dict[str, Any] | None = None, **kw: Any) -> None:
        self._model_start(run_id, parent_run_id, metadata, serialized, [{"role": "user", "content": p} for p in prompts])

    def on_llm_new_token(self, token: str, *, run_id: UUID, **kw: Any) -> None:
        n = self._nodes.get(run_id)
        if n is not None and token:
            n.delta(token if isinstance(token, str) else str(token))

    def on_llm_end(self, response: Any, *, run_id: UUID, **kw: Any) -> None:
        n = self._nodes.get(run_id)
        out: Any = None
        try:
            gen = response.generations[0][0]
            msg = getattr(gen, "message", None)
            out = getattr(msg, "content", None) or gen.text
            calls = getattr(msg, "tool_calls", None)
            if calls:
                out = {"content": out, "tool_calls": [{"name": c.get("name"), "args": c.get("args")} for c in calls]}
            info = getattr(gen, "generation_info", None) or {}
            usage = (response.llm_output or {}).get("token_usage") if response.llm_output else None
            if n is not None:
                n.response(info.get("finish_reason"), usage)
        except (AttributeError, IndexError, TypeError):
            out = str(response)
        self._close(run_id, "Model answered", output=out)

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kw: Any) -> None:
        self._close(run_id, error=error)
