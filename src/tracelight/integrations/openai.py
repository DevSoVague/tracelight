"""Record every chat completion made through an OpenAI-compatible client, streamed or not.

    from openai import OpenAI
    from tracelight.integrations.openai import instrument
    client = instrument(OpenAI(...))

Works with any provider that speaks the OpenAI API (Nebius, Together, vLLM,
Ollama, OpenRouter...). Each call becomes a node holding the exact request,
the reply (streamed token by token when ``stream=True``; reasoning tokens go to
the reasoning channel for models that expose them), finish reason and usage.
Inside another node, the call inherits that node's agent and item.
"""

from __future__ import annotations

import functools
from typing import Any

from ..core import node


def _usage(u: Any) -> dict | None:
    if u is None:
        return None
    return {"prompt_tokens": getattr(u, "prompt_tokens", None), "completion_tokens": getattr(u, "completion_tokens", None)}


def _reasoning(obj: Any) -> str:
    return getattr(obj, "reasoning_content", None) or getattr(obj, "reasoning", None) or ""


class _Stream:
    """Wraps a streaming response: forwards every chunk to the caller and to the node."""

    def __init__(self, inner: Any, n: Any) -> None:
        self._inner, self._n = inner, n
        self._text: list[str] = []
        self._finish: str | None = None
        self._usage: Any = None
        self._done = False

    def __iter__(self):
        try:
            for chunk in self._inner:
                try:
                    if getattr(chunk, "usage", None):
                        self._usage = chunk.usage
                    if chunk.choices:
                        ch = chunk.choices[0]
                        d = ch.delta
                        r = _reasoning(d)
                        if r:
                            self._n.delta(r, "reasoning")
                        if getattr(d, "content", None):
                            self._text.append(d.content)
                            self._n.delta(d.content, "output")
                        if ch.finish_reason:
                            self._finish = ch.finish_reason
                except Exception:
                    pass  # recording never breaks the stream
                yield chunk
        except Exception as exc:
            self._close(error=f"{type(exc).__name__}: {exc}")
            raise
        self._close()

    def _close(self, error: str | None = None) -> None:
        if self._done:
            return
        self._done = True
        if error:
            self._n.end(error=error)
            return
        self._n.response(self._finish, _usage(self._usage))
        self._n.end("Model answered (streamed)", output="".join(self._text))

    def __enter__(self) -> _Stream:
        return self

    def __exit__(self, *exc: Any) -> None:
        self._close()
        close = getattr(self._inner, "close", None)
        if callable(close):
            close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def instrument(client: Any, *, agent: str | None = None, item: str | None = None, name: str = "chat completion") -> Any:
    """Wrap ``client.chat.completions.create`` in place and return the client."""
    completions = client.chat.completions
    original = completions.create
    if getattr(original, "_tracelight", False):
        return client

    @functools.wraps(original)
    def create(*args: Any, **kwargs: Any) -> Any:
        model = kwargs.get("model")
        n = node(name, agent=agent, item=item, model=model)
        if not n:
            return original(*args, **kwargs)
        params = {k: kwargs[k] for k in ("temperature", "max_tokens", "tools", "stream") if k in kwargs}
        n.request(kwargs.get("messages") or [], model=model, response_format=kwargs.get("response_format"), **params)
        try:
            resp = original(*args, **kwargs)
        except Exception as exc:
            n.end(error=f"{type(exc).__name__}: {exc}")
            raise
        if kwargs.get("stream"):
            return _Stream(resp, n)
        try:
            choice = resp.choices[0]
            msg = choice.message
            r = _reasoning(msg)
            if r:
                n.delta(r, "reasoning")
            out: Any = msg.content
            if getattr(msg, "tool_calls", None):
                out = {"content": msg.content, "tool_calls": [
                    {"name": tc.function.name, "arguments": tc.function.arguments} for tc in msg.tool_calls]}
            n.response(choice.finish_reason, _usage(getattr(resp, "usage", None)))
            n.end("Model answered", output=out)
        except (AttributeError, IndexError):
            n.end("Model answered", output=str(resp))
        return resp

    create._tracelight = True  # type: ignore[attr-defined]
    completions.create = create
    return client
