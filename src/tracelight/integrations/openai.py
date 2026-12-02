"""Record every chat completion made through an OpenAI-compatible client.

    from openai import OpenAI
    from tracelight.integrations.openai import instrument
    client = instrument(OpenAI(...), stage="llm")

Works with any provider that speaks the OpenAI API (Nebius, Together, vLLM,
Ollama, OpenRouter...). Each call becomes an ``llm`` span holding the messages,
the reply, the model, token usage and finish reason.
"""

from __future__ import annotations

import functools
from typing import Any

from ..core import span


def _reply(resp: Any) -> tuple[Any, dict[str, Any]]:
    attrs: dict[str, Any] = {}
    try:
        choice = resp.choices[0]
        msg = choice.message
        out: Any = msg.content
        if getattr(msg, "tool_calls", None):
            out = {"content": msg.content, "tool_calls": [
                {"name": tc.function.name, "arguments": tc.function.arguments} for tc in msg.tool_calls]}
        attrs["finish_reason"] = choice.finish_reason
    except (AttributeError, IndexError):
        out = resp
    usage = getattr(resp, "usage", None)
    if usage is not None:
        attrs.update(prompt_tokens=getattr(usage, "prompt_tokens", None),
                     completion_tokens=getattr(usage, "completion_tokens", None))
    return out, attrs


def instrument(client: Any, *, stage: str | None = "llm", lane: str | None = None, name: str = "chat completion") -> Any:
    """Wrap ``client.chat.completions.create`` in place and return the client."""
    completions = client.chat.completions
    original = completions.create
    if getattr(original, "_tracelight", False):
        return client

    @functools.wraps(original)
    def create(*args: Any, **kwargs: Any) -> Any:
        model = kwargs.get("model")
        with span(f"{name} · {model}" if model else name, kind="llm", stage=stage, lane=lane,
                  input=kwargs.get("messages"),
                  attrs={k: kwargs[k] for k in ("model", "temperature", "max_tokens") if k in kwargs}) as s:
            if kwargs.get("stream"):
                s.set(streamed=True)
                return original(*args, **kwargs)
            resp = original(*args, **kwargs)
            out, attrs = _reply(resp)
            s.set(**attrs).output(out)
            return resp

    create._tracelight = True  # type: ignore[attr-defined]
    completions.create = create
    return client
