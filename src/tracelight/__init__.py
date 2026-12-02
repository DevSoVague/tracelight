"""tracelight: a live, local monitor for agentic workflows.

    import tracelight as tl

    with tl.run("triage", steps=["plan", "llm", "check"], items=["ticket-1", "ticket-2"]):
        with tl.node("llm", agent="writer", item="ticket-1", model="gpt-x") as n:
            n.request(messages)
            for chunk in stream:
                n.delta(chunk)                       # streamed live into the monitor
            n.end("Drafted the reply", result=parsed)

Then ``tracelight serve`` and open http://127.0.0.1:7873.
"""

from .core import (
    FILE_NAME,
    NULL,
    Node,
    Run,
    bind,
    current_node,
    current_run,
    default_dir,
    enabled,
    log,
    node,
    observer,
    run,
    start_run,
    step,
)
from .server import serve_in_background

__all__ = [
    "FILE_NAME", "NULL", "Node", "Run", "bind", "current_node", "current_run", "default_dir", "enabled",
    "log", "node", "observer", "run", "serve_in_background", "start_run", "step",
]
__version__ = "0.2.0"
