"""tracelight: a live, local monitor for agentic workflows.

    import tracelight as tl

    with tl.run("triage", stages=["plan", "search", "answer"], lanes=["ticket-1", "ticket-2"]):
        with tl.span("planner", kind="agent", lane="ticket-1", stage="plan", input=question) as s:
            ...
            s.output(plan)

Then ``tracelight serve`` and open http://127.0.0.1:7873.
"""

from .core import (
    NULL_SPAN,
    Run,
    Span,
    bind,
    current_run,
    current_span,
    default_dir,
    enabled,
    event,
    run,
    span,
    start_run,
    start_span,
    trace,
)
from .server import serve_in_background

__all__ = [
    "NULL_SPAN", "Run", "Span", "bind", "current_run", "current_span", "default_dir", "enabled",
    "event", "run", "serve_in_background", "span", "start_run", "start_span", "trace",
]
__version__ = "0.1.0"
