# tracelight

**See your agents work.** tracelight records every step of an agentic workflow (agent turns, tool calls, LLM calls, retries, revisions) and shows them live in your browser as a grid, a timeline and a tree. Click any step to see its prompt, output, attributes and log.

- **Works with any workflow.** Plain Python, threads, asyncio, LangChain, LangGraph, or any OpenAI-compatible client.
- **No dependencies.** Recording and the monitor use only the standard library.
- **Local and file-based.** Each run is one append-only JSONL file, so the monitor survives restarts, replays old runs, and can watch processes it didn't start (a CLI, a Streamlit app, an MCP server).
- **Can't break your workflow.** With no active run every call is a no-op, and write errors are swallowed.

![Grid view: one row per item, one column per workflow stage](docs/grid.png)

```bash
pip install -e path/to/tracelight      # or: uv add --editable path/to/tracelight
tracelight demo --open                 # records a simulated multi-agent run and opens the monitor
```

---

## Record a run in 5 lines

```python
import tracelight as tl

with tl.run("triage", stages=["plan", "search", "answer"], lanes=["ticket-1", "ticket-2"]):
    for ticket in ["ticket-1", "ticket-2"]:
        with tl.span("planner", kind="agent", lane=ticket, stage="plan", input=question) as s:
            plan = make_plan(question)
            s.output(plan).set(badge=f"{len(plan)} steps")
```

Then watch it:

```bash
tracelight serve            # http://127.0.0.1:7873, reads ./runs (or $TRACELIGHT_DIR)
```

### The five ideas

| Concept | Meaning | Example |
|---|---|---|
| **run** | One execution of the workflow; one file | "answer 20 questions" |
| **span** | One step inside it, with a start, an end and a status | a planner turn, a search call, an LLM draft |
| **lane** | *What* is being processed: a row in the grid | a ticket, a document, a variant |
| **stage** | *Which step* of the workflow: a column in the grid | plan, search, critic |
| **kind** | What sort of step: free text, shown as a tag | `agent`, `tool`, `llm`, `http`, `step` |

Lane and stage are optional. Spans that have both are drawn in the grid; every span appears on the timeline and in the tree. A child span inherits its parent's lane.

**Status** is `running` → `ok` | `warn` | `error` | `skipped`. An exception inside `with span(...)` marks the span `error` and is re-raised. If a cell holds more than one span (a retry, a revision), it shows `×n`, and clicking it lists every attempt.

### Span API

```python
with tl.span("writer", kind="llm", lane=item, stage="write", input=messages,
             attrs={"model": "gpt-x"}) as s:
    s.event("HTTP 429, backing off", level="warn")   # a log line inside the step
    s.set(prompt_tokens=812, badge="draft 2")         # attributes; `badge` is the grid cell text
    s.output(text)                                    # shown in the detail panel
    s.warn("2 citations missing")                     # or: s.status("warn"), s.skip("no key")
```

| Call | Use |
|---|---|
| `tl.run(name, stages=, lanes=, lane_labels=, meta=, dir=)` | Context manager for a run. `start_run(...)` / `run.end()` for manual control. |
| `run.declare(stages=, lanes=, lane_labels=, meta=)` | Add rows or columns later, or name rows (`{"rs334": "HBB E7V"}`). |
| `tl.span(name, kind=, lane=, stage=, input=, attrs=, parent=)` | A step. Context manager, or call `.end(status, output=, error=)`. |
| `tl.event(msg, **attrs)` | Log a line on whatever span is open (useful deep inside library code). |
| `@tl.trace(stage=, kind=, capture_args=, capture_result=)` | Record every call of a function (sync or async). |
| `tl.bind(fn)` | Carry the current run and span into a thread: `pool.submit(tl.bind(work), x)`. |
| `tl.serve_in_background(dirs, port)` | Serve the monitor from inside a long-running process (an app, an MCP server). |

**Threads.** Spans follow `contextvars`, so they nest correctly across `asyncio`. For thread pools, wrap the function with `tl.bind`. Without it, a thread still records into the run when exactly one run is active in the process, but nesting is lost.

## Plug into a framework

### LangChain and LangGraph

```python
from tracelight.integrations.langchain import TracelightHandler

graph.invoke(inputs, config={"callbacks": [TracelightHandler("support agent")],
                             "metadata": {"lane": "ticket-42"}})
```

- Graph nodes become `agent` spans, with the node name as the stage.
- Tools become `tool` spans, with the tool name as the stage.
- Model calls become `llm` spans, recording the messages, the reply, tool calls and token usage.
- LangChain's internal plumbing runnables are folded away.
- If no run is active, the handler starts one and ends it with the outermost chain.

### Any OpenAI-compatible client

```python
from openai import OpenAI
from tracelight.integrations.openai import instrument

client = instrument(OpenAI(base_url=..., api_key=...), stage="llm")
```

Every `chat.completions.create` call becomes an `llm` span, recording the messages, the reply (including tool calls), the model, token counts and the finish reason. This works for OpenAI, Nebius, Together, vLLM, Ollama and OpenRouter.

## The monitor

![Timeline view: parallel work and revision loops over time](docs/timeline.png)

| View | Best for |
|---|---|
| **Grid** | Status of every item × every stage at a glance; retries and revisions show as `×n` |
| **Timeline** | Where the time goes: parallelism, the slowest step, waiting on rate limits |
| **Tree** | The exact nesting: which tool call happened inside which agent turn |

- **Summary bar:** running, ok, warn, error and skipped counts; span counts by kind; cached steps; total tokens; and the run's `meta`.
- **Follow newest:** jumps to each new run as it starts. Pick any older run from the list to replay it.
- **Deep link:** `#run=<run_id>` opens a specific run.
- **Detail panel:** messages render as chat bubbles; URLs in attributes are clickable.
- **Theme:** light and dark follow the system setting, with a toggle in the header.

The server only reads files. It binds to `127.0.0.1` because the run files contain prompts and outputs. Watch several projects at once with repeated `--dir` options.

## File format

`<dir>/<run_id>/events.jsonl`, one JSON object per line, appended as things happen:

```text
run_start   name, meta, stages, lanes, lane_labels
run_update  stages, lanes, lane_labels, meta
span_start  id, parent, name, kind, lane, stage, input, attrs
span_update id, attrs
span_event  id, msg, attrs
span_end    id, status, output, error, attrs, duration
run_end     status, attrs, duration
```

Every record has `ev` and `t` (Unix time). Strings longer than 60,000 characters are truncated, and objects are converted with `model_dump()` (Pydantic) or `str()`. The format is simple to read from anything else: a notebook, `jq`, or a test.

## Configuration

| Variable | Default | Effect |
|---|---|---|
| `TRACELIGHT_DIR` | `./runs` | Where runs are written and read |
| `TRACELIGHT_PORT` | `7873` | Monitor port |
| `TRACELIGHT_DISABLE` | unset | `1` turns every recording call into a no-op |

## Guarantees and limits

- **Recording never raises into your code.** Write failures are counted on the run (`run._errors`) and ignored.
- **Nothing is buffered.** A crash loses at most the line being written. The monitor skips a half-written last line and reads it on the next poll.
- **Prompts are stored in plain text** in the run folder. Keep `runs/` out of version control, and don't put secrets in span inputs or attributes.
- **Polling, not push.** The page polls every 0.7 s, which is fine for hundreds of spans per second, but not meant for production-scale telemetry. For that, use OpenTelemetry.

## Development

```bash
uv sync && uv run pytest -q      # 15 tests: recording, threads, server, LangChain, OpenAI, demo
```

Used by [rsolve](https://github.com/DevSoVague/rsolve) to show its 11-source SNP evidence pipeline live, one row per variant.

MIT licence.
