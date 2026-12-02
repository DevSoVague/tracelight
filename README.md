# tracelight

**Watch your agents think.** tracelight is a live node monitor for agentic workflows. Every item your pipeline works on (an idea, a ticket, a document, a variant) gets its own workflow card. The card shows:
- a step-by-step progress bar;
- the model's reasoning and output **streaming token by token**;
- every step's exact prompts, inputs and results.

Pick one agent to see its work across all items side by side, or open an item in focus mode and step through it.

It began as the Node Monitor of a multi-agent drug-discovery engine and is now a standalone tool for any workflow. It has no dependencies and runs on your machine.

![Board: one workflow card per item, with progress, live model stream and step history](docs/board.png)

```bash
pip install git+https://github.com/DevSoVague/tracelight      # or: uv add git+https://github.com/DevSoVague/tracelight
tracelight demo --open                                         # a simulated multi-agent run, live in your browser
```

---

## What you get

| View | What it shows |
|---|---|
| **Board** | Shared steps first, then one horizontally scrolling **workflow card per item**. Each card has a segmented progress bar (green done, amber needs a look, red failed, outlined running), a **Latest activity** pane with the live model stream or latest result, and the item's step history. Every step card has a live timer, its prompts (system / user), each exact request with its response schema, streamed reasoning and output, finish reason and tokens, readable results, attributes and log. Steps after the per-item work go in a final section. |
| **Agent view** | Pick one agent in the Board's *Agent* menu. Every card switches to that agent's steps and its latest model call (reasoning + output), so you can compare, say, every red-team verdict at once. |
| **Focus** | Click a card's header to open the item full-screen, with ← previous / next → and the agent menu. |
| **Grid** | Items × steps at a glance. `×n` marks a step that ran n times (retry or revision); the cell text is the step's badge or duration. Click a cell to open that step. |
| **Timeline** | Where the time goes: parallel steps stack, and the slow step stands out. |
| **Story** | The run as narration: each step's one-line result and anything a node said, in order. |

On every view:
- a **stats bar** shows run status and elapsed time, item and step counts, complete / warn / failed / skipped, model steps, input and output tokens, cached steps, and your run metadata;
- **Follow newest run** jumps to each new run as it starts, and **Auto-scroll** keeps live streams pinned to the bottom;
- `#run=<id>` deep-links to a run;
- there are light and dark themes.

![Agent view: the red-team agent across all three ideas](docs/agent-view.png)

## Record a run

```python
import tracelight as tl

with tl.run("triage", steps=["retrieve", "llm", "check"], items=["T-1", "T-2"], labels={"T-1": "Refund request"}):
    with tl.node("retrieve", agent="research", item="T-1") as n:
        docs = search(ticket)
        n.say(f"I found {len(docs)} related tickets.")         # narration, shown in the card and the Story
        n.end(f"{len(docs)} documents", result={"docs": docs}, badge=f"{len(docs)} docs")

    with tl.node("llm", agent="writer", item="T-1", model="gpt-x") as n:
        n.request(messages, response_format=schema)            # the exact request
        for chunk in client.chat.completions.create(..., stream=True):
            n.delta(chunk.choices[0].delta.content or "")      # live, token by token
        n.response("stop", {"prompt_tokens": 812, "completion_tokens": 140})
        n.end("Drafted the reply", output=text)
```

Then watch it:

```bash
tracelight serve --open        # http://127.0.0.1:7873, reads ./runs (or $TRACELIGHT_DIR)
```

### The model

| Concept | Meaning | In the monitor |
|---|---|---|
| **run** | One execution; one file | the run picker, the stats bar |
| **item** | What is being worked on: an idea, a ticket, a variant | one workflow card per item |
| **agent** | A group of steps: profile, red team, sources | the progress-bar legend, the agent menu |
| **node** | One step of one agent for one item | a step card with a live timer |

A node with no item goes to the shared section if no item has started yet, otherwise to the final section. A node opened inside another node inherits its agent and item. Steps you declare up front (`steps=[...]`) set the order of the progress bar; anything undeclared is added as it first appears. If a finished step runs again (a retry), the later steps of that agent reset, so the bar shows the loop.

### Node API

| Call | Shows as |
|---|---|
| `tl.node(name, agent=, item=, model=, messages=, inputs=)` | a step card; `messages` are shown as System / User prompt sections |
| `n.request(messages, model=, response_format=, **params)` | "Request n · exact messages and response schema" |
| `n.delta(text, channel="output" \| "reasoning")` | "Model output · live" / "Model reasoning · live", and the card's Latest activity |
| `n.response(finish_reason, usage)` | "Response finished · stop · 812 input / 140 output tokens" |
| `n.inputs(data)` | "Step inputs", as a readable tree |
| `n.say(text)` | a narration line on the step and in the Story |
| `n.log(msg, level=, **attrs)` / `tl.log(...)` | the step's log (URLs clickable); `tl.log` writes to whichever node is open |
| `n.set(**attrs)` | the attributes table; `badge` becomes the grid cell's text |
| `n.end(detail, result, status=, output=, badge=)` | the one-line summary, "Step results", the final output; `status` is `done`, `warn`, `failed` or `skipped` |
| `n.fail(error)`, or an exception inside `with` | red card with the error; the exception is re-raised |
| `run.items(items, labels=, steps=)`, `run.label(item, text)` | declare and name cards, even before work starts |

Other entry points:
- `@tl.step("name", agent=, item=lambda *args: ...)` records every call of a function, sync or async.
- `tl.bind(fn)` carries the current run and node into a thread pool.
- `tl.serve_in_background()` serves the monitor from inside a long-running process.
- `tl.observer(state, node, agent, hid, model)` is a drop-in for the original Node Monitor's `observer()`: it returns `send(event, data)`.

![Focus mode: one item full-screen, with previous / next](docs/focus.png)

## Plug into a framework

**Any OpenAI-compatible client** (OpenAI, Nebius, Together, vLLM, Ollama, OpenRouter):

```python
from tracelight.integrations.openai import instrument
client = instrument(OpenAI(...))
```

Every `chat.completions.create` becomes a node with the exact request. With `stream=True`, output **and reasoning tokens stream live** while your code consumes the stream as usual. Inside another node, the call inherits that node's agent and item.

**LangChain / LangGraph:**

```python
from tracelight.integrations.langchain import TracelightHandler
graph.invoke(inputs, config={"callbacks": [TracelightHandler("support agent")], "metadata": {"item": "T-42"}})
```

Graph nodes become agents, and tools and model calls become nodes. Streaming models arrive token by token (`on_llm_new_token`). `metadata["item"]` picks the card. If no run is active, the handler opens one.

## Files

Each run is `<dir>/<run_id>/live.jsonl`: one JSON event per line, appended as things happen, never buffered.

```text
run        name, meta, steps, items, labels
items      items, labels, steps
start      id, node, agent, item, model, messages, inputs
messages | inputs | request | delta | response | log | say
end        id, status, detail, result, output, attrs
error      id, error
run_end    status
```

Every node event repeats `node`, `agent` and `item`, so each line stands on its own. The monitor also opens files written by the original Node Monitor: `hid` is read as the item, a missing `run` line is fine, and graded `result.cards` create the item cards. Read the files from anything else (`jq`, a notebook, a test) just as easily.

![Grid: items × steps](docs/grid.png)

![Timeline: parallel work and the revision loop over time](docs/timeline.png)

![Story: the run as narration](docs/story.png)

## Configuration and guarantees

| Variable | Default | Effect |
|---|---|---|
| `TRACELIGHT_DIR` | `./runs` | Where runs are written and read |
| `TRACELIGHT_PORT` | `7873` | Monitor port |
| `TRACELIGHT_DISABLE` | unset | `1` turns every recording call into a no-op |

- **Recording never raises into your code.** With no active run, every call is a no-op; write failures are counted and ignored.
- **The monitor only reads files.** It binds to `127.0.0.1` because run files contain prompts and outputs. Keep `runs/` out of version control and secrets out of node inputs. Watch several projects at once with repeated `--dir`.
- **Polls every 250 ms.** That's fine for live agent runs, but not meant as production telemetry. For that, use OpenTelemetry.

## Development

```bash
uv sync && uv run pytest -q      # 19 tests: events, threads, server, upmc-format files, OpenAI streaming, LangChain, demo
```

## Used by

- **Frontier engine** (COPD drug-discovery hypotheses, Nucleate BioHack 2026, MedTech track): where tracelight began as the Node Monitor. Ideas flow through profile, inactive-asset, active-landscape and red-team agents, one card per idea. tracelight opens its run files as they are, and `tl.observer()` replaces its original observer.
- **rsolve** (SNP evidence reconciliation, Nucleate BioHack 2026, BioTech track): one card per SNP, 15 steps across four agents (sources, enrichment, reconciliation, summary), with LLM drafts streaming live.

MIT licence.
