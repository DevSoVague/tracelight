import asyncio
import json
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

import tracelight as tl
from tracelight.server import Monitor, make_server


def events(run):
    return [json.loads(line) for line in run.path.read_text().splitlines()]


def by_event(ev, name):
    return [e for e in ev if e["event"] == name]


def test_run_writes_upmc_style_events(tmp_path):
    with tl.run("t", dir=tmp_path, steps=["a_llm"], items=["h1"], labels={"h1": "idea one"}) as r:
        with tl.node("a_llm", agent="a", item="h1", model="m", messages=[{"role": "user", "content": "hi"}]) as n:
            n.request([{"role": "user", "content": "hi"}], response_format={"type": "json_object"})
            n.delta("thinking", "reasoning").delta("hel").delta("lo")
            n.response("stop", {"prompt_tokens": 3, "completion_tokens": 2})
            n.say("I answered.")
            n.end("Model answered", result={"ok": True})
    assert r.path.name == "live.jsonl"
    ev = events(r)
    assert ev[0]["event"] == "run" and ev[0]["items"] == ["h1"] and ev[0]["labels"] == {"h1": "idea one"}
    start = by_event(ev, "start")[0]
    assert (start["node"], start["agent"], start["item"], start["model"]) == ("a_llm", "a", "h1", "m")
    assert start["messages"][0]["content"] == "hi"
    deltas = by_event(ev, "delta")
    assert [d["channel"] for d in deltas] == ["reasoning", "output", "output"]
    assert all(d["id"] == start["id"] for d in deltas)
    end = by_event(ev, "end")[0]
    assert end["status"] == "done" and end["detail"] == "Model answered" and end["result"] == {"ok": True}
    assert by_event(ev, "say")[0]["text"] == "I answered."
    assert ev[-1]["event"] == "run_end" and ev[-1]["status"] == "done"


def test_exception_writes_error_and_reraises(tmp_path):
    with pytest.raises(ValueError):
        with tl.run("t", dir=tmp_path) as r:
            with tl.node("boom"):
                raise ValueError("bad")
    ev = events(r)
    assert "ValueError: bad" in by_event(ev, "error")[0]["error"]
    assert ev[-1]["status"] == "failed"


def test_statuses_badges_attrs_and_output(tmp_path):
    with tl.run("t", dir=tmp_path) as r:
        with tl.node("check") as n:
            n.set(conflicts=1).warn("one conflict")
            n.output({"flags": ["X"]})
            n.end("Checked", badge="strong ⛔1")
        tl.node("web").end(status="skipped")
    ends = by_event(events(r), "end")
    assert ends[0]["status"] == "warn" and ends[0]["attrs"] == {"conflicts": 1, "badge": "strong ⛔1"}
    assert ends[0]["output"] == {"flags": ["X"]}
    assert ends[1]["status"] == "skipped" and ends[1]["skipped"] is True
    assert by_event(events(r), "log")[0]["level"] == "warn"


def test_nested_nodes_inherit_agent_and_item_and_log_goes_to_open_node(tmp_path):
    with tl.run("t", dir=tmp_path) as r:
        with tl.node("outer", agent="sources", item="rs1") as outer:
            tl.log("cache hit", url="https://x")
            with tl.node("inner"):
                pass
    ev = events(r)
    starts = {e["node"]: e for e in by_event(ev, "start")}
    assert (starts["inner"]["agent"], starts["inner"]["item"]) == ("sources", "rs1")
    assert by_event(ev, "log")[0]["id"] == outer.id


def test_no_active_run_is_a_noop(tmp_path):
    n = tl.node("x")
    assert not n
    with n as inner:
        inner.request([]).delta("t").end("done")
    tl.log("ignored")
    assert not list(tmp_path.iterdir())


def test_disable_env(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACELIGHT_DISABLE", "1")
    with tl.run("t", dir=tmp_path) as r:
        assert not tl.node("x")
    assert [e["event"] for e in events(r)] == ["run", "run_end"]


def test_bind_carries_context_into_threads(tmp_path):
    with tl.run("t", dir=tmp_path) as r:
        with tl.node("parent", agent="A", item="I"):
            def work(i):
                with tl.node(f"child {i}"):
                    pass
            with ThreadPoolExecutor(4) as pool:
                list(pool.map(tl.bind(work), range(8)))
    kids = [e for e in by_event(events(r), "start") if e["node"].startswith("child")]
    assert len(kids) == 8 and all(k["agent"] == "A" and k["item"] == "I" for k in kids)


def test_two_concurrent_runs_stay_separate(tmp_path):
    def job(name):
        with tl.run(name, dir=tmp_path) as r:
            for i in range(20):
                with tl.node(f"{name}-{i}"):
                    pass
            return r

    with ThreadPoolExecutor(2) as pool:
        runs = list(pool.map(job, ["A", "B"]))
    for r in runs:
        names = [e["node"] for e in by_event(events(r), "start")]
        assert len(names) == 20 and all(n.startswith(r.name) for n in names)


def test_step_decorator_sync_async_and_item_function(tmp_path):
    @tl.step("add", agent="math", item=lambda a, b: f"pair-{a}", capture_args=True, capture_result=True)
    def add(a, b):
        return a + b

    @tl.step
    async def wait():
        await asyncio.sleep(0)
        return 1

    with tl.run("t", dir=tmp_path) as r:
        assert add(1, b=2) == 3
        assert asyncio.run(wait()) == 1
    ev = events(r)
    s = by_event(ev, "start")
    assert s[0]["inputs"] == {"a": 1, "b": 2} and s[0]["item"] == "pair-1" and s[0]["agent"] == "math"
    assert s[1]["node"] == "wait"
    assert by_event(ev, "end")[0]["result"] == 3


def test_upmc_observer_dropin(tmp_path):
    send = tl.observer({"run_id": "copd-1"}, "a3_llm", "a3_profile", "h2", "model-x", dir=tmp_path)
    send("start", {"messages": [{"role": "system", "content": "s"}]})
    send("delta", {"channel": "output", "text": "{}"})
    send("end", {"detail": "ok", "result": {}})
    ev = [json.loads(x) for x in (tmp_path / "copd-1" / "live.jsonl").read_text().splitlines()]
    assert [e["event"] for e in ev] == ["start", "delta", "end"]
    assert ev[0]["item"] == "h2" and ev[0]["agent"] == "a3_profile" and len({e["id"] for e in ev}) == 1


def test_long_strings_truncated_and_objects_serialised(tmp_path):
    class Odd:
        def __str__(self):
            return "odd"

    with tl.run("t", dir=tmp_path) as r:
        with tl.node("s", inputs="x" * 100_000) as n:
            n.set(obj=Odd(), s={1})
    ev = events(r)
    assert "more characters" in by_event(ev, "start")[0]["inputs"]
    assert by_event(ev, "end")[0]["attrs"] == {"obj": "odd", "s": [1]}


def test_write_failure_never_raises(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with tl.run("t", dir=blocker) as r:
        with tl.node("s"):
            pass
    assert r._errors > 0


def test_server_lists_runs_streams_by_offset_and_reads_upmc_runs(tmp_path):
    with tl.run("served", dir=tmp_path) as r:
        tl.node("a").end("ok")
    upmc = tmp_path / "20261108-copd"  # a upmc-format run: no run line, no run_end, hid not item
    upmc.mkdir()
    (upmc / "live.jsonl").write_text(json.dumps({"event": "start", "time": 1.0, "id": "x", "node": "setup", "hid": None}) + "\n")
    server = make_server([tmp_path], port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        runs = {x["id"]: x for x in json.load(urllib.request.urlopen(f"{base}/api/runs"))}
        assert runs[r.id]["name"] == "served" and runs[r.id]["finished"] and runs[r.id]["status"] == "done"
        assert "20261108-copd" in runs
        page = urllib.request.urlopen(f"{base}/").read().decode()
        assert "trace<span>light</span>" in page and "Latest activity" in page
        d = json.load(urllib.request.urlopen(f"{base}/api/events?run={r.id}&offset=0"))
        assert d["events"][0]["event"] == "run"
        again = json.load(urllib.request.urlopen(f"{base}/api/events?run={r.id}&offset={d['offset']}"))
        assert again["events"] == []
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(f"{base}/api/events?run=../etc&offset=0")
    finally:
        server.shutdown()


def test_partial_line_is_not_served(tmp_path):
    with tl.run("t", dir=tmp_path) as r:
        pass
    with r.path.open("a") as f:
        f.write('{"event": "start"')
    d = Monitor([tmp_path]).events(r.id, 0)
    assert [e["event"] for e in d["events"]] == ["run", "run_end"]


def test_demo_runs_fast(tmp_path):
    from tracelight.demo import run_demo

    run_id = run_demo(dir=tmp_path, speed=400)
    ev = [json.loads(x) for x in (tmp_path / run_id / "live.jsonl").read_text().splitlines()]
    items = {e.get("item") for e in ev if e["event"] == "start"} - {None}
    assert items == {"h1", "h2", "h3"}
    assert any(e["event"] == "delta" and e["channel"] == "reasoning" for e in ev)
    assert any(e["event"] == "error" for e in ev)  # h3's red team fails by design
    assert ev[-1]["event"] == "run_end"


def _fake_client(chunks=None):
    def create(**kw):
        if kw.get("stream"):
            return iter(chunks)
        msg = SimpleNamespace(content="pong", tool_calls=None, reasoning_content="because")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")],
                               usage=SimpleNamespace(prompt_tokens=5, completion_tokens=1))
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_openai_instrument_non_streaming(tmp_path):
    from tracelight.integrations.openai import instrument

    client = instrument(_fake_client())
    with tl.run("oa", dir=tmp_path) as r:
        with tl.node("writer", agent="w", item="t1"):
            resp = client.chat.completions.create(model="m", messages=[{"role": "user", "content": "ping"}])
    assert resp.choices[0].message.content == "pong"
    ev = events(r)
    call = next(e for e in by_event(ev, "start") if e["node"] == "chat completion")
    assert (call["agent"], call["item"]) == ("w", "t1")
    assert by_event(ev, "request")[0]["messages"][0]["content"] == "ping"
    assert by_event(ev, "delta")[0]["channel"] == "reasoning"
    assert by_event(ev, "response")[0]["usage"]["prompt_tokens"] == 5
    assert next(e for e in by_event(ev, "end") if e["id"] == call["id"])["output"] == "pong"


def test_openai_instrument_streaming(tmp_path):
    from tracelight.integrations.openai import instrument

    def chunk(content=None, reasoning=None, finish=None, usage=None):
        d = SimpleNamespace(content=content, reasoning_content=reasoning)
        return SimpleNamespace(choices=[SimpleNamespace(delta=d, finish_reason=finish)] if usage is None else [], usage=usage)

    chunks = [chunk(reasoning="hmm"), chunk("Hel"), chunk("lo", finish="stop"), chunk(usage=SimpleNamespace(prompt_tokens=4, completion_tokens=2))]
    client = instrument(_fake_client(chunks))
    with tl.run("oa", dir=tmp_path) as r:
        text = "".join(c.choices[0].delta.content or "" for c in client.chat.completions.create(model="m", messages=[], stream=True) if c.choices)
    assert text == "Hello"
    ev = events(r)
    assert [(d["channel"], d["text"]) for d in by_event(ev, "delta")] == [("reasoning", "hmm"), ("output", "Hel"), ("output", "lo")]
    assert by_event(ev, "response")[0]["finish_reason"] == "stop"
    assert by_event(ev, "end")[0]["output"] == "Hello"


def test_langchain_handler_tool_llm_and_items(tmp_path):
    pytest.importorskip("langchain_core")
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from langchain_core.tools import tool

    from tracelight.integrations.langchain import TracelightHandler

    @tool
    def lookup(q: str) -> str:
        """Look something up."""
        return q.upper()

    llm = FakeListChatModel(responses=["hi"])
    with tl.run("lc", dir=tmp_path) as r:
        h = TracelightHandler()
        lookup.invoke({"q": "abc"}, config={"callbacks": [h], "metadata": {"item": "ticket-1"}})
        llm.invoke("hello", config={"callbacks": [h], "metadata": {"item": "ticket-1"}})
    ev = events(r)
    starts = {e["node"]: e for e in by_event(ev, "start")}
    assert starts["lookup"]["item"] == "ticket-1"
    assert starts["llm"]["item"] == "ticket-1"
    assert by_event(ev, "request")[0]["messages"][0]["content"] == "hello"
    outs = [e["output"] for e in by_event(ev, "end")]
    assert "ABC" in outs and "hi" in outs


def test_langchain_handler_starts_own_run(tmp_path, monkeypatch):
    pytest.importorskip("langchain_core")
    from langchain_core.runnables import RunnableLambda

    from tracelight.integrations.langchain import TracelightHandler

    monkeypatch.setenv("TRACELIGHT_DIR", str(tmp_path))
    chain = RunnableLambda(lambda x: x + 1).with_config(run_name="add_one")
    assert chain.invoke(1, config={"callbacks": [TracelightHandler("auto")]}) == 2
    files = list(tmp_path.glob("*/live.jsonl"))
    assert len(files) == 1
    ev = [json.loads(x) for x in files[0].read_text().splitlines()]
    assert ev[0]["event"] == "run" and ev[0]["name"] == "auto" and ev[-1]["event"] == "run_end"
