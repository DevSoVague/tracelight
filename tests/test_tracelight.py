import asyncio
import json
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pytest

import tracelight as tl
from tracelight.server import Monitor, make_server


def events(run):
    return [json.loads(line) for line in run.path.read_text().splitlines()]


def test_run_records_spans_events_and_nesting(tmp_path):
    with tl.run("t", dir=tmp_path, stages=["a", "b"], lanes=["x"]) as r:
        with tl.span("outer", lane="x", stage="a", input={"q": 1}) as s:
            tl.event("hello", n=2)
            with tl.span("inner", kind="http") as c:
                c.set(cache="hit")
            s.output("done").set(badge="ok!")
    ev = events(r)
    kinds = [e["ev"] for e in ev]
    assert kinds[0] == "run_start" and kinds[-1] == "run_end"
    start = {e["name"]: e for e in ev if e["ev"] == "span_start"}
    assert start["inner"]["parent"] == start["outer"]["id"]
    assert start["inner"]["lane"] == "x"  # lane inherited from parent
    end = {e["id"]: e for e in ev if e["ev"] == "span_end"}
    assert end[start["outer"]["id"]]["output"] == "done"
    assert any(e["ev"] == "span_event" and e["msg"] == "hello" for e in ev)
    assert ev[-1]["status"] == "ok"


def test_exception_marks_span_and_run_error_and_propagates(tmp_path):
    with pytest.raises(ValueError):
        with tl.run("t", dir=tmp_path) as r:
            with tl.span("boom"):
                raise ValueError("bad")
    ev = events(r)
    end = next(e for e in ev if e["ev"] == "span_end")
    assert end["status"] == "error" and "ValueError: bad" in end["error"]
    assert ev[-1]["ev"] == "run_end" and ev[-1]["status"] == "error"


def test_no_active_run_is_a_noop(tmp_path):
    s = tl.span("nothing")
    assert not s
    with s as inner:
        inner.set(a=1).event("x").output(2)
    tl.event("ignored")
    assert not list(tmp_path.iterdir())


def test_disable_env(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACELIGHT_DISABLE", "1")
    with tl.run("t", dir=tmp_path) as r:
        assert not tl.span("x")
    assert [e["ev"] for e in events(r)] == ["run_start", "run_end"]


def test_bind_carries_context_into_threads(tmp_path):
    with tl.run("t", dir=tmp_path) as r:
        with tl.span("parent", lane="L"):
            def work(i):
                with tl.span(f"child {i}"):
                    pass
            with ThreadPoolExecutor(4) as pool:
                list(pool.map(tl.bind(work), range(8)))
    start = [e for e in events(r) if e["ev"] == "span_start"]
    parent = next(e for e in start if e["name"] == "parent")
    kids = [e for e in start if e["name"].startswith("child")]
    assert len(kids) == 8
    assert all(k["parent"] == parent["id"] and k["lane"] == "L" for k in kids)


def test_two_concurrent_runs_stay_separate(tmp_path):
    def job(name):
        with tl.run(name, dir=tmp_path) as r:
            for i in range(20):
                with tl.span(f"{name}-{i}"):
                    pass
            return r

    with ThreadPoolExecutor(2) as pool:
        runs = list(pool.map(job, ["A", "B"]))
    for r in runs:
        names = [e["name"] for e in events(r) if e["ev"] == "span_start"]
        assert len(names) == 20 and all(n.startswith(r.name) for n in names)


def test_trace_decorator_sync_and_async(tmp_path):
    @tl.trace(stage="s", capture_args=True, capture_result=True)
    def add(a, b):
        return a + b

    @tl.trace
    async def wait():
        await asyncio.sleep(0)
        return 1

    with tl.run("t", dir=tmp_path) as r:
        assert add(1, b=2) == 3
        assert asyncio.run(wait()) == 1
    ev = events(r)
    start = [e for e in ev if e["ev"] == "span_start"]
    assert start[0]["input"] == {"a": 1, "b": 2} and start[0]["stage"] == "s"
    assert start[1]["name"].endswith("wait")
    assert next(e for e in ev if e["ev"] == "span_end")["output"] == 3


def test_long_strings_truncated_and_objects_serialised(tmp_path):
    class Odd:
        def __str__(self):
            return "odd"

    with tl.run("t", dir=tmp_path) as r:
        with tl.span("s", input="x" * 100_000, attrs={"obj": Odd(), "set": {1}}):
            pass
    start = next(e for e in events(r) if e["ev"] == "span_start")
    assert len(start["input"]) < 61_000 and "more characters" in start["input"]
    assert start["attrs"] == {"obj": "odd", "set": [1]}


def test_write_failure_never_raises(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("not a dir")
    with tl.run("t", dir=blocker) as r:  # cannot create a folder under a file
        with tl.span("s"):
            pass
    assert r._errors > 0


def test_server_lists_runs_and_streams_by_offset(tmp_path):
    with tl.run("served", dir=tmp_path) as r:
        with tl.span("a"):
            pass
    server = make_server([tmp_path], port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        runs = json.load(urllib.request.urlopen(f"{base}/api/runs"))
        assert runs[0]["id"] == r.id and runs[0]["finished"] and runs[0]["status"] == "ok"
        page = urllib.request.urlopen(f"{base}/").read().decode()
        assert "<title>tracelight</title>" in page
        d = json.load(urllib.request.urlopen(f"{base}/api/events?run={r.id}&offset=0"))
        assert [e["ev"] for e in d["events"]][0] == "run_start"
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
        f.write('{"ev": "span_start"')  # writer mid-line
    d = Monitor([tmp_path]).events(r.id, 0)
    assert [e["ev"] for e in d["events"]] == ["run_start", "run_end"]


def test_demo_runs_fast(tmp_path):
    from tracelight.demo import run_demo

    run_id = run_demo(dir=tmp_path, speed=200)
    ev = [json.loads(x) for x in (tmp_path / run_id / "events.jsonl").read_text().splitlines()]
    stages = {e.get("stage") for e in ev if e["ev"] == "span_start"}
    assert {"planner", "search", "writer", "critic"} <= stages
    assert ev[-1]["ev"] == "run_end"


def test_langchain_handler_nests_tool_and_llm(tmp_path):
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
        lookup.invoke({"q": "abc"}, config={"callbacks": [h], "metadata": {"lane": "item-1"}})
        llm.invoke("hello", config={"callbacks": [h]})
    ev = events(r)
    start = {e["name"]: e for e in ev if e["ev"] == "span_start"}
    assert start["lookup"]["kind"] == "tool" and start["lookup"]["lane"] == "item-1"
    assert any(e["kind"] == "llm" for e in start.values())
    outs = [e["output"] for e in ev if e["ev"] == "span_end"]
    assert "ABC" in outs and "hi" in outs


def test_langchain_handler_starts_own_run(tmp_path, monkeypatch):
    pytest.importorskip("langchain_core")
    from langchain_core.runnables import RunnableLambda

    from tracelight.integrations.langchain import TracelightHandler

    monkeypatch.setenv("TRACELIGHT_DIR", str(tmp_path))
    chain = RunnableLambda(lambda x: x + 1).with_config(run_name="add_one")
    assert chain.invoke(1, config={"callbacks": [TracelightHandler("auto")]}) == 2
    files = list(tmp_path.glob("*/events.jsonl"))
    assert len(files) == 1
    ev = [json.loads(x) for x in files[0].read_text().splitlines()]
    assert ev[0]["name"] == "auto" and ev[-1]["ev"] == "run_end"


def test_openai_instrument_records_llm_span(tmp_path):
    from types import SimpleNamespace

    from tracelight.integrations.openai import instrument

    def create(**kw):
        msg = SimpleNamespace(content="pong", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")],
                               usage=SimpleNamespace(prompt_tokens=5, completion_tokens=1))

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    instrument(client, lane="L")
    with tl.run("oa", dir=tmp_path) as r:
        resp = client.chat.completions.create(model="m", messages=[{"role": "user", "content": "ping"}])
    assert resp.choices[0].message.content == "pong"
    ev = events(r)
    start = next(e for e in ev if e["ev"] == "span_start")
    end = next(e for e in ev if e["ev"] == "span_end")
    assert start["kind"] == "llm" and start["input"][0]["content"] == "ping" and start["lane"] == "L"
    upd = next(e for e in ev if e["ev"] == "span_update")
    assert end["output"] == "pong" and upd["attrs"]["prompt_tokens"] == 5
