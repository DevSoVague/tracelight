"""A simulated multi-agent research workflow, so the monitor can be tried without wiring anything.

Three questions run in parallel. Each goes planner → search → reader → writer → critic;
the critic sometimes rejects a draft, which sends it back to the writer once.
Delays, retries, a cache hit and a failed tool call are random but plausible.
"""

from __future__ import annotations

import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .core import bind, event, run, span

QUESTIONS = {
    "q1": "Does metformin reduce cancer incidence?",
    "q2": "Which CYP2C19 alleles change clopidogrel response?",
    "q3": "Is APOE e4 causal for late-onset Alzheimer's disease?",
}
STAGES = ["planner", "search", "reader", "writer", "critic", "final"]


def _sleep(lo: float, hi: float, speed: float) -> None:
    time.sleep(random.uniform(lo, hi) / speed)


def _question(lane: str, question: str, speed: float) -> None:
    with span("planner", kind="agent", lane=lane, stage="planner", input=question) as s:
        _sleep(0.6, 1.4, speed)
        plan = ["search PubMed", "search guidelines", "read top 5", "draft answer"]
        s.output(plan).set(badge=f"{len(plan)} steps")

    with span("search", kind="tool", lane=lane, stage="search", input={"query": question, "k": 8}) as s:
        for source in ("pubmed", "guidelines"):
            with span(f"GET {source}", kind="http"):
                if random.random() < 0.3:
                    event("HTTP 429, backing off", level="warn")
                    _sleep(0.5, 0.9, speed)
                    s.set(retries=1)
                _sleep(0.3, 0.8, speed)
        if random.random() < 0.35:
            s.set(badge="cache", cache="hit")
        s.output([f"PMID:{random.randint(20000000, 39999999)}" for _ in range(5)])

    with span("reader", kind="agent", lane=lane, stage="reader") as s:
        with ThreadPoolExecutor(3) as pool:
            def read(i: int) -> None:
                with span(f"read paper {i}", kind="llm"):
                    _sleep(0.4, 1.2, speed)
            list(pool.map(bind(read), range(1, 6)))
        if lane == "q3":
            s.warn("2 of 5 abstracts unavailable")
            s.set(badge="3/5")

    for attempt in (1, 2):
        with span("writer", kind="llm", lane=lane, stage="writer", input={"attempt": attempt},
                  attrs={"model": "demo-model", "attempt": attempt}) as s:
            _sleep(0.8, 1.8, speed)
            s.output(f"Draft {attempt} for: {question} [1][2][3]")
            s.set(prompt_tokens=random.randint(1800, 4200), completion_tokens=random.randint(250, 600))
        with span("critic", kind="agent", lane=lane, stage="critic") as s:
            _sleep(0.4, 0.9, speed)
            rejected = attempt == 1 and random.random() < 0.5
            if rejected:
                s.output({"verdict": "revise", "problems": ["sentence 3 is uncited"]}).status("warn").set(badge="revise")
                continue
            s.output({"verdict": "accept"}).set(badge="accept")
            break

    with span("final", kind="step", lane=lane, stage="final") as s:
        _sleep(0.1, 0.3, speed)
        if lane == "q2" and random.random() < 0.3:
            s.end("error", error="formatter: unexpected citation style")
        else:
            s.output("answer delivered").set(badge="done")


def run_demo(dir: str | Path = "runs", speed: float = 1.0) -> str:
    with run("demo: research agents", dir=dir, stages=STAGES, lanes=list(QUESTIONS),
             lane_labels={k: v[:28] + "…" for k, v in QUESTIONS.items()},
             meta={"workflow": "planner → search → reader → writer ⇄ critic", "model": "demo-model"}) as r:
        with ThreadPoolExecutor(len(QUESTIONS)) as pool:
            futures = [pool.submit(bind(_question), lane, q, speed) for lane, q in QUESTIONS.items()]
            for f in futures:
                try:
                    f.result()
                except Exception:
                    pass
        return r.id


if __name__ == "__main__":
    print(run_demo())
