"""A simulated multi-agent run, shaped like a real research pipeline, to try the monitor.

Shared preparation (setup → scout → grade) proposes three ideas; each idea then goes
through a profile agent and a red-team agent (retrieve → prompt → model → parse →
validate → commit). Model steps stream reasoning and output token by token. One
draft fails validation and is retried; one red-team step fails; a final report closes
the run.
"""

from __future__ import annotations

import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .core import Run, bind, node

IDEAS = {
    "h1": "Airway mucus clearance via TMEM16A potentiation",
    "h2": "IL-33 blockade in former smokers",
    "h3": "Senolytic clearance of alveolar type 2 cells",
}
AGENT_STEPS = {
    "profile": ["retrieve", "prompt", "llm", "parse", "validate", "commit"],
    "redteam": ["retrieve", "prompt", "llm", "parse", "route"],
}
STEPS = [f"{a}_{s}" for a, steps in AGENT_STEPS.items() for s in steps]
MODEL = "demo-model-8b"


def _sleep(lo: float, hi: float, speed: float) -> None:
    time.sleep(random.uniform(lo, hi) / speed)


def _stream(n, text: str, channel: str, speed: float) -> None:
    for word in text.split(" "):
        n.delta(word + " ", channel)
        time.sleep(random.uniform(0.015, 0.05) / speed)


def _model_step(name: str, agent: str, item: str | None, messages: list[dict], reasoning: str, answer: str, speed: float) -> str:
    with node(name, agent=agent, item=item, model=MODEL, messages=messages) as n:
        n.request(messages, model=MODEL, response_format={"type": "json_object"}, temperature=0.2)
        _sleep(0.3, 0.8, speed)
        _stream(n, reasoning, "reasoning", speed)
        _stream(n, answer, "output", speed)
        n.response("stop", {"prompt_tokens": random.randint(1500, 4200), "completion_tokens": len(answer.split()) * 2})
        n.end("Model answered", status="done")
    return answer


def _idea(item: str, title: str, speed: float) -> None:
    # --- profile agent
    with node("profile_retrieve", agent="profile", item=item) as n:
        _sleep(0.4, 1.0, speed)
        docs = [f"PMID:{random.randint(30000000, 39999999)}" for _ in range(random.randint(4, 9))]
        n.log("searched PubMed and trial registries", hits=len(docs))
        n.say(f"I searched for evidence on “{title}” and kept {len(docs)} documents. These are the only sources the model may cite.")
        n.end(f"{len(docs)} documents kept", result={"documents": docs}, badge=f"{len(docs)} docs")
    msgs = [{"role": "system", "content": "You write a target product profile. Cite only the documents given. Answer in JSON."},
            {"role": "user", "content": f"Idea: {title}\nDocuments: {', '.join(docs)}"}]
    with node("profile_prompt", agent="profile", item=item, messages=msgs) as n:
        _sleep(0.1, 0.3, speed)
        n.end(f"Prompt built: {len(msgs)} messages, {sum(len(m['content']) for m in msgs)} characters")
    for attempt in (1, 2):
        answer = ('{"must_haves": ["oral, once daily", "FEV1 benefit ≥ 100 mL at 12 weeks"], '
                  f'"evidence": ["{docs[0]}", "{docs[1]}"], "soc_gap": "no therapy restores mucus clearance"}}')
        _model_step("profile_llm", "profile", item, msgs,
                    f"The user wants a profile for {title}. I should pick must-haves that a clinician would recognise, "
                    "and only cite the documents provided.", answer, speed)
        with node("profile_parse", agent="profile", item=item) as n:
            _sleep(0.05, 0.2, speed)
            n.end("Matches the schema: 2 must-haves", result={"must_haves": 2})
        with node("profile_validate", agent="profile", item=item) as n:
            _sleep(0.1, 0.3, speed)
            if item == "h2" and attempt == 1:
                n.say("One must-have has no supporting document, so I'm sending it back to the model once.")
                n.end("1 quality bar failed: must-have 2 is uncited", status="warn", badge="1 problem")
                msgs = msgs + [{"role": "assistant", "content": answer},
                               {"role": "user", "content": "Revise: must-have 2 cites nothing. Follow the rules."}]
                continue
            n.end("Passes the profile's quality bars", badge="pass")
            break
    with node("profile_commit", agent="profile", item=item) as n:
        _sleep(0.05, 0.15, speed)
        n.end("Saved the product profile")

    # --- red team agent
    with node("redteam_retrieve", agent="redteam", item=item) as n:
        _sleep(0.3, 0.8, speed)
        n.log("checklist: safety signals, failed trials, competitor readouts")
        n.end("Checklist hits: 2 safety signals", badge="2 hits")
    rmsgs = [{"role": "system", "content": "You are a red team. Find the reasons this idea fails. Answer in JSON."},
             {"role": "user", "content": f"Idea: {title}"}]
    with node("redteam_prompt", agent="redteam", item=item, messages=rmsgs) as n:
        n.end("Prompt built")
    verdict = random.choice(["proceed", "revise", "kill"]) if item != "h1" else "proceed"
    _model_step("redteam_llm", "redteam", item, rmsgs,
                "The strongest risk is translation from animal models; second is a competitor in phase 2.",
                f'{{"verdict": "{verdict}", "risks": ["translation", "competitor in phase 2"], "cheapest_test": "ex vivo human tissue assay"}}',
                speed)
    with node("redteam_parse", agent="redteam", item=item) as n:
        _sleep(0.05, 0.2, speed)
        if item == "h3":
            raise ValueError("risk 2 has no kill criterion")
        n.end(f"Verdict: {verdict}")
    with node("redteam_route", agent="redteam", item=item) as n:
        n.end(f"Red team says {verdict.upper()}", badge=verdict)


def run_demo(dir: str | Path = "runs", speed: float = 1.0) -> str:
    with Run("demo: research agents", dir=dir, steps=STEPS,
             meta={"workflow": "setup → scout → grade → (profile → red team) per idea", "model": MODEL}) as r:
        with node("setup") as n:
            _sleep(0.2, 0.4, speed)
            n.end("Run started · disease: COPD · mode: demo")
        scout_msgs = [{"role": "system", "content": "Propose mechanisms with evidence."}, {"role": "user", "content": "Disease: COPD"}]
        _model_step("scout_llm", "scout", None, scout_msgs, "COPD has three under-explored axes: mucus, alarmins, senescence.",
                    '{"mechanisms": ["TMEM16A", "IL-33", "senolytics"]}', speed)
        with node("grade") as n:
            _sleep(0.2, 0.5, speed)
            r.items(list(IDEAS), labels=IDEAS)
            n.say(f"I graded the proposed mechanisms in code: {len(IDEAS)} kept, 1 rejected. Each now goes through profile → red team.")
            n.end(f"{len(IDEAS)} ideas kept", result={"kept": list(IDEAS), "rejected": ["ENaC inhibition: no human data"]})
        with ThreadPoolExecutor(len(IDEAS)) as pool:
            futures = [pool.submit(bind(_idea), item, title, speed) for item, title in IDEAS.items()]
            for f in futures:
                try:
                    f.result()
                except Exception:
                    pass
        with node("report") as n:
            _sleep(0.2, 0.5, speed)
            n.end("Report and workbook saved", result={"report": "runs/<id>/report.md"})
        return r.id


if __name__ == "__main__":
    print(run_demo())
