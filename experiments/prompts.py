"""Writes PROMPTS.md from the code, so the registered prompts are the ones that ran. Free: no model is called. Run from the repo root: python -m experiments.prompts"""
import asyncio, inspect, json

import agents, run
from llm import RUN, Meter

seen = {}
def record(name, llm, instruction, tools=()):
    seen.setdefault((case, name), (instruction, [t for t in tools])); return name
class FakeChat:
    def __init__(self, name): self.name = name
    async def ask(self, text, turns=0):
        if self.name == "planner": return json.dumps({"steps": [{"id": "E1", "tool": "search", "input": "a b"}, {"id": "E2", "tool": "extract", "input": "#E1"}]})
        if self.name in ("verifier", "judge"): return '{"ok": false, "gaps": ["x"]}'
        return json.dumps({"answer": "x", "claims": [{"claim": "c", "doc": "n0", "quote": quote}]})
agents.agent = run.agent = record; agents.Chat = run.Chat = FakeChat
quote = " ".join(agents.collection("news").get("n0")["text"].split()[20:32])
Q = {"id": "news-1", "task": "news", "question": "?", "answer": "zzz"}


async def main():
    global case
    for case in ("react", "react_verifier", "rewoo", "parallel", "clues", "clues_stop", "codeact", "agg3", "no_search"):
        RUN.set(Meter(case)); await agents.ARCHITECTURES[case](Q, None, agents.Tools("news"))
    case = "scoring"; await run.correct(Q, "x", set(), None)
    out = ["# Prompts\n\nThe exact instructions of every agent, written from the code by `experiments/prompts.py`. The examples use the news card. The other cards are below.\n\n## Task cards\n"]
    out += [f"- **{k}:** {v}" for k, v in agents.CARDS.items()]
    done = set()
    for (c, name), (text, tools) in seen.items():
        if (name, text) in done: continue
        done.add((name, text)); out.append(f"\n## {name}" + (f" ({c})" if c != name else "") + f"\n\n```text\n{text}\n```")
        for t in tools: out.append(f"\nTool `{t.__name__}{inspect.signature(t)}`:\n\n```text\n{inspect.getdoc(t)}\n```")
    (agents.ROOT / "experiments" / "PROMPTS.md").write_text("\n".join(out) + "\n"); print(len(done), "prompts")


asyncio.run(main())
