"""Offline checks with a fake API: no key, no internet, no cost. Run: python test_all.py"""
import asyncio, io, json, pickle, tempfile, tomllib
from pathlib import Path

import httpx2 as httpx

import agents, llm
from agents import Tools, bad_claims, parse
from data import NumbersOnly
from sandbox import Sandbox
from llm import RUN, BudgetExceeded, Meter, Transport, model
from search import one_per_origin

ROOT = Path(__file__).parent


class Fake(httpx.AsyncBaseTransport):
    def __init__(self, reply, status=200): self.reply, self.status, self.sent = reply, status, []
    async def handle_async_request(self, r):
        body = json.loads(await r.aread()); self.sent.append((str(r.url), dict(r.headers), body))
        if self.status != 200: return httpx.Response(self.status, json={"error": {"type": "x", "message": "m"}})
        c = self.reply(body)
        return httpx.Response(200, json={"id": "m", "type": "message", "role": "assistant", "model": "m", "content": c, "stop_sequence": None,
            "stop_reason": "tool_use" if c[0]["type"] == "tool_use" else "end_turn", "usage": {"input_tokens": 10, "cache_read_input_tokens": 5, "output_tokens": 5, "cost": 0.001}})


def text(x): return [{"type": "text", "text": x if isinstance(x, str) else json.dumps(x)}]
def setup(reply, status=200, **k): f = Fake(reply, status); t = Transport(tempfile.mkdtemp(), f, **k); return f, t, model(t)


doc = Tools("news").c.get("n0"); quote = " ".join(doc["text"].split()[20:32])
good = {"answer": "yes", "claims": [{"claim": "c", "doc": "n0", "quote": quote}]}
Q = {"id": "x", "task": "news", "question": "Is it?"}


async def empty_answers():
    """A model that thinks until its limit gets one more chance, without thinking. Any other error stays an error."""
    c = agents.Chat(agents.agent("x", setup("ok")[2], "", (), 6000)); budget = lambda: c.runner.agent.generate_content_config.thinking_config.thinking_budget; seen = []
    async def fails(text, turns):
        seen.append(budget())
        if len(seen) == 1: raise RuntimeError("MAX_TOKENS: no content")
        return "done"
    c._ask = fails; assert await c.ask("q") == "done" and seen == [6000, 0] and budget() == 6000
    async def broken(text, turns): raise RuntimeError("LlmCallsLimit")
    c._ask = broken
    try: await c.ask("q"); assert False
    except RuntimeError as e: assert "LlmCallsLimit" in str(e)


async def main():
    await empty_answers()
    # react: one tool call, then the answer; every request goes through the pinned provider
    def reply(b):
        if "You check an answer" in json.dumps(b.get("system")): return text({"ok": False, "gaps": ["more"]} )
        if "You plan how" in json.dumps(b.get("system")): return text({"steps": [{"id": "E1", "tool": "search", "input": "amazon deals"}, {"id": "E2", "tool": "extract", "input": "what is #E1"}]})
        if not b.get("tools") or any("tool_result" in json.dumps(m) for m in b["messages"]): return text(good)
        return [{"type": "tool_use", "id": "t1", "name": "search", "input": {"query": "amazon cyber monday deals"}}]
    for name, calls in (("react", 2), ("react_verifier", 4), ("rewoo", 3)):
        f, t, m = setup(reply); meter = Meter(name); RUN.set(meter); tools = Tools("news")
        assert await agents.ARCHITECTURES[name](Q, m, tools) == good, name
        assert meter.calls == len(f.sent) == calls and tools.seen, (name, meter.calls)
        url, headers, body = f.sent[0]
        assert url == "https://openrouter.ai/api/v1/messages" and headers["authorization"] == "Bearer test" and "x-api-key" not in headers
        assert body["provider"] == llm.PROVIDER and body["thinking"] == {"type": "disabled"}
        # saved answers: the same run again costs nothing; a second attempt is a new one
        RUN.set(again := Meter(name)); await agents.ARCHITECTURES[name](Q, m, Tools("news")); assert len(f.sent) == calls and again.paid_usd == 0 and again.usd > 0
        RUN.set(Meter(name, attempt=2)); await agents.ARCHITECTURES[name](Q, m, Tools("news")); assert len(f.sent) == 2 * calls
        assert abs(Transport(t.folder).spent - .001 * 2 * calls) < 1e-9  # the ledger survives a restart
    # both caps stop the run before the money is spent
    for k, meter in (({"project_cap": .0005}, Meter("a")), ({}, Meter("a", cap=.0005))):
        f, t, m = setup(reply, **k); RUN.set(meter)
        try: await agents.react_only(Q, m, Tools("news")); raise AssertionError("no cap")
        except BudgetExceeded: assert not f.sent
    # an error is not saved and not charged
    f, t, m = setup(reply, 400); RUN.set(Meter("a"))
    try: await agents.react_only(Q, m, Tools("news")); raise AssertionError("no error")
    except Exception as e: assert "no error" not in str(e)
    assert t.spent == 0 and not list((t.folder / "llm").glob("*.json"))

    # parallel search: one call, several searches; CodeAct: one call, code that searches
    def once(name, args): return lambda b: text(good) if not b.get("tools") or any("tool_result" in json.dumps(m) for m in b["messages"]) else [{"type": "tool_use", "id": "t1", "name": name, "input": args}]
    f, t, m = setup(once("search_many", {"queries": ["amazon deals", "nfl odds"]})); RUN.set(Meter("p")); tools = Tools("news")
    assert await agents.parallel(Q, m, tools) == good and tools.used == 1 and len(tools.log) == 2
    f, t, m = setup(once("python", {"code": "print(sorted(search('amazon deals')[0]))"})); RUN.set(Meter("c")); tools = Tools("news")
    assert await agents.codeact(Q, m, tools) == good and len(tools.log) == 1 and "passage" in json.dumps(f.sent[-1][2]["messages"])
    # small_search: the small model searches with its own provider, DeepSeek only reads
    f, t, m = setup(once("search_many", {"queries": ["amazon deals", "nfl odds"]})); RUN.set(Meter("s")); tools = Tools("news")
    assert await agents.small_search(Q, m, tools) == good == tools.draft and [b["model"] for _, _, b in f.sent] == [llm.SMALL, llm.SMALL, llm.MODEL]
    assert [b["provider"] for _, _, b in f.sent] == [llm.SMALL_PROVIDER] * 2 + [llm.PROVIDER] and not f.sent[2][2].get("tools") and "passage" in json.dumps(f.sent[2][2]["messages"])
    # a model on our own GPU: local address, no key, thinking set by the chat template, nothing in the ledger
    import gpu; f = Fake(once("search_many", {"queries": ["amazon deals", "nfl odds"]})); RUN.set(meter := Meter("g")); m = gpu.local("some/model", True, f)
    assert await agents.parallel(Q, m, Tools("news")) == good and meter.calls == 2 and f.sent[0][0].startswith("http://127.0.0.1:8000/")
    assert f.sent[0][2]["chat_template_kwargs"] == {"enable_thinking": True} and "thinking" not in f.sent[0][2] and "provider" not in f.sent[0][2]
    # clue list: searches carry their clue; the stop rule accepts only real quotes and then refuses to search
    f, t, m = setup(once("search_clues", {"queries": ["amazon deals", "nfl odds"], "clue_numbers": [1, 2]})); RUN.set(Meter("cl")); tools = Tools("news", k=2)
    assert await agents.clues(Q, m, tools) == good and [l["clue"] for l in tools.log] == [1, 2] and all(len(l["docs"]) <= 2 for l in tools.log)
    f, t, m = setup(once("search_missing", {"queries": ["amazon deals"], "clue_numbers": [1], "total_clues": 2})); RUN.set(Meter("cs")); tools = Tools("news")
    assert await agents.clues_stop(Q, m, tools) == good and tools._missing() == [1, 2]
    assert "error" in await tools.settle(1, "n0", "words that are not there") and (await tools.settle(1, "n0", quote))["missing_clues"] == [2]
    assert "settled" in (await tools.search_missing(["a b"], [1], 2))["error"] and "next" in await tools.settle(2, "", "") and "Every clue" in (await tools.search_missing(["a b"], [2], 2))["error"]
    # the sandbox: state stays, no network, no files, limits, and the host only answers two calls
    async with Sandbox(Tools("news"), seconds=8, searches=2) as box:
        assert await box.run("x = 41") == "(nothing was printed)" and (await box.run("print(x + 1)")).strip() == "42"
        assert "Error" in await box.run("import urllib.request as u; u.urlopen('http://1.1.1.1', timeout=2)")
        assert "Read-only" in await box.run("open('/x', 'w')") and "ZeroDivisionError" in await box.run("1/0")
        assert "unknown call" in await box.run("ask = search.__globals__['ask']; ask('delete', 1)")
        assert "no searches left" in await box.run("search('a b'); search('c d')")
        assert [x.strip() for x in await asyncio.gather(*(box.run(f"print({i})") for i in range(5)))] == list("01234")  # several blocks at once
        assert "restarted" in await box.run("while True: pass") and "NameError" in await box.run("print(x)")
        assert "restarted" in await box.run("y = 'a' * 10**9")


asyncio.run(main())
class Evil:
    def __reduce__(self): return (print, ("code ran",))
try: NumbersOnly(io.BytesIO(pickle.dumps(Evil()))).load(); raise AssertionError("pickle not blocked")
except pickle.UnpicklingError: pass
tools = Tools("news")
assert not bad_claims(good, tools) and bad_claims({"answer": "yes", "claims": [{"claim": "c", "doc": "n0", "quote": "words that are not there at all"}]}, tools)
assert bad_claims(None, tools) and bad_claims({"answer": "x", "claims": []}, tools) and bad_claims({"answer": "x", "claims": [{"doc": "zzz", "quote": "a b c"}]}, tools)
assert parse('text {"a": {"ok": 1}} then {"answer": "b"} end') == {"answer": "b"} and parse("none") is None
long = " ".join(f"word{i}" for i in range(80)); hit = lambda d, t, date: {"doc": d, "title": "", "url": "", "date": date, "text": t}
merged = one_per_origin([hit("copy", long + " extra", "2023-02-02"), hit("origin", long, "2023-01-01"), hit("other", "a completely different text about something else", "")])
assert [m["doc"] for m in merged] == ["origin", "other"] and merged[0]["copies"] == 1
if (ROOT / "data" / "train.json").exists():  # training questions never repeat a test one
    assert not {q["question"] for q in json.loads((ROOT / "data" / "train.json").read_text())} & {q["question"] for q in json.loads((ROOT / "data" / "questions.json").read_text())}
qs = json.loads((ROOT / "data" / "questions.json").read_text()); ids = [q["question"] for q in qs]; assert len(ids) == len(set(ids))  # no question in two splits
lock = tomllib.loads((ROOT / "uv.lock").read_text()); assert not [p for p in lock["package"] if p["name"] == "litellm"]
print("all checks passed")
