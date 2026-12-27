"""Runs architectures on questions, scores them and saves everything. Example: python run.py pilot"""
import asyncio, csv, itertools, json, math, sys, time, traceback

from agents import ARCHITECTURES, MODE, RESULTS, Chat, Tools, agent, bad_claims, parse
from data import CONFIRM, OUT, ROOT
from llm import RUN, BudgetExceeded, Meter, model
from search import words

CAP = {"react": .03, "rewoo": .03, "react_verifier": .04, "no_search": .01, "agg3": .08, "agg5": .12, "small_search": .06, "small_alone": .06}
KEEP = ["id", "task", "arch", "correct", "verified", "evidence", "searches", "tool_calls", "calls", "input", "cached", "output", "usd", "seconds", "scored_by", "error"]
ROUNDS = {  # question ids; the test split is never here
    "pilot": ["research-1", "research-2", "research-3", "news-1", "regulatory-1"],
    # runs cost about $0.001, so the 16 "decide" questions are extended with 44 from the retrieval pool
    "architectures": [f"{t}-{i + 1}" for t, n in (("research", 8), ("news", 4), ("regulatory", 4)) for i in range(n)]
                     + [f"{t}-r{i + 1}" for t, n in (("research", 22), ("news", 11), ("regulatory", 11)) for i in range(n)],
}
ROUNDS["confirm"] = [f"{t}-c{i + 1}" for t, n in CONFIRM.items() for i in range(n)]
ROUNDS["small"] = [f"{t}-{i + 1}" for t, n in (("research", 6), ("news", 3), ("regulatory", 3)) for i in range(n)]
ROUNDS["train"] = [f"{t}-t{i + 1}" for t, n in (("wiki", 40), ("regulatory", 30), ("news", 30)) for i in range(n)]
ROUNDS["linked"] = [f"linked-t{i + 1}" for i in range(50)]
ROUNDS["linked_small"], ROUNDS["linked_rest"] = ROUNDS["linked"][:20], ROUNDS["linked"][20:]
ROUNDS["linked_speed"] = ROUNDS["linked_rest"] + ROUNDS["linked_small"][:10]
ROUNDS["no_search"] = [i for i in ROUNDS["architectures"] if not i.startswith("regulatory")]  # regulatory is scored by citations


async def correct(q, answer, cited, llm):
    """Exact checks first. The judge model only sees what they cannot decide."""
    if q["answer"] is None: return bool(set(q["gold"]) & cited), "cites the right rule"
    a, gold = " ".join(words(answer)), " ".join(words(q["answer"]))
    if a == gold or answer.strip().lower().rstrip(".") == q["answer"].strip().lower(): return True, "exact"
    if gold in ("yes", "") or q["answer"].lower() in ("yes", "no"): return answer.strip().lower().startswith(q["answer"].lower()), "yes or no"
    verdict = parse(await Chat(agent("judge", llm, 'Decide if the given answer means the same as the correct answer. Small differences in wording or format are fine; a different entity, date or number is not. Reply with one JSON object: {"ok": true or false}')).ask(
        json.dumps({"question": q["question"], "correct_answer": q["answer"], "given_answer": answer}, ensure_ascii=False), 2))
    return bool(verdict and verdict.get("ok") is True), "judge"


async def one(q, arch, attempt=1):
    meter, tools, started = Meter(f"{arch}/{q['id']}", attempt, CAP.get(arch, .03)), Tools(q["task"], MODE.get(arch, "bm25"), RESULTS.get(arch, 3)), time.time()
    RUN.set(meter); llm = model(); result = error = None
    try: result = await ARCHITECTURES[arch](q, llm, tools)
    except BudgetExceeded as e:
        if "project" in str(e): raise
        error = str(e)
    except Exception as e: error = "".join(traceback.format_exception_only(e)).strip()
    return await score(q, arch, attempt, tools, result, error, meter, time.time() - started, llm)


async def score(q, arch, attempt, tools, result, error, meter, seconds, llm):
    """Scores one finished run and saves it. Also used for the runs that come back from a rented GPU."""
    bad = bad_claims(result, tools); answer = str((result or {}).get("answer", ""))
    cited = {str(c.get("doc")) for c in (result or {}).get("claims") or [] if isinstance(c, dict)}
    used = {k: getattr(meter, k) for k in ("usd", "paid_usd", "calls", "saved_calls", "input", "cached", "output")}
    RUN.set(Meter(f"judge/{arch}/{q['id']}", attempt, .01)); ok, how = (await correct(q, answer, cited, llm)) if answer else (False, "no answer")
    draft = None
    if tools.draft:  # small_search: the small model's own answer, scored the same way
        cites = {str(c.get("doc")) for c in tools.draft.get("claims") or [] if isinstance(c, dict)}
        draft = (await correct(q, str(tools.draft.get("answer", "")), cites, llm))[0]
    gold = set(q["gold"])
    row = {"id": q["id"], "task": q["task"], "arch": arch, "attempt": attempt, "correct": ok, "scored_by": how, "verified": ok and not bad, "bad_claims": bad,
           "evidence": len(gold & set(tools.seen)) / len(gold), "searches": sum(l["tool"] == "search" for l in tools.log), "tool_calls": len(tools.log),
           **({"draft_correct": draft} if draft is not None else {}), **used, "seconds": round(seconds, 1), "error": error, "result": result, "log": tools.log}
    (ROOT / "runs" / "results").mkdir(parents=True, exist_ok=True)
    (ROOT / "runs" / "results" / f"{arch}-{q['id']}-{attempt}.json").write_text(json.dumps(row, ensure_ascii=False, indent=1))
    print(f"{arch:15s} {q['id']:13s} {'correct' if ok else 'wrong  '} evidence {row['evidence']:4.0%} tools {row['tool_calls']:2d} calls {row['calls']:2d} ${row['usd']:.4f} {row['seconds']:5.0f}s {'BAD CLAIMS ' + str(len(bad)) if bad else ''} {error or ''}", flush=True)
    return row


def compare(rows, a, b):
    """Paired: only questions where exactly one of the two is correct say anything. Exact two-sided sign test."""
    ok = {(r["arch"], r["id"]): r["correct"] for r in rows}; ids = {r["id"] for r in rows}
    x, y = sum(ok[a, i] and not ok[b, i] for i in ids), sum(ok[b, i] and not ok[a, i] for i in ids); n = x + y
    p = min(1, 2 * sum(math.comb(n, k) for k in range(min(x, y) + 1)) / 2 ** n)
    print(f"only {a} correct: {x}; only {b} correct: {y}; p = {p:.3f}")


def load():
    """Every question by id. The training ones exist only after `python data.py training`."""
    files = [f for f in (OUT / "questions.json", OUT / "train.json") if f.exists()]
    return {q["id"]: q for f in files for q in json.loads(f.read_text())}


async def main(name, archs, parallel=10):
    qs = load()
    gate = asyncio.Semaphore(parallel)
    async def job(i, a):
        async with gate: return await one(qs[i], a)
    rows = []
    for a in archs:  # one after the other, so react_verifier finds react's saved answers
        rows += await asyncio.gather(*(asyncio.create_task(job(i, a)) for i in ROUNDS[name]))
    (ROOT / "results").mkdir(exist_ok=True)
    with (ROOT / "results" / f"{name}.csv").open("w", newline="") as f:  # numbers only: no question or answer text
        w = csv.DictWriter(f, KEEP, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    print(f"\n{'architecture':15s} correct  verified  evidence  searches  US$/run  seconds")
    for a in archs:
        r = [x for x in rows if x["arch"] == a]; mean = lambda k: sum(x[k] for x in r) / len(r)
        print(f"{a:15s} {sum(x['correct'] for x in r)}/{len(r)}      {sum(x['verified'] for x in r)}/{len(r)}       {mean('evidence'):4.0%}      {mean('searches'):4.1f}     {mean('usd'):.4f}   {mean('seconds'):4.0f}")
        print(" " * 15, "  ".join(f"{t} {sum(x['correct'] for x in r if x['task'] == t)}/{sum(x['task'] == t for x in r)}" for t in dict.fromkeys(x["task"] for x in r)))
    for a, b in itertools.combinations(archs, 2): compare(rows, a, b)
    ledger = [json.loads(l) for l in (ROOT / "runs" / "ledger.jsonl").open()]
    print(f"\nspent in the whole project: ${sum(l['usd'] for l in ledger):.4f} of $8; calls without a reported cost: {sum(not l['cost_reported'] for l in ledger)}")


async def repeat(archs, first=2, last=5, file="repeats", ids="architectures", parallel=20):
    """New attempts on the same questions, to separate skill from luck. Rows go to results/{file}.csv."""
    qs = load(); gate = asyncio.Semaphore(parallel)
    async def job(i, a, n):
        async with gate: return await one(qs[i], a, n)
    rows = []
    for a in archs:
        rows += await asyncio.gather(*(asyncio.create_task(job(i, a, n)) for n in range(first, last + 1) for i in ROUNDS[ids]))
    with (ROOT / "results" / f"{file}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, ["attempt", *KEEP], extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    print("done", len(rows))


if __name__ == "__main__":
    if sys.argv[1] == "repeat": asyncio.run(repeat(sys.argv[2:] or ["react", "react_verifier"]))
    elif sys.argv[1] == "candidate": asyncio.run(repeat([sys.argv[2]], 1, 3, sys.argv[2]))
    elif sys.argv[1] == "train": asyncio.run(repeat(["parallel"], 1, 4, "train-parallel", "train", 25))
    elif sys.argv[1] == "linked": asyncio.run(repeat(["parallel"], 1, 4, "linked-parallel", "linked", 25))
    elif sys.argv[1] == "linked_small": asyncio.run(repeat(["small_alone"], 1, 2, "linked-small", "linked_small", 10))
    elif sys.argv[1] == "confirm": asyncio.run(repeat([sys.argv[2]], 1, int(sys.argv[3]), f"confirm-{sys.argv[2]}", "confirm"))
    else: asyncio.run(main(sys.argv[1], sys.argv[2:] or ["react", "rewoo", "react_verifier"]))
