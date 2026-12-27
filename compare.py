"""Every candidate on the same questions, from the saved runs (no paid calls): accuracy, cost, time, and the difference with ReAct."""
import csv, itertools, json, random, sys

from analyze import same
from data import ROOT
from run import ROUNDS

SET = sys.argv[1] if len(sys.argv) > 1 else "architectures"  # or "confirm": fresh questions
IDS, N, BASE = ROUNDS[SET], 3, "react"
NAMES = {"react": "ReAct", "react_verifier": "ReAct + verifier", "parallel": "Parallel search", "codeact": "CodeAct", "react_vectors": "ReAct, vectors",
         "react_both": "ReAct, BM25 + vectors", "agg3": "AggAgent, 3 runs", "agg5": "AggAgent, 5 runs", "parallel_vectors": "Parallel, vectors", "parallel_both": "Parallel, BM25 + vectors",
         "parallel_verifier": "Parallel + verifier", "parallel_vectors_verifier": "Parallel, vectors + verifier", "agg3_parallel": "AggAgent, 3 parallel runs", "clues": "Clue list", "clues_stop": "Clue list + stop rule",
         "parallel_k2": "Parallel, 2 results", "clues_k2": "Clue list, 2 results", "clues_stop_k2": "Clue list + stop rule, 2 results"}


def load(a, n): 
    f = [ROOT / "runs" / "results" / f"{a}-{i}-{n}.json" for i in IDS]
    if not all(p.exists() for p in f): return None
    rows = [json.loads(p.read_text()) for p in f]
    for r in rows:
        seen = {d for l in r["log"] for d in l["docs"]}; used = {str(c.get("doc")) for c in (r["result"] or {}).get("claims") or [] if isinstance(c, dict)}
        r["seen"], r["documents"], r["cited"] = seen, len(seen), len(seen & used)
    if a.startswith("agg"):  # the runs it reads count: their searches and documents, and the slowest one in its time
        source = [load("parallel" if "parallel" in a else "react", k) for k in range(1, int(a[3]) + 1)]
        for i, r in enumerate(rows):
            r["seconds"] += max(s[i]["seconds"] for s in source); r["searches"] += sum(s[i]["searches"] for s in source); r["seen"] = r["seen"].union(*(s[i]["seen"] for s in source))
            r["documents"], r["cited"] = len(r["seen"]), len(r["seen"] & {str(c.get("doc")) for c in (r["result"] or {}).get("claims") or [] if isinstance(c, dict)})
    return rows


def early_stop(a, most=5):
    """Runs until two answers agree, at most five times; averaged over the orders of the saved runs."""
    runs = [load(a, n) for n in range(1, most + 1)]
    if None in runs: return None
    out = []
    for order in list(itertools.permutations(range(most)))[::8]:
        rows = []
        for q in range(len(IDS)):
            seen, usd, sec, searches = [], 0, 0, 0
            for k in order:
                r = runs[k][q]; usd += r["usd"]; sec += r["seconds"]; searches += r["searches"]
                match = next((s for s in seen if same(s, r)), None); seen.append(r)
                if match: break
            rows.append({**(match or seen[0]), "usd": usd, "seconds": sec, "searches": searches, "runs": len(seen)})
        out.append(rows)
    return out


def agree_or_aggregate(a, agg):
    """Two runs; if they agree, stop. If not, a third run and AggAgent over the three. Built from saved runs."""
    runs, finals = [load(a, n) for n in (1, 2, 3)], [x for n in range(1, N + 1) if (x := load(agg, n))]
    if None in runs or not finals: return None
    return [[{**r[0], "usd": r[0]["usd"] + r[1]["usd"], "searches": r[0]["searches"] + r[1]["searches"], "seconds": max(r[0]["seconds"], r[1]["seconds"])} if same(r[0], r[1])
             else {**f, "seconds": max(x["seconds"] for x in r[:2]) + f["seconds"]} for *r, f in zip(*runs, final)] for final in finals]


def main():
    base = [b for n in range(1, N + 1) if (b := load(BASE, n))]; table = []
    todo = [(a, [r for n in range(1, N + 1) if (r := load(a, n))]) for a in NAMES] + [(f"{a} until 2 agree", early_stop(a) or []) for a in ("react", "react_verifier")] + [("Parallel: 2 runs, AggAgent if they differ", agree_or_aggregate("parallel", "agg3_parallel") or [])]
    for a, runs in todo:
        if not runs: continue
        flat = [r for x in runs for r in x]; mean = lambda k, rows=flat: sum(r[k] for r in rows) / len(rows)
        d = [sum(x[i]["correct"] for x in runs) / len(runs) - sum(b[i]["correct"] for b in base) / len(base) for i in range(len(IDS))]
        rng = random.Random(1); boot = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(5000))
        by = {t: mean("correct", [r for r in flat if r["task"] == t]) for t in ("research", "news", "regulatory")}
        table.append({"name": NAMES.get(a, a), "runs": len(flat) if len(runs) <= 5 else 60, "correct": mean("correct"), **by, "usd": mean("usd"), "usd_per_correct": mean("usd") / mean("correct"),
                      "seconds": mean("seconds"), "searches": mean("searches"), "documents": mean("documents"), "cited_share": mean("cited") / max(1e-9, mean("documents")), "model_calls": mean("calls"), "input_tokens": mean("input") + mean("cached"), "cached_share": mean("cached") / max(1, mean("input") + mean("cached")), "output_tokens": mean("output"), "evidence": mean("evidence"), "diff": sum(d) / len(d), "low": boot[125], "high": boot[4875], "errors": sum(bool(r["error"]) for r in flat)})
    table.sort(key=lambda r: -r["correct"])
    print(f"{'':42s} correct research  news  regul.  US$/run  US$/1000 correct  evidence   vs ReAct (95%)        errors")
    for r in table:
        print(f"{r['name']:42s} {r['correct']:6.1%}  {r['research']:6.1%} {r['news']:6.1%} {r['regulatory']:6.1%}  {r['usd']:.4f}   {1000 * r['usd_per_correct']:6.2f}            {r['evidence']:4.0%}    {100 * r['diff']:+5.1f} ({100 * r['low']:+5.1f} to {100 * r['high']:+5.1f})  {r['errors']}")
    with (ROOT / "results" / f"comparison-{SET}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, table[0]); w.writeheader(); w.writerows([{k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()} for r in table])


if __name__ == "__main__": main()
