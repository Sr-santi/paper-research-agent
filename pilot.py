"""Experiments 14 and 15, from the saved runs: the small model on 12 questions, and what 4 runs per training question can teach. No cost."""
import collections, csv, json

from data import ROOT
from run import ROUNDS

RESULTS = ROOT / "runs" / "results"
read = lambda arch, i, n: json.loads((RESULTS / f"{arch}-{i}-{n}.json").read_text())
mean = lambda v: sum(v) / len(v)


def save(name, rows):
    with (ROOT / "results" / name).open("w", newline="") as f: w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
    for r in rows: print(*(f"{k}={round(v, 5) if isinstance(v, float) else v}" for k, v in r.items()))


def small():
    rows = []
    for i in ROUNDS["small"]:
        s, d = read("small_search", i, 1), [read("parallel", i, n) for n in (1, 2, 3)]
        rows.append({"id": i, "small_alone": s["draft_correct"], "small_searches_deepseek_answers": s["correct"], "deepseek_correct_of_3": sum(r["correct"] for r in d), "small_searches": s["searches"],
                     "deepseek_searches": mean([r["searches"] for r in d]), "small_evidence": s["evidence"], "deepseek_evidence": mean([r["evidence"] for r in d]), "small_usd": s["usd"], "deepseek_usd": mean([r["usd"] for r in d])})
    rows.append({"id": "total", **{k: (sum if k in ("small_alone", "small_searches_deepseek_answers", "deepseek_correct_of_3") else mean)([r[k] for r in rows]) for k in rows[0] if k != "id"}})
    save("small-model.csv", rows)


def training():
    q = collections.defaultdict(list)
    for i in ROUNDS["train"]: q[i.split("-")[0]].append([read("parallel", i, n) for n in (1, 2, 3, 4)])
    q["all"] = [x for v in list(q.values()) for x in v]; rows = []
    for task, v in q.items():
        runs = [r for x in v for r in x]; right = [[r["searches"] for r in x if r["correct"]] for x in v]; some = [s for s in right if s]
        rows.append({"task": task, "questions": len(v), "correct": mean([r["correct"] for r in runs]), "always": sum(len(s) == 4 for s in right), "sometimes": sum(0 < len(s) < 4 for s in right), "never": sum(not s for s in right),
                     # useful to learn from: a right run to copy, and another that is wrong or searches at least 25% more
                     "useful": sum(len(s) < 4 or max(s) >= 1.25 * max(1, min(s)) for s in some), "searches_mean_correct": mean([mean(s) for s in some]), "searches_best_correct": mean([min(s) for s in some]), "usd": mean([r["usd"] for r in runs])})
    save("training-pilot.csv", rows)


if __name__ == "__main__": small(); training()
