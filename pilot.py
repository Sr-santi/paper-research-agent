"""Experiments 14 to 16, from the saved runs: the small model without training, and what repeated runs of training questions can teach. No cost."""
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
    # one run of each design on the same questions; the price of the small model alone is the part of its calls
    ledger = [json.loads(l) for l in (ROOT / "runs" / "ledger.jsonl").open()]; alone = sum(x["usd"] for x in ledger if x["run"].startswith("small_search/") and x["model"].startswith("qwen/")) / len(ROUNDS["small"])
    table = []
    for name, arch, key in (("DeepSeek", "parallel", "correct"), ("Qwen 9B", "small_search", "draft_correct"), ("Qwen 9B searches, DeepSeek answers", "small_search", "correct")):
        runs = [read(arch, i, 1) for i in ROUNDS["small"]]
        table.append({"design": name, "questions": len(runs), "correct": mean([r[key] for r in runs]), **{t: mean([r[key] for r in runs if r["task"] == t]) for t in ("research", "news", "regulatory")}, "searches": mean([r["searches"] for r in runs]), "usd": alone if key == "draft_correct" else mean([r["usd"] for r in runs])})
    save("small-model-designs.csv", table)


def training():
    q = collections.defaultdict(list)
    for i in ROUNDS["train"] + ROUNDS["linked"]: q[i.split("-")[0]].append([read("parallel", i, n) for n in (1, 2, 3, 4)])
    q["easy"] = q["wiki"] + q["regulatory"] + q["news"]; rows = []
    for task, v in q.items():
        runs = [r for x in v for r in x]; right = [[r["searches"] for r in x if r["correct"]] for x in v]; some = [s for s in right if s]
        rows.append({"task": task, "questions": len(v), "correct": mean([r["correct"] for r in runs]), "always": sum(len(s) == 4 for s in right), "sometimes": sum(0 < len(s) < 4 for s in right), "never": sum(not s for s in right),
                     # useful to learn from: a right run to copy, and another that is wrong or searches at least 25% more
                     "useful": sum(len(s) < 4 or max(s) >= 1.25 * max(1, min(s)) for s in some), "searches_mean_correct": mean([mean(s) for s in some]), "searches_best_correct": mean([min(s) for s in some]), "usd": mean([r["usd"] for r in runs])})
    save("training-pilot.csv", rows)


def linked():
    """Questions with 3 or 4 linked facts. Each group compares designs on the same questions with the same number of runs."""
    facts = {q["id"]: q["facts"] for q in json.loads((ROOT / "data" / "train.json").read_text()) if q["task"] == "linked"}; rows = []
    for group, ids, n, designs in (("small or large model", ROUNDS["linked_small"], 2, (("DeepSeek", "parallel"), ("Qwen 9B", "small_alone"))), ("with or without searching", ROUNDS["linked"], 1, (("DeepSeek", "parallel"), ("DeepSeek without searching", "no_search"))),
                                   ("all the runs", ROUNDS["linked"], 4, (("DeepSeek", "parallel"),))):
        for name, arch in designs:
            v = [[read(arch, i, k) for k in range(1, n + 1)] for i in ids]; runs = [r for x in v for r in x]; right = [sum(r["correct"] for r in x) for x in v]
            rows.append({"group": group, "design": name, "questions": len(ids), "runs_per_question": n, "correct": mean([r["correct"] for r in runs]), **{f"{k}_facts": mean([r["correct"] for r in runs if facts[r["id"]] == k]) for k in (3, 4)}, "always": sum(r == n for r in right), "sometimes": sum(0 < r < n for r in right), "never": sum(r == 0 for r in right),
                         **{k: mean([r[k] for r in runs]) for k in ("verified", "searches", "evidence", "calls", "input", "cached", "output", "usd")}})
    save("linked-questions.csv", rows)


if __name__ == "__main__": small(); training(); linked()
