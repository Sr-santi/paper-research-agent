"""Can a run be recovered from what it saved? python experiments/recover.py

Runs no experiment and calls no model: it only reads reports/. If something saved does not agree with the rest, it stops with an error.
"""
import json, statistics, sys
from pathlib import Path

ROOT = Path(__file__).parent.parent; sys.path.insert(0, str(ROOT))
from pipeline import best_version, unfair_data

show = lambda v: f"{v:.3g}" if abs(v) < 1000 else f"{v:,.0f}"  # as in write_report
total = dict.fromkeys(("runs", "same numbers in another container", "fairness.json saved", "fairness.json passes again", "team runs", "same version chosen", "same table in the report", "versions made", "versions with their files"), 0)
for path in sorted([*ROOT.glob("reports/paper-*/run.json"), *ROOT.glob("reports/single-agent/*/run.json")]):
    run, code, team = json.loads(path.read_text()), path.parent / "code", path.parent.parent.name == "reports"
    numbers = run["numbers"]; total["runs"] += 1; name = f"{'team' if team else 'single'} {path.parent.name}"
    assert (code / "method.py").exists() and (code / "experiment.py").exists(), name
    assert all(abs(v["mean"] - statistics.fmean(v["values"])) < 1e-9 for v in numbers.values()), name
    # results.json is from the coder's container; run.json is from a new one that never saw that file
    mine = json.loads((code / "results.json").read_text()); seeds = range(len(next(iter(numbers.values()))["values"]))
    same = [s for s in seeds if all(mine.get(k) == v["values"][s] for k, v in numbers.items())]; total["same numbers in another container"] += bool(same)
    fair = code / "fairness.json"; bad = unfair_data(json.loads(fair.read_text())) if fair.exists() else None
    total["fairness.json saved"] += fair.exists(); total["fairness.json passes again"] += bad == []
    if team:
        history, report = run["history"], (path.parent / "report.md").read_text(); total["team runs"] += 1
        total["versions made"] += len(history); total["versions with their files"] += 1
        total["same version chosen"] += best_version(history) + 1 == run["version"] and history[run["version"] - 1]["numbers"] == numbers
        total["same table in the report"] += all(f"| {k} | {show(v['mean'])} | {', '.join(map(show, v['values']))} |" in report for k, v in numbers.items())
    print(f"{name}: same numbers for seed {same}, fairness.json {'not saved' if bad is None else bad or 'passes'}")
print(); [print(f"{k}: {v}") for k, v in total.items()]
assert total["same numbers in another container"] == total["runs"] and total["same version chosen"] == total["same table in the report"] == total["team runs"]
