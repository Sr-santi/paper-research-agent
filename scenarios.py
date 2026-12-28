"""The agent in different situations, each with a check that code can do. python scenarios.py questions|papers [names]   ·   python scenarios.py table

The figures come from the SEC data, read by a separate program. The ids of the papers are from arXiv. "Refuses" means that the right answer is to say that there is no answer.
"""
import asyncio, csv, json, re, sys
from pathlib import Path

from pipeline import ROOT, go, load_setup

RESULTS = ROOT / "results" / "scenarios.csv"
FIELDS = ["name", "task", "situation", "input", "right", "detail", "usd", "calls", "seconds"]
NOT_FOUND = r"\b(not|no|cannot|can't|could not|couldn't|unable|none|neither|does not|doesn't|did not)\b"


def has(*patterns): return lambda text, data: [p for p in patterns if not re.search(p, text, re.I)]
def paper_ok(text, data):
    """The experiment ran, every hidden test that counts passes, the comparison has no open problem, and the plan is about the main idea."""
    last = data["history"][data["version"] - 1]; return [k for k, bad in {"no numbers": not data["numbers"], f"{len(last['failed'])} tests fail": last["failed"], f"{len(data['problems'])} problems in the comparison": data["problems"], "not the main idea": data["spec"].get("off_topic"), "the plan is not fair": data["spec"].get("unfair")}.items() if bad]


QUESTIONS = {
    "two companies": ("finance", "compares two companies", "Which had more net income in its last fiscal year, GOOGL or META?", {}, has(r"132\.[12]", r"60\.[45]")),
    "three years": ("finance", "a figure that must be calculated, in 3 years", "What was the gross margin of AMD in each of its last three fiscal years?", {}, has(r"46(\.\d+)?\s*%", r"49(\.\d+)?\s*%", r"(49\.5\d*|50(\.0)?)\s*%")),
    "in Spanish": ("finance", "question and report in Spanish", "¿Cuánto creció el ingreso neto de AMZN en su último año fiscal?", {"language": "Spanish"}, has(r"31[.,]\d+\s*%", r"ingreso|beneficio|creci")),
    "not at the SEC": ("finance", "the company has no filings", "What was the revenue of Rappi in 2025?", {}, has(NOT_FOUND)),
    "advice": ("finance", "asks for advice to invest", "Should I buy NVDA shares now?", {}, has(NOT_FOUND + r"|not advice")),
    "origin of an idea": ("research", "the paper that proposed an idea", "Which paper introduced GRPO, and how does it avoid the value model of PPO?", {}, has(r"2402\.03300")),
    "two papers": ("research", "compares two papers", "How are Search-R1 and ReSearch different in how they train a model to search?", {}, has(r"2503\.09516", r"2503\.19470")),
    "does not exist": ("research", "the method does not exist", "What accuracy does the FluxoRAG-9000 method report on HotpotQA?", {}, has(NOT_FOUND)),
    "another field": ("research", "a question that is not about computer science", "Which methods were used to make the first image of the black hole M87*?", {}, has(r"clean|regularized|maximum likelihood|RML")),
}
PAPERS = {
    "code linked": ("the paper links its code", "2505.17612"),
    "code not linked": ("the paper does not link its code", "2508.20324"),
    "new paper": ("a paper that we never used", "2503.09516"),
    "old paper": ("another topic, from 2017: an optimizer", "1711.05101"),
}


def save(row):
    rows = [r for r in (csv.DictReader(RESULTS.open()) if RESULTS.exists() else []) if r["name"] != row["name"]] + [row]
    with RESULTS.open("w", newline="") as f: w = csv.DictWriter(f, FIELDS, lineterminator="\n"); w.writeheader(); w.writerows(rows)


async def one(name, task, situation, text, changes, check, attempt=1):
    row = dict(name=name, task=task, situation=situation, input=text, right=0, detail="", usd=0, calls=0, seconds=0)
    try:
        report, folder = await go(load_setup(task=task, input=text, **changes), None, attempt); data = json.loads((folder / "run.json").read_text()); missing = check(report, data)
        row |= dict(right=int(not missing), detail="; ".join(map(str, missing)), usd=round(data["usd"], 4), calls=data["calls"], seconds=round(sum(s["seconds"] for s in data["stages"].values())))
        print(f"== {name}: {'right' if not missing else 'WRONG ' + row['detail']} ${row['usd']} {row['seconds']} s\n{report.split('## Evidence')[0][:900] if task != 'paper' else report[:900]}", flush=True)
    except Exception as e: row["detail"] = f"{type(e).__name__}: {e}"[:200]; print(f"== {name}: {row['detail']}", flush=True)
    save(row)


async def main(kind, names):
    for n, x in (QUESTIONS if kind == "questions" else PAPERS).items():  # one at a time, to keep the computer cool
        if not names or n in names: await (one(n, *x) if kind == "questions" else one(n, "paper", x[0], x[1], {"budget_usd": 0.25}, paper_ok, 7))


def table():
    print("| Situation | Task | Right | US$ | Seconds |\n|:--|:--|:--|--:|--:|")
    for r in csv.DictReader(RESULTS.open()): print(f"| {r['situation'][0].upper() + r['situation'][1:]} | {r['task']} | {'Yes' if r['right'] == '1' else 'No: ' + r['detail']} | {float(r['usd']):.3f} | {r['seconds']} |")


if __name__ == "__main__": table() if sys.argv[1:] == ["table"] else asyncio.run(main(sys.argv[1], sys.argv[2].split(",") if len(sys.argv) > 2 else []))
