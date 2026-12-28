"""Draws the plots with matplotlib, from results/ and reports/.

uv run --with matplotlib==3.10.7 python experiments/plots.py
"""
import csv, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "experiments" / "plots"
BLUE, ORANGE, GREY, INK, SOFT, GRID = "#257de0", "#f47230", "#b4b4b4", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": SOFT, "axes.labelcolor": SOFT, "text.color": INK,
                     "xtick.color": SOFT, "ytick.color": INK, "axes.titlelocation": "left", "axes.titlesize": 12, "axes.titleweight": "bold", "grid.color": GRID, "axes.axisbelow": True, "figure.constrained_layout.use": True})
rows = lambda name: list(csv.DictReader((ROOT / "results" / name).open()))


def save(fig, name): OUT.mkdir(exist_ok=True); fig.savefig(OUT / f"{name}.png", dpi=160, metadata={"Software": None}); plt.close(fig)


def bars(name, title, data, show, xlabel, top=None):
    """One horizontal bar per row: (label, value, colour)."""
    fig, ax = plt.subplots(figsize=(8.6, .5 * len(data) + 1.3)); labels, values, colours = zip(*data)
    drawn = ax.barh(labels, values, color=colours, height=.6); ax.bar_label(drawn, [show(v) for v in values], padding=5); ax.invert_yaxis()
    ax.set(title=title, xlabel=xlabel, xlim=(0, top or max(values) * 1.15)); ax.grid(axis="x"); ax.tick_params(length=0); ax.spines["bottom"].set_visible(False); save(fig, name)


def papers():
    """The bar is the average and each point is one of the 3 repeats, because 3 are too few for an average alone."""
    P = [("2505.17612", "Agent distillation", "right answers", 100, "uses\nthe tool", "answers\nwithout it"), ("2503.09516", "Search-R1", "right answers", 100, "decides when\nto search", "2 searches\nat the start"), ("2508.20324", "DGPO", "right answers", 100, "teacher\nguides it", "only right\nor wrong"), ("1711.05101", "AdamW", "error (lower is better)", 1, "AdamW", "Adam with L2")]
    fig, axes = plt.subplots(1, 4, figsize=(12, 4.3))
    for ax, (paper, label, unit, scale, method, baseline) in zip(axes, P):
        d = json.loads((ROOT / "reports" / f"paper-{paper}" / "run.json").read_text()); top = 100 if scale == 100 else .6
        for x, (key, c) in enumerate(zip(d["spec"]["compare"][:2], (BLUE, ORANGE))):
            v = d["numbers"][key]; points = [scale * n for n in v["values"]]; mean = scale * v["mean"]
            ax.bar(x, mean, color=c, width=.62, alpha=.85); ax.scatter([x - .12, x, x + .12], points, color=INK, s=22, zorder=3, edgecolor="white", linewidth=.8)
            ax.text(x, max(points) + top * .03, f"{mean:.1f}%" if scale == 100 else f"{mean:.3f}", ha="center", weight="bold")
        ax.set(title=label, xticks=(0, 1), ylim=(0, top), ylabel=unit); ax.set_xticklabels((f"Method:\n{method}", f"Baseline:\n{baseline}"), fontsize=9.5); ax.grid(axis="y"); ax.tick_params(length=0)
        if scale == 100: ax.yaxis.set_major_formatter("{x:.0f}%")
    save(fig, "papers")


def fairness():
    """One row per paper, so the reader sees which comparison changed and why. The labels are our reading, in experiments/agent.md."""
    R = [("Search-R1", (0, "The final questions were\nalso in the training"), (1, "The final questions are new")),
         ("AdamW", (0, "Both sides had to use the same\nsetting, a bad one for the method"), (1, "Each side chooses\nits own best setting")),
         ("DGPO", (1, "Same training and new questions"), (1, "Same training and new questions")),
         ("Agent distillation", (0, "The baseline had\nan easier task"), (0, "The tool gave the answer\nto the method"))]
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    for y, (paper, *cells) in enumerate(R):
        ax.text(-.04, y, paper, ha="right", va="center", weight="bold")
        for x, (fair, why) in enumerate(cells):
            ax.barh(y, .97, left=x, height=.86, color="#cfe2fa" if fair else "#e6e6e6")
            ax.text(x + .04, y - .2, "✓ Fair" if fair else "✗ Not fair", va="center", weight="bold"); ax.text(x + .04, y + .15, why, va="center", fontsize=10)
    for x, title in enumerate(("Before the check: 1 of 4 fair", "With the check: 3 of 4 fair")): ax.text(x, -.62, title, weight="bold", fontsize=12)
    ax.set(xlim=(-.42, 2), ylim=(3.5, -.85)); ax.axis("off"); save(fig, "fairness")


def search():
    """A better design is higher and further to the left."""
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); short = {"Parallel: 2 runs, AggAgent if they differ": "Two runs, and a judge if they differ", "AggAgent, 3 parallel runs": "Three runs and a judge", "ReAct": "One search at a time (ReAct)", "Parallel search": "Several searches at once (our choice)"}
    for r in rows("comparison-confirm.csv"):
        x, y, main = 1000 * float(r["usd"]), 100 * float(r["correct"]), r["name"] == "Parallel search"; below = r["name"].startswith("AggAgent")
        ax.scatter(x, y, s=110, color=BLUE if main else GREY, zorder=3); ax.annotate(f"{short[r['name']]}\n{y:.1f}%", (x, y), (0, -12 if below else 12), textcoords="offset points", ha="center", va="top" if below else "bottom", weight="bold" if main else "normal")
    ax.set(xlim=(0, 9), ylim=(50, 100), xlabel="Price of 1,000 questions", ylabel="Right answers"); ax.xaxis.set_major_formatter("US${x:.0f}"); ax.yaxis.set_major_formatter("{x:.0f}%"); ax.grid(axis="y"); save(fig, "search")


def coding():
    R = rows("code-bench.csv"); n = lambda tool: sum(int(r["right"]) for r in R if r["tool"] == tool and r["attempt"] == "2")
    bars("coding", "", [("OpenCode", n("opencode"), GREY), ("Pi", n("pi"), GREY), ("Our simple tool", n("loop"), GREY), ("Our simple tool,\nand the model thinks first", n("loop+thinking"), BLUE)], lambda v: f"{v} of 28", "Coding tasks solved, out of the same 28", 28)


def money():
    S = {r["item"]: float(r["usd"]) for r in rows("spending.csv")}; total = S.pop("total")
    agent, tools, small = (sum(v for k, v in S.items() if test(k)) for test in (lambda k: k.startswith("agent:"), lambda k: k.startswith("coding tool"), lambda k: "training questions" in k or k.startswith("small_")))
    bars("money", "", sorted([("Comparing search designs", total - agent - tools - small, BLUE), ("Studying a small model", small, BLUE), ("Comparing coding tools", tools, BLUE), ("The agent on papers\nand questions", agent, BLUE)], key=lambda r: -r[1]), lambda v: f"US${v:.2f}", f"US$ paid for the models: {total:.2f} in total")


if __name__ == "__main__":
    for f in (papers, fairness, search, coding, money): f()
    print("5 plots in", OUT.relative_to(ROOT))
