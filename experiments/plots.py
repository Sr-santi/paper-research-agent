"""Draws the plots of the README and the experiments from results/ and reports/, as SVG files. No package needed.

python experiments/plots.py
"""
import csv, json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "experiments" / "plots"
BLUE, ORANGE, GREY, INK, SOFT, GRID = "#257de0", "#f47230", "#b4b4b4", "#191919", "#666666", "#e4e4e4"
rows = lambda name: list(csv.DictReader((ROOT / "results" / name).open()))


def text(x, y, s, size=15, fill=INK, anchor="start", bold=False): return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}"{" font-weight=\"600\"" if bold else ""}>{escape(str(s))}</text>'
def line(x1, y1, x2, y2, c=GRID, w=1): return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="{w}"/>'
def dot(x, y, c, r=6): return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{c}" stroke="#ffffff" stroke-width="2"/>'
def bar(x, y, w, h, c): return f'<path d="M{x:.1f} {y}h{max(w - 4, 0):.1f}q4 0 4 4v{h - 8}q0 4 -4 4h-{max(w - 4, 0):.1f}z" fill="{c}"/>'


def save(name, w, h, title, sub, parts):
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.svg").write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" role="img" aria-label="{escape(title)}" font-family="Inter,Helvetica,Arial,sans-serif"><rect width="{w}" height="{h}" fill="#ffffff"/>{text(24, 34, title, 20, bold=True)}{text(24, 58, sub, 14, SOFT)}{"".join(parts)}</svg>\n')


def bars(name, title, sub, data, top, show, left=250):
    """One bar per row: (label, value, colour)."""
    p, w = [], 860
    for i, (label, v, c) in enumerate(data):
        y = 84 + i * 36; size = (w - left - 130) * v / top
        p += [text(left - 12, y + 16, label, anchor="end"), bar(left, y, size, 22, c), text(left + size + 8, y + 16, show(v))]
    save(name, w, 100 + 36 * len(data), title, sub, p + [line(left, 78, left, 84 + 36 * len(data) - 8, SOFT)])


def papers():
    """Each point is one seed, because three seeds are too few for an average alone."""
    P = [("2505.17612", "Course paper", "right answers", 1), ("2503.09516", "Search-R1", "right answers", 1), ("2508.20324", "DGPO", "right answers", 1), ("1711.05101", "AdamW", "error, lower is better", .6)]
    p, left, w = [dot(560, 53, BLUE), text(572, 58, "Method", 14), dot(650, 53, ORANGE), text(662, 58, "Baseline", 14)], 230, 860
    for i, (paper, label, unit, top) in enumerate(P):
        d = json.loads((ROOT / "reports" / f"paper-{paper}" / "run.json").read_text()); m, b = (d["numbers"][k] for k in d["spec"]["compare"][:2]); y = 100 + i * 92; X = lambda v: left + (w - left - 60) * v / top
        p += [text(left - 20, y + 18, label, 16, anchor="end", bold=True), text(left - 20, y + 38, unit, 13, SOFT, "end")]
        for t in range(5): v = top * t / 4; p += [line(X(v), y - 8, X(v), y + 42), text(X(v), y + 58, f"{v:.0%}" if top == 1 else f"{v:.2f}", 12, SOFT, "middle")]
        for row, c, r in ((y + 5, BLUE, m), (y + 29, ORANGE, b)):
            p += [line(X(min(r["values"])), row, X(max(r["values"])), row, c, 2), *(dot(X(v), row, c) for v in r["values"])]
    save("papers", w, 100 + 92 * 4, "Four papers: only the course paper shows a gain", "One point per seed, 3 seeds. Tiny synthetic experiments.", p)


def fairness():
    """Hidden tests that fail and fair comparisons, before and after the check."""
    p, w = [], 860
    for x, title, data in ((24, "Hidden tests passed", (("Before", 65, 70), ("After", 88, 89))), (454, "Fair comparisons, by our reading", (("Before", 1, 4), ("After", 3, 4)))):
        p.append(text(x, 96, title, 16, bold=True))
        for i, (label, v, n) in enumerate(data):
            y = 114 + i * 40; full = 230
            p += [text(x, y + 16, label, 15), f'<rect x="{x + 62}" y="{y}" width="{full}" height="22" rx="4" fill="{GRID}"/>', bar(x + 62, y, full * v / n, 22, BLUE if i else GREY), text(x + 62 + full + 10, y + 16, f"{v} of {n}")]
    save("fairness", w, 214, "The fairness check: from 1 to 3 fair comparisons", "The same 4 papers, one run each. First round of Experiment 26.", p)


def search():
    """Accuracy against price: a better design is higher and further to the left."""
    R = rows("comparison-confirm.csv"); w, h, l, b = 860, 470, 80, 400; X = lambda u: l + (w - l - 60) * u / 8; Y = lambda v: b - (b - 90) * (v - .5) / .5; p = []
    for v in (.5, .6, .7, .8, .9, 1): p += [line(l, Y(v), w - 60, Y(v)), text(l - 10, Y(v) + 5, f"{v:.0%}", 13, SOFT, "end")]
    for u in range(0, 9, 2): p.append(text(X(u), b + 22, f"${u}", 13, SOFT, "middle"))
    p.append(text((l + w - 60) / 2, b + 48, "Price of 1,000 questions", 14, SOFT, "middle"))
    for r in R:
        x, y, main = X(1000 * float(r["usd"])), Y(float(r["correct"])), r["name"] == "Parallel search"; label = {"Parallel: 2 runs, AggAgent if they differ": "2 runs, AggAgent if they differ", "AggAgent, 3 parallel runs": "AggAgent, 3 runs"}.get(r["name"], r["name"])
        below = r["name"].startswith("AggAgent"); p += [dot(x, y, BLUE if main else GREY, 8), text(x, y + (30 if below else -16), f"{label}: {float(r['correct']):.1%}", 14, anchor="middle", bold=main)]
    save("search", w, h, "Search: the agent uses parallel search", "100 new questions. Higher is better, and further left is cheaper.", p)


def coding():
    R = [r for r in rows("code-bench.csv")]; n = lambda tool, attempt: sum(int(r["right"]) for r in R if r["tool"] == tool and r["attempt"] == attempt)
    data = [("OpenCode", n("opencode", "2"), GREY), ("Pi", n("pi", "2"), GREY), ("Our loop", n("loop", "2"), GREY), ("Our loop, thinking", n("loop+thinking", "2"), BLUE)]
    bars("coding", "Writing code: thinking helps more than the tool", "Tasks right, out of the same 28. One run each, so 4 tasks more can still be luck (p = 0.125).", data, 28, lambda v: f"{v} of 28")


def money():
    S = {r["item"]: float(r["usd"]) for r in rows("spending.csv") if r["item"] != "total"}
    agent, coding_, small = (sum(v for k, v in S.items() if test(k)) for test in (lambda k: k.startswith("agent:"), lambda k: k.startswith("coding tool"), lambda k: "training questions" in k or k.startswith("small_")))
    total = next(float(r["usd"]) for r in rows("spending.csv") if r["item"] == "total"); data = sorted([("Search designs", total - agent - coding_ - small, BLUE), ("Small model and training data", small, BLUE), ("Coding tools", coding_, BLUE), ("The agent on papers and questions", agent, BLUE)], key=lambda r: -r[1])
    bars("money", f"Where the money went: US${total:.2f} of 8", "Paid calls to the models. The rented GPU is not included.", data, data[0][1], lambda v: f"US${v:.2f}", 290)


if __name__ == "__main__":
    for f in (papers, fairness, search, coding, money): f()
    print("5 plots in", OUT.relative_to(ROOT))
