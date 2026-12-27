"""Reads the saved runs (no paid calls): stability per question, the verifier's effect, and what voting would give."""
import itertools, json, random
from collections import Counter

from data import ROOT
from run import ROUNDS
from search import words

N = 5
R = {(a, i, n): json.loads((ROOT / "runs" / "results" / f"{a}-{i}-{n}.json").read_text())
     for a in ("react", "react_verifier") for i in ROUNDS["architectures"] for n in range(1, N + 1)}
IDS = ROUNDS["architectures"]


def same(a, b):
    """Two answers match when one contains all the words of the other. Regulatory answers match when they cite a rule in common."""
    if a["task"] == "regulatory":
        cites = [{str(c.get("doc")) for c in (r["result"] or {}).get("claims") or [] if isinstance(c, dict)} for r in (a, b)]; return bool(cites[0] & cites[1])
    x, y = (set(words(str((r["result"] or {}).get("answer", "")))) for r in (a, b)); return bool(x and y and (x <= y or y <= x))


def vote(rows):
    """Most common answer; answers match when one contains all the words of the other. Ties go to the first."""
    groups = []
    for r in rows:
        w = set(words(str((r["result"] or {}).get("answer", "")))) 
        if not w: continue
        g = next((g for g in groups if w <= g[0] or g[0] <= w), None)
        if g: g[1].append(r)
        else: groups.append((w, [r]))
    if not groups: return False
    best = max(groups, key=lambda g: len(g[1]))[1]
    return sum(r["correct"] for r in best) * 2 > len(best)


def main():
    for a in ("react", "react_verifier"):
        k = {i: sum(R[a, i, n]["correct"] for n in range(1, N + 1)) for i in IDS}
        print(f"\n{a}: {sum(k.values())}/{N * len(IDS)} correct ({sum(k.values()) / N / len(IDS):.1%}), per attempt {[sum(R[a, i, n]['correct'] for i in IDS) for n in range(1, N + 1)]}")
        print(f"  US$/run {sum(r['usd'] for (x, *_), r in R.items() if x == a) / N / len(IDS):.4f}, tool calls {sum(r['tool_calls'] for (x, *_), r in R.items() if x == a) / N / len(IDS):.1f}, errors {sum(bool(r['error']) for (x, *_), r in R.items() if x == a)}")
        for t in ("research", "news", "regulatory"):
            v = [k[i] for i in IDS if i.startswith(t)]
            print(f"  {t:11s} {sum(v) / N / len(v):4.0%}  always {sum(x == N for x in v):2d}  sometimes {sum(0 < x < N for x in v):2d}  never {sum(x == 0 for x in v):2d}")

    d = [sum(R["react_verifier", i, n]["correct"] - R["react", i, n]["correct"] for n in range(1, N + 1)) / N for i in IDS]
    pairs = Counter((R["react", i, n]["correct"], R["react_verifier", i, n]["correct"]) for i in IDS for n in range(1, N + 1))
    rng = random.Random(1); mean = sum(d) / len(d)
    p = sum(abs(sum(x * rng.choice((1, -1)) for x in d) / len(d)) >= abs(mean) - 1e-12 for _ in range(20000)) / 20000
    boot = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(5000))
    print(f"\nverifier: fixed {pairs[False, True]}, broke {pairs[True, False]}; difference {mean:+.1%} (95% {boot[125]:+.1%} to {boot[4875]:+.1%}), p = {p:.3f} (by question)")

    # Regulatory is scored by its citations, so there is no single answer to vote on.
    V = [i for i in IDS if not i.startswith("regulatory")]
    for a in ("react", "react_verifier"):
        for m in (1, 3, 5):
            combos = list(itertools.combinations(range(1, N + 1), m))
            print(f"{a:15s} vote of {m}: {sum(vote([R[a, i, n] for n in c]) for i in V for c in combos) / len(combos) / len(V):.1%}   at least one correct: {sum(any(R[a, i, n]['correct'] for n in c) for i in V for c in combos) / len(combos) / len(V):.1%}   (research + news, {len(V)} questions)")


if __name__ == "__main__": main()
