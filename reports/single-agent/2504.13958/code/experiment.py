"""Experiment: fine-grained vs coarse reward for tool-call RL (ToolRL main idea).

Both sides use the same task, data split, policy network, optimiser budget and
hyper-parameter grid; the only difference is the correctness reward used inside
the GRPO update: the paper's fine-grained decomposition (tool name + parameter
names + parameter values) vs. a coarse exact-match correctness reward.
Reported number: exact-match accuracy of the whole predicted tool call on the
held-out test queries.
"""

import argparse
import itertools
import json

import numpy as np

import method as M

TRAIN_N, VAL_N, TEST_N = 300, 100, 200
STEPS, BATCH, GROUP = 300, 16, 12
GRID = [{"lr": lr, "temperature": t} for lr in (0.003, 0.01) for t in (0.7, 1.2)]


def build_examples(spec, seed):
    all_q = [(i,) + tuple(a) for i in range(M.N_INTENTS)
             for a in itertools.product(range(M.N_VALUES), repeat=M.N_ATTRS)]
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(all_q))
    need = TRAIN_N + VAL_N + TEST_N
    assert need <= len(all_q), "not enough distinct queries"
    picked = [all_q[k] for k in order[:need]]
    splits = {"train": picked[:TRAIN_N],
              "validation": picked[TRAIN_N:TRAIN_N + VAL_N],
              "test": picked[TRAIN_N + VAL_N:]}
    return {name: [{"query": q, "input": M.query_text(q), "target": M.target_call(q, spec)}
                   for q in qs] for name, qs in splits.items()}


def run_side(granularity, data, spec, seed):
    tried, best = [], None
    for cand in GRID:
        policy = M.train_policy(data["train"], spec, granularity=granularity,
                                lr=cand["lr"], temperature=cand["temperature"],
                                steps=STEPS, batch_size=BATCH, group_size=GROUP, seed=seed)
        val_acc = M.accuracy(policy, data["validation"])
        tried.append(dict(cand, val_acc=round(val_acc, 4)))
        if best is None or val_acc > best[0]:
            best = (val_acc, cand, policy)
    val_acc, cand, policy = best
    test_acc = M.accuracy(policy, data["test"])
    return {"val_acc": val_acc, "test_acc": test_acc, "chosen": cand, "tried": tried}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    spec = M.task_spec(1234 + args.seed)
    data = build_examples(spec, args.seed)

    res = {}
    for side, gran in (("method", "fine"), ("baseline", "coarse")):
        res[side] = run_side(gran, data, spec, args.seed)
        print(side, "chosen", res[side]["chosen"],
              "val_acc %.3f" % res[side]["val_acc"],
              "test_acc %.3f" % res[side]["test_acc"])

    results = {
        "method": "ToolRL fine-grained correctness reward (name+param+value) + GRPO",
        "baseline": "coarse exact-match correctness reward + GRPO",
        "metric": "exact-match accuracy of the full tool call on test queries",
        "method_test_acc": round(res["method"]["test_acc"], 4),
        "baseline_test_acc": round(res["baseline"]["test_acc"], 4),
        "method_val_acc": round(res["method"]["val_acc"], 4),
        "baseline_val_acc": round(res["baseline"]["val_acc"], 4),
        "chance_level": round(1.0 / (M.N_TOOLS * M.N_PARAM_POOL * (M.N_PARAM_POOL - 1)
                                     * M.N_VALUES ** 2), 5),
        "settings": {"train": len(data["train"]), "validation": len(data["validation"]),
                     "test": len(data["test"]), "steps": STEPS, "batch": BATCH,
                     "group": GROUP, "seed": args.seed},
        "candidates": {"method": res["method"]["tried"], "baseline": res["baseline"]["tried"]},
    }
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)

    fairness = {
        "train": [e["input"] for e in data["train"]],
        "validation": [e["input"] for e in data["validation"]],
        "test": [e["input"] for e in data["test"]],
        "tried": {
            side: ["lr=%g,temp=%g" % (c["lr"], c["temperature"]) for c in res[side]["tried"]]
            for side in ("method", "baseline")
        },
    }
    with open("fairness.json", "w") as f:
        json.dump(fairness, f, indent=2)


if __name__ == "__main__":
    main()
