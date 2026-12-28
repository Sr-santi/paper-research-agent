"""Experiment: does DGPO (cold-start distillation + selective teacher guidance in
RL) let a compact (tiny) student learn agentic-RAG style search-and-answer better
than plain RL (baseline = same RL loop, no teacher) ?

Fairness:
  * same world, split and student initialisation for both sides
  * same optimizer / rollout budget (300 RL steps, 64-sample batches)
  * 2 candidates tried per side, each picks its best on VALIDATION only
  * test examples are used once, at the end (accuracy = the compared number)
"""

import json
import sys
import time

import numpy as np
import torch

import method as M

t0 = time.time()
SEED = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 0
N_TRAIN, N_VAL, N_TEST, N_AMB = 3000, 1000, 3000, 8

world = M.make_world(SEED, amb=N_AMB)
train_q = M.make_split(world, N_TRAIN, seed=SEED + 1)
val_q = M.make_split(world, N_VAL, seed=SEED + 2, exclude=train_q)
test_q = M.make_split(world, N_TEST, seed=SEED + 3, exclude=train_q + val_q)
teacher = M.Teacher(world)

BETA = 0.3
SETTINGS = {
    "method": [
        {"kd_epochs": 20, "kd_lr": 1e-2, "rl_steps": 300, "rl_lr": 3e-3, "beta": BETA},
        {"kd_epochs": 40, "kd_lr": 1e-2, "rl_steps": 300, "rl_lr": 1e-3, "beta": BETA},
    ],
    "baseline": [
        {"rl_steps": 300, "rl_lr": 1e-2},
        {"rl_steps": 300, "rl_lr": 3e-2},
    ],
}


def key(x):
    return json.dumps(x, sort_keys=True)


def run(cfg, is_method):
    pol = M.make_student(world, seed=SEED)
    if is_method:
        return M.train_method(pol, teacher, train_q, world, cfg)
    return M.train_baseline(pol, train_q, world, cfg)


# ---- model selection on VALIDATION only ------------------------------------
val, models = {}, {}
for side, is_m in (("method", True), ("baseline", False)):
    val[side] = []
    for cfg in SETTINGS[side]:
        pol = run(cfg, is_m)
        val[side].append(M.evaluate(pol, val_q, world))

best = {s: int(np.argmax(val[s])) for s in val}
pol_m = run(SETTINGS["method"][best["method"]], True)
pol_b = run(SETTINGS["baseline"][best["baseline"]], False)

# ---- test: single held-out split, evaluated once ----------------------------
acc_m = M.evaluate(pol_m, test_q, world)
acc_b = M.evaluate(pol_b, test_q, world)

results = {
    "method_test_acc": acc_m,
    "baseline_test_acc": acc_b,
    "chance": 1.0 / M.C,
    "method_val_acc": float(val["method"][best["method"]]),
    "baseline_val_acc": float(val["baseline"][best["baseline"]]),
    "method_val_tried": [float(v) for v in val["method"]],
    "baseline_val_tried": [float(v) for v in val["baseline"]],
    "seed": SEED,
    "n_train": N_TRAIN, "n_val": N_VAL, "n_test": N_TEST,
    "seconds": time.time() - t0,
}
with open("results.json", "w") as f:
    json.dump(results, f, indent=1)

fairness = {
    "train": [json.dumps(q) for q in train_q],
    "validation": [json.dumps(q) for q in val_q],
    "test": [json.dumps(q) for q in test_q],
    "tried": {s: [key(c) for c in SETTINGS[s]] for s in SETTINGS},
}
with open("fairness.json", "w") as f:
    json.dump(fairness, f, indent=1)

print(json.dumps(results, indent=1))
