"""AdamW (decoupled weight decay) vs Adam + L2 on an overfitting linear-regression task."""
import argparse
import json

import numpy as np

from method import train_adam_variant, evaluate

DIM = 64
N_TRAIN, N_VAL, N_TEST = 32, 200, 200
STEPS = 400
LR = 0.02
LAMS = [0.0, 0.01, 0.05, 0.1]


def make_data(seed):
    rng = np.random.default_rng(seed)
    w_true = rng.normal(0.0, 1.0, size=DIM) / np.sqrt(DIM)
    noise_std = 0.05

    Xtr = rng.normal(size=(N_TRAIN, DIM))
    ytr = Xtr @ w_true + noise_std * rng.normal(size=N_TRAIN)
    Xva = rng.normal(size=(N_VAL, DIM))
    yva = Xva @ w_true + noise_std * rng.normal(size=N_VAL)
    Xte = rng.normal(size=(N_TEST, DIM))
    yte = Xte @ w_true + noise_std * rng.normal(size=N_TEST)
    return (Xtr, ytr), (Xva, yva), (Xte, yte)


def make_task(X, y):
    n = X.shape[0]

    def task(theta, rng=None):
        r = X @ theta - y
        loss = float(np.mean(r ** 2))
        grad = (2.0 / n) * (X.T @ r)
        return loss, grad

    return task


def make_eval_task(X, y):
    def task(theta):
        r = X @ theta - y
        return float(np.mean(r ** 2)), (2.0 / X.shape[0]) * (X.T @ r)

    return task


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    (Xtr, ytr), (Xva, yva), (Xte, yte) = make_data(args.seed)
    train_task = make_task(Xtr, ytr)
    val_task = make_eval_task(Xva, yva)
    test_task = make_eval_task(Xte, yte)
    theta0 = np.zeros(DIM)

    results = {}
    for side, decoupled in (("method", True), ("baseline", False)):
        best_val, best_lam, best_theta = None, None, None
        for lam in LAMS:
            theta = train_adam_variant(train_task, theta0, STEPS, LR, lam,
                                       decoupled, args.seed)
            val = evaluate(val_task, theta)
            if best_val is None or val < best_val:
                best_val, best_lam, best_theta = val, lam, theta
        test = evaluate(test_task, best_theta)
        results[f"{side}_val_mse"] = float(best_val)
        results[f"{side}_test_mse"] = float(test)
        results[f"{side}_chosen_lam"] = float(best_lam)

    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)

    def fmt(row):
        return "[" + " ".join(f"{v:.4f}" for v in row) + "]"

    fairness = {
        "train": [fmt(row) for row in Xtr],
        "validation": [fmt(row) for row in Xva],
        "test": [fmt(row) for row in Xte],
        "tried": {
            "method": [f"lam={lam}" for lam in LAMS],
            "baseline": [f"lam={lam}" for lam in LAMS],
        },
    }
    with open("fairness.json", "w") as f:
        json.dump(fairness, f)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
