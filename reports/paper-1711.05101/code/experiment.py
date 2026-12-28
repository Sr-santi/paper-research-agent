"""Synthetic linear regression: decoupled AdamW vs L2-coupled Adam."""
import argparse
import json

import numpy as np

from method import train_model

ALPHA = 0.05
LAMBDA = 0.05
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8
ETA = 1.0
STEPS = 300
N = 64
BATCH = 64
THETA_INIT = [0.0, 0.0]
SEED = 0


def make_data(seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2.0, 2.0, size=N)
    y = 1.0 + 2.0 * x + 0.05 * rng.standard_normal(N)
    return x.tolist(), y.tolist()


def run(seed):
    x, y = make_data(seed)
    w = train_model(x, y, THETA_INIT, STEPS, BATCH, ALPHA, LAMBDA, BETA1, BETA2,
                    EPS, ETA, True, seed)
    b = train_model(x, y, THETA_INIT, STEPS, BATCH, ALPHA, LAMBDA, BETA1, BETA2,
                    EPS, ETA, False, seed)
    return {
        "mse": w["loss"],
        "theta_norm": w["theta_norm"],
        "baseline_mse": b["loss"],
        "baseline_theta_norm": b["theta_norm"],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()
    res = run(args.seed)
    with open("results.json", "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
