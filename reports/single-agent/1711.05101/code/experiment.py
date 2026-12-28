"""Tiny experiment for decoupled weight decay (AdamW) vs Adam with L2 regularization.

The synthetic task is binary classification with four informative features whose
scales differ strongly (two small-scale, two large-scale) and many large-scale
irrelevant features.  This makes the historical gradient magnitudes differ
across coordinates, which is the situation in which L2 regularization and
decoupled weight decay behave differently for adaptive optimizers.

Adam and AdamW use exactly the same tiny linear model, training data, number
of updates, minibatch order and candidate weight-decay grid.  Each optimizer
chooses its weight-decay value using only the validation split; the test split
is evaluated once, after that choice.
"""

import argparse
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from method import adam_l2_step, adamw_step


D = 60
N_TRAIN = 100
N_VALIDATION = 1000
N_TEST = 1000
NOISE_SCALE = 10.0
LR = 0.005
N_STEPS = 2500
BATCH_SIZE = 32
WEIGHT_DECAYS = [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]


def make_data(seed):
    """Generate fixed synthetic train/validation/test splits."""
    rng = np.random.RandomState(seed)
    n = N_TRAIN + N_VALIDATION + N_TEST
    X = rng.normal(size=(n, D)).astype(np.float32)

    # Two low-gradient informative coordinates, two high-gradient informative
    # coordinates, and the rest high-scale irrelevant coordinates.
    X[:, :2] *= 0.2
    X[:, 2:4] *= 5.0
    X[:, 4:] *= NOISE_SCALE

    logits = 6.0 * X[:, 0] - 6.0 * X[:, 1] + 1.5 * X[:, 2] - 1.5 * X[:, 3]
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-logits))).astype(np.float32)

    tr = slice(0, N_TRAIN)
    va = slice(N_TRAIN, N_TRAIN + N_VALIDATION)
    te = slice(N_TRAIN + N_VALIDATION, n)
    return (X[tr], y[tr]), (X[va], y[va]), (X[te], y[te])


def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X)).squeeze(1)
        pred = (logits > 0).to(torch.float32)
        return float((pred == torch.from_numpy(y)).to(torch.float32).mean().item())


def train_one(X_train, y_train, weight_decay, decoupled, seed):
    """Train the shared tiny model with either Adam+weight-decay or AdamW."""
    torch.manual_seed(seed)
    model = nn.Linear(D, 1)
    params = list(model.parameters())
    m = [torch.zeros_like(p) for p in params]
    v = [torch.zeros_like(p) for p in params]
    step_fn = adamw_step if decoupled else adam_l2_step

    X = torch.from_numpy(X_train)
    y = torch.from_numpy(y_train)
    n = X.shape[0]

    for t in range(1, N_STEPS + 1):
        idx = torch.randint(0, n, (BATCH_SIZE,))
        logits = model(X[idx]).squeeze(1)
        loss = F.binary_cross_entropy_with_logits(logits, y[idx])
        grads = torch.autograd.grad(loss, params)
        with torch.no_grad():
            for i, (p, g) in enumerate(zip(params, grads)):
                p_new, m[i], v[i] = step_fn(
                    p, g, m[i], v[i], t, LR, weight_decay
                )
                p.copy_(p_new)
    model.eval()
    return model


def tune_on_validation(X_train, y_train, X_val, y_val, decoupled, seed):
    """Try the same weight-decay grid; select by validation accuracy only."""
    best_acc = -1.0
    best_model = None
    best_wd = None
    for wd in WEIGHT_DECAYS:
        model = train_one(X_train, y_train, wd, decoupled, seed)
        val_acc = accuracy(model, X_val, y_val)
        if val_acc > best_acc:
            best_acc = val_acc
            best_model = model
            best_wd = wd
    return best_model, best_acc, best_wd


def row_text(row):
    """Exact feature vector as given to the model, without the label."""
    return " ".join(str(v) for v in row.tolist())


def setting_text(wd):
    return f"lr={LR}, weight_decay={wd}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    seed = args.seed

    torch.set_num_threads(1)

    (X_train, y_train), (X_val, y_val), (X_test, y_test) = make_data(seed)

    # Method: Adam with decoupled weight decay (AdamW).
    method_model, method_val_acc, method_wd = tune_on_validation(
        X_train, y_train, X_val, y_val, decoupled=True, seed=seed
    )
    # Baseline: Adam with L2 regularization in the gradient.
    baseline_model, baseline_val_acc, baseline_wd = tune_on_validation(
        X_train, y_train, X_val, y_val, decoupled=False, seed=seed
    )

    # The test split is used exactly once, after both settings are fixed.
    method_test_acc = accuracy(method_model, X_test, y_test)
    baseline_test_acc = accuracy(baseline_model, X_test, y_test)

    results = {
        "seed": seed,
        "method_test_error": 1.0 - method_test_acc,
        "baseline_test_error": 1.0 - baseline_test_acc,
        "method_test_accuracy": method_test_acc,
        "baseline_test_accuracy": baseline_test_acc,
        "method_validation_accuracy": method_val_acc,
        "baseline_validation_accuracy": baseline_val_acc,
        "method_selected_weight_decay": method_wd,
        "baseline_selected_weight_decay": baseline_wd,
        "n_train": N_TRAIN,
        "n_validation": N_VALIDATION,
        "n_test": N_TEST,
        "n_steps": N_STEPS,
        "learning_rate": LR,
    }
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)

    tried_method = [setting_text(wd) for wd in WEIGHT_DECAYS]
    tried_baseline = [setting_text(wd) for wd in WEIGHT_DECAYS]
    fairness = {
        "train": [row_text(row) for row in X_train],
        "validation": [row_text(row) for row in X_val],
        "test": [row_text(row) for row in X_test],
        "tried": {
            "method": tried_method,
            "baseline": tried_baseline,
        },
    }
    with open("fairness.json", "w") as f:
        json.dump(fairness, f)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
