"""Tiny linear softmax policy trained with GRPO: fine-grained vs exact correctness reward."""

import argparse
import json

import numpy as np
import torch

from method import exact_correctness, fine_correctness, format_reward, grpo_advantages

# Six latent intents, six fixed tool calls: two tool names, overlapping keys/values.
ACTIONS = [
    {"name": "add", "parameters": {"a": 1, "b": 2}},
    {"name": "add", "parameters": {"a": 1, "c": 9}},
    {"name": "add", "parameters": {"b": 2, "c": 3}},
    {"name": "mul", "parameters": {"a": 1, "b": 2}},
    {"name": "mul", "parameters": {"a": 4, "c": 9}},
    {"name": "mul", "parameters": {"b": 2, "c": 3}},
]
ACTION_TEXTS = [
    "<tool_call>" + json.dumps(a, separators=(",", ":")) + "</tool_call>" for a in ACTIONS
]

LEARNING_RATES = [0.02, 0.05, 0.1]
EPOCHS = 40
BATCH = 32
N_ROLLOUTS = 4
EPS = 0.2
NOISE = 0.35
N_TRAIN, N_VAL, N_TEST = 300, 100, 100


def build_reward_matrices():
    """Reward for (predicted action a, gold intent g), using the real reward functions."""
    fmt = [format_reward(t) for t in ACTION_TEXTS]
    fine = np.zeros((6, 6), dtype=np.float64)
    exact = np.zeros((6, 6), dtype=np.float64)
    for a in range(6):
        for g in range(6):
            text = ACTION_TEXTS[a]
            fine[a, g] = fmt[a] + fine_correctness(text, ACTIONS[g])
            exact[a, g] = fmt[a] + exact_correctness(text, ACTIONS[g])
    return fine, exact


def make_split(rng, n):
    intents = rng.integers(0, 6, size=n)
    x = np.eye(6)[intents] + NOISE * rng.standard_normal((n, 6))
    return x, intents


def make_data(seed):
    rngs = [np.random.default_rng([seed, i]) for i in (0, 1, 2)]
    return [make_split(r, n) for r, n in zip(rngs, (N_TRAIN, N_VAL, N_TEST))]


def train_method(X, y, reward_matrix, lr, init_W, seed=0):
    """Train linear softmax policy with GRPO (clipped surrogate, SGD)."""
    g = torch.Generator().manual_seed(seed)
    Xt = torch.tensor(X, dtype=torch.float64)
    Yt = torch.tensor(y, dtype=torch.long)
    R = torch.tensor(reward_matrix, dtype=torch.float64)
    W = torch.tensor(init_W, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.SGD([W], lr=lr)
    N = X.shape[0]
    for _ in range(EPOCHS):
        perm = torch.randperm(N, generator=g)
        for start in range(0, N, BATCH):
            idx = perm[start:start + BATCH]
            xb, yb = Xt[idx], Yt[idx]
            logp = torch.log_softmax(xb @ W, dim=-1)
            with torch.no_grad():
                actions = torch.multinomial(logp.exp(), N_ROLLOUTS, replacement=True, generator=g)
                rewards = R[actions, yb[:, None]].numpy()  # (B, n)
            adv = np.array([grpo_advantages(list(row)) for row in rewards])
            A = torch.tensor(adv, dtype=torch.float64)
            logp_sel = logp.gather(1, actions)
            ratio = torch.exp(logp_sel - logp_sel.detach())
            surrogate = torch.minimum(ratio * A, torch.clamp(ratio, 1 - EPS, 1 + EPS) * A)
            loss = -surrogate.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return W.detach().numpy()


def accuracy(W, X, y):
    return float(((X @ W).argmax(1) == y).mean())


def input_text(x):
    return "[" + ", ".join(f"{v:.3f}" for v in x) + "]"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    seed = parser.parse_args().seed

    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = make_data(seed)
    fine_mat, exact_mat = build_reward_matrices()

    inits = [np.random.default_rng([seed, 100 + i]).normal(0.0, 0.1, (6, 6))
             for i in range(len(LEARNING_RATES))]

    sides = {"method": fine_mat, "baseline": exact_mat}
    tried = {"method": [], "baseline": []}
    best = {}

    for side, rmat in sides.items():
        best_acc, best_lr, best_W = -1.0, None, None
        for i, lr in enumerate(LEARNING_RATES):
            W = train_method(X_tr, y_tr, rmat, lr, inits[i], seed=seed)
            val_acc = accuracy(W, X_va, y_va)
            tried[side].append(f"learning_rate={lr}")
            if val_acc > best_acc:
                best_acc, best_lr, best_W = val_acc, lr, W
        best[side] = (best_acc, best_lr, best_W)

    results = {
        "method_val_accuracy": best["method"][0],
        "baseline_val_accuracy": best["baseline"][0],
        "method_selected_lr": best["method"][1],
        "baseline_selected_lr": best["baseline"][1],
        "method_test_accuracy": accuracy(best["method"][2], X_te, y_te),
        "baseline_test_accuracy": accuracy(best["baseline"][2], X_te, y_te),
    }

    fairness = {
        "train": [input_text(x) for x in X_tr],
        "validation": [input_text(x) for x in X_va],
        "test": [input_text(x) for x in X_te],
        "tried": tried,
    }

    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
    with open("fairness.json", "w") as f:
        json.dump(fairness, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
