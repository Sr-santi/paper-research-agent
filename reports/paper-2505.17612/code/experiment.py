"""Synthetic single-step lookup experiment: SAG vs first-candidate baseline."""

import argparse
import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from method import baseline_select, sag_select, sample_action_candidates

K = 8            # number of possible keys
D = 10           # feature dimension
N_TRAIN = 400
N_TEST = 300
N_CAND = 8
TEMPERATURE = 0.4
TOP_P = 1.0
LOGIT_SCALE = 0.6
WRONG_KEY_KEEP = 0.7
CORRECT_OBS = '42'


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def true_task_sampler(rng):
    W = rng.normal(scale=LOGIT_SCALE, size=(K, D))
    b = rng.normal(scale=0.1, size=K)
    return W, b


def gen_tasks(rng, W, b, n):
    X = rng.normal(size=(n, D))
    probs = softmax(X @ W.T + b)
    y = np.array([rng.choice(K, p=p) for p in probs])
    return X, y


def run(seed=0):
    rng = np.random.default_rng(seed)
    W, b = true_task_sampler(rng)

    X_train, y_train = gen_tasks(rng, W, b, N_TRAIN)
    clf = LogisticRegression(max_iter=2000)
    clf.fit(X_train, y_train)

    X_test, y_test = gen_tasks(rng, W, b, N_TEST)
    proba = clf.predict_proba(X_test)  # columns are clf.classes_ (all 0..K-1)
    policy_probs = np.zeros((N_TEST, K))
    for j, cls in enumerate(clf.classes_):
        policy_probs[:, int(cls)] = proba[:, j]

    keys = [f'k{i}' for i in range(K)]
    action_strs = [f"lookup('{k}')" for k in keys]

    method_correct = 0
    baseline_correct = 0
    n_valid_total = 0

    for t in range(N_TEST):
        correct = int(y_test[t])
        env = {keys[correct]: CORRECT_OBS}
        for i in range(K):
            if i == correct:
                continue
            if rng.random() < WRONG_KEY_KEEP:
                env[keys[i]] = f'wrong_{keys[i]}_{t}'

        candidates = sample_action_candidates(
            [float(p) for p in policy_probs[t]], action_strs, N_CAND, TEMPERATURE, TOP_P, rng
        )

        sag = sag_select(candidates, env)
        base = baseline_select(candidates, env)
        n_valid_total += sag['n_valid']
        if sag['observation'] == CORRECT_OBS:
            method_correct += 1
        if base['observation'] == CORRECT_OBS:
            baseline_correct += 1

    method_acc = method_correct / N_TEST
    baseline_acc = baseline_correct / N_TEST
    results = {
        'method_accuracy': method_acc,
        'baseline_accuracy': baseline_acc,
        'accuracy_gain': method_acc - baseline_acc,
        'mean_valid_candidates': n_valid_total / N_TEST,
        'n_test': N_TEST,
    }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', type=str, default='results.json')
    args = parser.parse_args()
    results = run(args.seed)
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
