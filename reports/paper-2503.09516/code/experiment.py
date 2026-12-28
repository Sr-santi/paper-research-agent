"""Compare GRPO outcome-reward training vs oracle search-using SFT.

Both arms share the task, the seed-dependent initial weights, the number of
gradient steps, the rollout function (sample_episode), the retrieved-token mask
(is_model) and the learning rate; only the training signal differs.
"""

import argparse
import json
import time

from method import run_arm

LR = 0.8  # shared SGD lr for the tiny model (GRPO gradients are ~100x smaller)


def evaluate(base_seed: int, n_seeds: int, **kw) -> dict:
    seeds = [base_seed + i for i in range(n_seeds)]
    rows = []
    for s in seeds:
        r_grpo = run_arm(s, 'grpo', **kw)
        r_sft = run_arm(s, 'sft', **kw)
        rows.append({
            'seed': s,
            'method_em': r_grpo['em'],
            'baseline_em': r_sft['em'],
            'method_train_reward': r_grpo['train_reward'],
            'baseline_train_reward': r_sft['train_reward'],
        })

    def mean(key):
        return float(sum(r[key] for r in rows) / len(rows))

    out = {
        'method_em': mean('method_em'),
        'baseline_em': mean('baseline_em'),
        'method_train_reward': mean('method_train_reward'),
        'baseline_train_reward': mean('baseline_train_reward'),
    }
    out['em_gain'] = float(out['method_em'] - out['baseline_em'])
    out['chance_em'] = 1.0 / 12.0
    out['n_seeds'] = len(rows)
    out['seeds'] = seeds
    out['lr'] = kw.get('lr', 0.05)
    out['per_seed'] = rows
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0, help='base seed')
    ap.add_argument('--n_seeds', type=int, default=20)
    ap.add_argument('--steps', type=int, default=30)
    ap.add_argument('--group_size', type=int, default=4)
    ap.add_argument('--lr', type=float, default=LR)
    args = ap.parse_args()
    t0 = time.time()
    res = evaluate(args.seed, args.n_seeds, steps=args.steps,
                   group_size=args.group_size, lr=args.lr)
    res['seconds'] = round(time.time() - t0, 2)
    with open('results.json', 'w') as f:
        json.dump(res, f, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != 'per_seed'},
                     indent=2))


if __name__ == '__main__':
    main()
