import argparse
import copy
import json

import numpy as np
import torch
import torch.nn as nn

from method import (make_split, retriever, run_rollout, extract_answer,
                    masked_pg_loss, ACTION_TOKENS, RANGES)

VOCAB_OUT = 40
EMB, HID = 16, 32
VOCAB_IN = 2300   # covers every item token (max 2099) as a distinct id
MAX_TURNS = 4
EPS = 0.2
DEVICE_KEYS = (12, 13, 15, 16, 17, 18)


class Policy(nn.Module):
    """Tiny GRU policy. Input embedding covers the full item-token range so
    item tokens are distinct; the output head is over the 40 output ids."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB_IN, EMB)
        self.gru = nn.GRU(EMB, HID, batch_first=True)
        self.head = nn.Linear(HID, VOCAB_OUT)

    def logits_last(self, tokens):
        idx = torch.tensor([[min(int(t), VOCAB_IN - 1) for t in tokens]])
        out, _ = self.gru(self.emb(idx))
        return self.head(out[0, -1])

    def probs(self, tokens):
        with torch.no_grad():
            return torch.softmax(self.logits_last(tokens), -1).numpy()

    def logits_batch(self, seqs):
        width = max(len(s) for s in seqs)
        idx = torch.tensor([[min(int(t), VOCAB_IN - 1) for t in s] +
                            [0] * (width - len(s)) for s in seqs])
        out, _ = self.gru(self.emb(idx))
        return self.head(out[:, -1])


def token_logprobs(policy, tokens, mask):
    """Log-probs the policy assigns to each token it emitted (mask==1)."""
    out = []
    for i, m in enumerate(mask):
        if m != 1:
            continue
        p = torch.softmax(policy.logits_last(tokens[:i]), -1)
        out.append(torch.log(p[tokens[i] % VOCAB_OUT] + 1e-9))
    return out


def warm_start(policy, data, epochs=6, lr=0.01):
    """Supervised copy warm start, IDENTICAL for both arms: given a context
    that ends with a retrieved INFO block, emit the digit carried by the last
    INFO block.  This is the state each arm is in when it samples its answer
    digit, and it uses only the training split and the retriever."""
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    seqs, tgts = [], []
    for ex in data['examples']:
        block = retriever(list(ex['prompt']), data['query_map'])
        # skill 1: with no information retrieved yet, emit SEARCH
        seqs.append(list(ex['prompt']))
        tgts.append(10)
        # skill 2: copy the digit carried by the retrieved INFO block
        tokens = list(ex['prompt']) + block
        seqs.append(tokens)
        tgts.append(tokens[-2])
    # identical states/targets are used for both arms (same code path, same
    # data, no answers involved)
    tgt = torch.tensor(tgts)
    for _ in range(epochs):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(policy.logits_batch(seqs), tgt)
        loss.backward()
        opt.step()
    return policy


def rollout_of(policy, data, ex, mode, seed):
    r = run_rollout(policy.probs, ex['prompt'], retriever, data['query_map'],
                    MAX_TURNS, seed, mode)
    # rule-based exact match on the answer the rollout returned.  Both arms
    # are scored the same way: the rag arm never emits an ANSWER token, so
    # extract_answer() alone would give it zero reward for any behaviour.
    em = extract_answer(r['tokens'])
    pred = em if em != -1 else r['answer']
    ok = r['done'] and pred == ex['answer']
    return r, (1.0 if ok else 0.0)


def evaluate(policy, data, mode, seed):
    hits = 0
    for i, ex in enumerate(data['examples']):
        _, rew = rollout_of(policy, data, ex, mode, seed + i)
        hits += int(rew)
    return hits / max(1, len(data['examples']))


def ppo_objective(new, old, reward, eps):
    """Differentiable PPO clipped surrogate, mirroring masked_pg_loss."""
    obj = sum(new) * 0.0
    for i in range(len(new)):
        ratio = torch.exp(new[i] - old[i])
        clipped = torch.clamp(ratio, 1 - eps, 1 + eps)
        obj = obj + torch.minimum(ratio * reward, clipped * reward)
    return obj / len(new)


def train(policy, data, mode, lr, seed, steps=300, batch=2, group=4,
          eps=EPS):
    """PPO over rollout trajectories with group-relative advantages (the
    paper's GRPO idea): `group` rollouts per prompt, advantage = reward minus
    the group mean, so a prompt whose rollouts all fail gives no gradient.
    logp_old comes from a frozen snapshot of the policy at the start of each
    update; the objective is cross-checked against method.masked_pg_loss."""
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    rng = np.random.RandomState(seed)
    n = len(data['examples'])
    for step in range(steps):
        snap = copy.deepcopy(policy)
        opt.zero_grad()
        for _ in range(batch):
            ex = data['examples'][rng.randint(0, n)]
            rollouts = [rollout_of(policy, data, ex, mode,
                                   seed * 7919 + step * 31 + g)
                        for g in range(group)]
            group_mean = float(np.mean([rew for _, rew in rollouts]))
            for r, reward in rollouts:
                tokens, mask = r['tokens'], r['mask']
                adv = reward - group_mean     # scalar advantage
                if sum(mask) == 0:
                    continue
                new = token_logprobs(policy, tokens, mask)
                with torch.no_grad():
                    old = [x.item() for x in token_logprobs(snap, tokens, mask)]
                obj = ppo_objective(new, old, adv, eps)
                m = [1] * len(new)
                # the contract loss on the same log-probs (the scalar
                # 'reward' it broadcasts is this advantage)
                ref = masked_pg_loss([x.item() for x in new], old, adv, m, eps)
                assert abs(ref - float(obj.detach())) < 1e-5, (ref, float(obj))
                (-obj).backward()
        opt.step()
    return policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    seed = args.seed

    train_data = make_split(seed, 300, 'train')
    val_data = make_split(seed + 1, 100, 'val')
    test_data = make_split(seed + 2, 100, 'test')

    lrs = [0.01, 0.03, 0.05]
    arms = (('method', 'interleaved'), ('baseline', 'rag'))
    settings = {'method': [f'interleaved_lr{l}' for l in lrs],
                'baseline': [f'rag_lr{l}' for l in lrs]}

    val_scores, chosen, configs = {}, {}, {}
    results = {}
    n_steps = 200      # same RL budget (steps, batch, group) for both arms
    warm_epochs = 60
    for arm, mode in arms:
        val_scores[arm] = []
        best = None
        for lr in lrs:
            torch.manual_seed(seed)
            np.random.seed(seed)
            policy = warm_start(Policy(), train_data, epochs=warm_epochs)
            train(policy, train_data, mode, lr, seed, steps=n_steps)
            em = evaluate(policy, val_data, mode, seed + 10000)
            val_scores[arm].append(em)
            configs[f'{arm}_{lr}'] = {
                'mode': mode, 'lr': lr, 'steps': n_steps, 'batch': 8,
                'max_turns': MAX_TURNS, 'eps': EPS, 'warm_start_epochs': warm_epochs, 'group': 4, 'batch': 2,
                'retrievals_per_rollout': ('2 when the policy emits SEARCH '
                                           'twice' if mode == 'interleaved'
                                           else 2),
                'seed': seed,
            }
            if best is None or em > best[1]:
                best = (lr, em, policy)
        lr, em, policy = best
        chosen[arm] = lr
        results[f'{arm}_val_em'] = em
        results[f'{arm}_test_em'] = evaluate(policy, test_data, mode,
                                             seed + 20000)

    with open('results.json', 'w') as f:
        json.dump(results, f, indent=2)

    fairness = {
        'train': [str(ex['prompt']) for ex in train_data['examples']],
        'validation': [str(ex['prompt']) for ex in val_data['examples']],
        'test': [str(ex['prompt']) for ex in test_data['examples']],
        'tried': settings,
        'meta': {
            'seed': seed,
            'split_sizes': {'train': len(train_data['examples']),
                            'validation': len(val_data['examples']),
                            'test': len(test_data['examples'])},
            'item_token_ranges': {k: list(v) for k, v in RANGES.items()},
            'selection': {'method': f'interleaved_lr{chosen["method"]}',
                          'baseline': f'rag_lr{chosen["baseline"]}'},
            'val_em_per_setting': val_scores,
            'shared': ['same Policy class and size', 'same retriever',
                       'same reward (exact match)', 'same masked_pg_loss/PPO '
                       'objective and eps', 'same warm start (copy the last '
                       'INFO value, identical for both arms)',
                       'same training examples, order and seeds'],
            'arm_configs': configs,
            'input_text_is_prompt_tokens_only': True,
        },
    }
    with open('fairness.json', 'w') as f:
        json.dump(fairness, f, indent=2)
    print(json.dumps(results, indent=2))
    print('val per setting', val_scores)


if __name__ == '__main__':
    main()
