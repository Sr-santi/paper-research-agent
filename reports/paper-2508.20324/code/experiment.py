"""Synthetic two-step agentic QA: KD cold start + PPO with binary vs selective-KL reward.

Environment (fixed for training, eval and both runs):
  * the policy emits a decision token (THINK or SEARCH);
  * if SEARCH, the environment inserts the retrieved content
        [INFO, ANS_BASE + r]                    (mask 0, external token)
    where r is the answer class the retriever found: r == gold for question classes 0-1
    (good retrieval) and r == gold + 1 mod 4 for question classes 2-3 (the retriever
    returns a systematically off-by-one passage, so the policy has to learn when to
    trust the retrieved content and when to correct it using the question class);
  * the policy then emits the answer token; reward is exact match with gold.
The teacher's answer target is teacher_probs('answer', r) when the rollout searched
(r = the class actually retrieved and observed in the context) and
teacher_probs('answer', None) otherwise, so the teacher target is exactly the
distribution implied by the observed retrieval content in both stages.
"""

import argparse
import copy
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from method import (kl_divergence, teacher_probs, teacher_demo, kd_loss,
                    selective_reward)

BOS, THINK, SEARCH, INFO, ANSWER = 1, 6, 7, 8, 9
N_Q, N_A = 4, 4
VOCAB = 14
BETA = 0.05


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, 16)
        self.gru = nn.GRU(16, 32, batch_first=True)
        self.dec = nn.Linear(32, 2)
        self.ans = nn.Linear(32, N_A)
        self.val = nn.Linear(32, 1)


def decision_step(policy, q):
    """q: LongTensor (B,) -> decision logits and value."""
    q = q.long()
    tok = torch.stack([torch.full_like(q, BOS), 2 + q], dim=1)
    h, _ = policy.gru(policy.emb(tok))
    h = h[:, -1]
    return policy.dec(h), policy.val(h).squeeze(-1)


def answer_step(policy, q, d, r_tok):
    """d: decision action index (0=THINK, 1=SEARCH); r_tok = retrieved answer class."""
    q, d, r_tok = q.long(), d.long(), r_tok.long()
    seqs = []
    for i in range(len(q)):
        s = [BOS, 2 + int(q[i]), SEARCH if int(d[i]) == 1 else THINK]
        if int(d[i]) == 1:
            s += [INFO, 10 + int(r_tok[i])]
        s += [ANSWER]
        seqs.append(s)
    L = max(len(s) for s in seqs)
    tok = torch.zeros(len(q), L, dtype=torch.long)
    last = torch.zeros(len(q), dtype=torch.long)
    for i, s in enumerate(seqs):
        tok[i, :len(s)] = torch.tensor(s)
        last[i] = len(s) - 1
    h, _ = policy.gru(policy.emb(tok))
    h = h[torch.arange(len(q)), last]
    return policy.ans(h), policy.val(h).squeeze(-1)


def kd_loss_torch(logits, t, lambda_kl=1.0):
    """Torch mirror of method.kd_loss (per-row sum, then mean over rows)."""
    prob = F.softmax(logits, -1)
    s = prob.clamp(min=1e-12)
    log_s = torch.log(s)
    log_t = torch.log(t.clamp(min=1e-12))
    ce = -t * log_s
    kl = lambda_kl * t * (log_t - log_s)
    contrib = torch.where(t == 0, torch.zeros_like(ce), ce + kl)
    return contrib.sum(dim=1).mean()


# ---------------------------------------------------------------- environment
def retrieve(q, gold):
    """Answer class contained in the retrieved passage: reliable for q<2, off by one else."""
    q = np.asarray(q)
    gold = np.asarray(gold)
    return np.where(q < N_Q // 2, gold, (gold + 1) % N_A).astype(np.int64)


# ---------------------------------------------------------------- stage 1: KD
def distill(policy, q_all, gold_all, steps=60, batch=64, lr=1e-2):
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    t_dec = torch.tensor(teacher_probs('decision', None), dtype=torch.float32)
    for it in range(steps):
        sl = slice(it * batch, (it + 1) * batch)
        q = torch.tensor(q_all[sl])
        gold = torch.tensor(gold_all[sl])
        r = torch.tensor(retrieve(q_all[sl], gold_all[sl]))
        # demos give the teacher-forced trajectory layout (decision SEARCH, masks)
        demos = [teacher_demo(int(q[i]), int(gold[i]), N_A, 7) for i in range(batch)]
        d = torch.tensor([1 if dm['tokens'][2] == SEARCH else 0 for dm in demos])
        t_ans = torch.tensor(np.stack([teacher_probs('answer', int(r[i]), N_A)
                                       for i in range(batch)]), dtype=torch.float32)
        dec_logits, _ = decision_step(policy, q)
        ans_logits, _ = answer_step(policy, q, d, r)
        loss = kd_loss_torch(dec_logits, t_dec) + kd_loss_torch(ans_logits, t_ans)
        if it == 0:  # sanity check: the torch loss mirrors method.kd_loss exactly
            t_dec_b = np.repeat(t_dec.detach().double().numpy()[None], batch, axis=0)
            num = (kd_loss(F.softmax(dec_logits, -1).detach().double().numpy(),
                           t_dec_b, 1.0)
                   + kd_loss(F.softmax(ans_logits, -1).detach().double().numpy(),
                             t_ans.double().numpy(), 1.0))
            assert abs(float(loss.detach()) - num) < 1e-4, (float(loss.detach()), num)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return policy


# ---------------------------------------------------------------- stage 2: PPO
def rollout(policy, q, gold, r_tok):
    with torch.no_grad():
        dec_logits, v1 = decision_step(policy, q)
        dp = F.softmax(dec_logits, -1)
        d = torch.multinomial(dp, 1).squeeze(1)
        an_logits, v2 = answer_step(policy, q, d, r_tok)
        ap = F.softmax(an_logits, -1)
        a = torch.multinomial(ap, 1).squeeze(1)
        logp_d = F.log_softmax(dec_logits, -1).gather(1, d[:, None]).squeeze(1)
        logp_a = F.log_softmax(an_logits, -1).gather(1, a[:, None]).squeeze(1)
    return {
        'q': q, 'gold': gold, 'd': d, 'a': a, 'r': r_tok,
        'dp': dp, 'ap': ap, 'logp_d': logp_d, 'logp_a': logp_a,
        'v1': v1, 'v2': v2, 'correct': (a == gold),
    }


def rewards(roll, mode, beta=BETA):
    """Per-step rewards at the two generated positions.

    baseline: 1.0 if the answer matched gold, else 0.0, on both steps.
    method:   selective_reward(correct, student_probs, teacher_probs, beta), i.e.
              1.0 on a correct rollout and -beta*KL(student||teacher) otherwise.
    Teacher target at the answer step is teacher_probs('answer', r) where r is the
    class actually retrieved and observed in the context when the rollout searched,
    and teacher_probs('answer', None) when it did not.
    """
    B = len(roll['q'])
    r1 = np.zeros(B)
    r2 = np.zeros(B)
    td = teacher_probs('decision', None)
    for i in range(B):
        corr = bool(roll['correct'][i])
        if mode == 'baseline':
            r1[i] = r2[i] = 1.0 if corr else 0.0
        else:
            searched = int(roll['d'][i]) == 1
            ta = teacher_probs('answer', int(roll['r'][i]) if searched else None, N_A)
            r1[i] = selective_reward(corr, roll['dp'][i].numpy(), td, beta)
            r2[i] = selective_reward(corr, roll['ap'][i].numpy(), ta, beta)
    return torch.tensor(r1, dtype=torch.float32), torch.tensor(r2, dtype=torch.float32)


def gae(r1, r2, v1, v2, gamma=1.0, lam=1.0):
    d2 = r2 - v2
    d1 = r1 + gamma * v2 - v1
    a2 = d2
    a1 = d1 + gamma * lam * a2
    return a1, a2, r1 + gamma * r2, r2


def normalise(x):
    return (x - x.mean()) / (x.std() + 1e-8)


def ppo(policy, mode, q_all, gold_all, iters=80, batch=64, lr=5e-3, clip=0.2,
        epochs=2):
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    for it in range(iters):
        sl = slice(it * batch, (it + 1) * batch)
        q = torch.tensor(q_all[sl])
        gold = torch.tensor(gold_all[sl])
        r = torch.tensor(retrieve(q_all[sl], gold_all[sl]))
        roll = rollout(policy, q, gold, r)
        r1, r2 = rewards(roll, mode)
        a1, a2, ret1, ret2 = gae(r1, r2, roll['v1'], roll['v2'])
        a1n, a2n = normalise(a1), normalise(a2)
        for _ in range(epochs):
            dec_logits, v1 = decision_step(policy, q)
            an_logits, v2 = answer_step(policy, q, roll['d'], r)
            logp_d = F.log_softmax(dec_logits, -1).gather(1, roll['d'][:, None]).squeeze(1)
            logp_a = F.log_softmax(an_logits, -1).gather(1, roll['a'][:, None]).squeeze(1)
            rat_d = torch.exp(logp_d - roll['logp_d'])
            rat_a = torch.exp(logp_a - roll['logp_a'])
            surr_d = torch.minimum(rat_d * a1n, rat_d.clamp(1 - clip, 1 + clip) * a1n)
            surr_a = torch.minimum(rat_a * a2n, rat_a.clamp(1 - clip, 1 + clip) * a2n)
            actor_loss = -(surr_d.sum() + surr_a.sum()) / (2 * batch)
            value_loss = 0.5 * ((v1 - ret1) ** 2).mean() + 0.5 * ((v2 - ret2) ** 2).mean()
            loss = actor_loss + 0.5 * value_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
    return policy


# ---------------------------------------------------------------- evaluation
def evaluate(policy, q_all, gold_all):
    q = torch.tensor(q_all)
    gold = torch.tensor(gold_all)
    r = torch.tensor(retrieve(q_all, gold_all))
    with torch.no_grad():
        dec_logits, _ = decision_step(policy, q)
        d = dec_logits.argmax(1)
        an_logits, _ = answer_step(policy, q, d, r)
        a = an_logits.argmax(1)
    em = float((a == gold).float().mean())
    sr = float((d == 1).float().mean())
    return em, sr


def kl_to_teacher(policy, q_all, gold_all):
    q = torch.tensor(q_all)
    gold = torch.tensor(gold_all)
    roll = rollout(policy, q, gold, torch.tensor(retrieve(q_all, gold_all)))
    td = teacher_probs('decision', None)
    vals = []
    for i in range(len(q_all)):
        searched = int(roll['d'][i]) == 1
        ta = teacher_probs('answer', int(roll['r'][i]) if searched else None, N_A)
        vals.append(kl_divergence(roll['dp'][i].numpy(), td))
        vals.append(kl_divergence(roll['ap'][i].numpy(), ta))
    return float(np.mean(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--runs', type=int, default=5,
                    help='independent PPO runs per mode (same question streams)')
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed + 1)
    n_distill, n_ppo = 60 * 64, 80 * 64
    n_train = n_distill + n_ppo
    q_train = rng.integers(0, N_Q, n_train)
    gold_train = rng.integers(0, N_A, n_train)
    q_eval = rng.integers(0, N_Q, 128)
    gold_eval = rng.integers(0, N_A, 128)
    q_kl = rng.integers(0, N_Q, 256)
    gold_kl = rng.integers(0, N_A, 256)

    torch.manual_seed(args.seed + 10)
    distilled = Policy()
    distill(distilled, q_train[:n_distill], gold_train[:n_distill])
    em0, sr0 = evaluate(distilled, q_eval, gold_eval)
    print(f'distilled (before PPO): em={em0:.4f} search={sr0:.4f}')

    q_ppo, gold_ppo = q_train[n_distill:], gold_train[n_distill:]
    results = {}
    for name, mode in (('method', 'method'), ('baseline', 'baseline')):
        ems, srs, kls = [], [], []
        for run in range(args.runs):
            pol = copy.deepcopy(distilled)
            torch.manual_seed(args.seed + 100 + 1000 * run)
            ppo(pol, mode, q_ppo, gold_ppo)
            em, sr = evaluate(pol, q_eval, gold_eval)
            torch.manual_seed(args.seed + 200 + 1000 * run)
            kl = kl_to_teacher(pol, q_kl, gold_kl)
            ems.append(em)
            srs.append(sr)
            kls.append(kl)
            print(f'  {name} run {run}: em={em:.4f} search={sr:.4f} kl={kl:.4f}')
        results[f'em_{name}'] = float(np.mean(ems))
        results[f'search_rate_{name}'] = float(np.mean(srs))
        results[f'kl_teacher_{name}'] = float(np.mean(kls))
        print(f'{name}: em={np.mean(ems):.4f} search={np.mean(srs):.4f} '
              f'kl={np.mean(kls):.4f}')

    with open('results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
