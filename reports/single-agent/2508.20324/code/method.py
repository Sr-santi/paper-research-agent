"""DGPO: Distillation-Guided Policy Optimization — core mechanism on a tiny synthetic task.

Synthetic agentic-RAG task (made in code, nothing external):
  A question is a pair (x0, z): x0 a "question" symbol, z a "relation" symbol.
  The gold answer is
      f(x0)          if x0 is a regular symbol (the answer is a lookup of x0),
      f(z)           if x0 is an AMBIGUOUS symbol (f(x0) != f(z) there),
  i.e. there is a leaky memorization route (match x0) and a generalizable route
  (match the relation z).  There are C answer classes and V symbols.

  The agent must:
     (1) SEARCH: pick one symbol s in 0..V-1 and receive its class f(s);
     (2) OUTPUT a guess 0..C-1.
  Only searching the right symbol gives the answer, so it has to learn WHICH
  symbol to search from the question tokens.

  Teacher : strong policy: searches the right symbol (x0 or z) and answers right.
  Student : compact, randomly initialised: searches a random symbol, gets a
            nuisance class and guesses (~1/C).

DGPO (the paper's main idea) with its real mechanism:
  Phase 1  cold-start KD : supervised (hard CE + soft KL) on CORRECT teacher
                            trajectories (teacher's search + correct answer).
  Phase 2  RL on the student's OWN trajectories (SGOs), REINFORCE + baseline:
           reward = 1 if the output is correct (free exploration), else
           reward = -beta * KL(pi_theta(trajectory) || pi_teacher(trajectory))
           (selective KL penalty: failed attempts are pulled toward the teacher).
  The baseline = the identical RL loop WITHOUT the selective teacher guidance and
  without cold start (reward 1 if correct else 0), i.e. standard PPO-style RL on
  a compact model.  Same model, data, steps, rollout budget, tuning budget.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

# ------------------------------------------------------------------ world ---
C = 10     # answer classes
V = 100    # symbols
D = 16     # symbol embedding dim
AMBIG = 8  # ambiguous x0 symbols (route = relation z), rest are regular (x0)


def make_world(seed=0, amb=AMBIG):
    rng = np.random.RandomState(seed)
    f = rng.randint(C, size=V)                       # symbol -> class
    amb_syms = rng.choice(V, amb, replace=False) if amb else np.array([], dtype=int)
    src = np.ones(V, dtype=int)                      # 0: use x0, 1: use z
    src[amb_syms] = 1
    return {"f": f, "amb": amb_syms, "src": src}


def make_split(world, n, seed, exclude=None):
    """questions = (x0, z), distinct; those in `exclude` are skipped so that
    train / validation / test never share a question."""
    rng = np.random.RandomState(seed)
    seen = set(tuple(q) for q in (exclude or []))
    qs = []
    while len(qs) < n:
        x0 = int(rng.randint(V)); z = int(rng.randint(V))
        if x0 == z or (x0, z) in seen:
            continue
        if world["f"][x0] == world["f"][z]:
            continue                              # make the two routes differ
        seen.add((x0, z))
        qs.append((x0, z))
    return qs


def gold_symbol(world, qs):
    """Symbol the teacher searches: x0 for regular x0, z for ambiguous x0."""
    return torch.tensor([q[1] if world["src"][q[0]] == 1 else q[0] for q in qs],
                        dtype=torch.long)


def gold_answer(world, qs):
    return torch.tensor(world["f"][gold_symbol(world, qs).numpy()], dtype=torch.long)


# ------------------------------------------------------------------ policy --
class Policy(nn.Module):
    """search head  pi(s|x0,z) over V symbols
       answer head  pi(a|s, r) over C classes, r = class returned by the search
       (the answer head sees the search result r and a one-hot of the search
       symbol; it must copy r, mirroring source referencing in agentic RAG)."""

    def __init__(self, world, hid=64):
        super().__init__()
        self.k1 = nn.Linear(2 * D, hid); self.k2 = nn.Linear(hid, V)
        self.bh1 = nn.Linear(V + C, hid); self.bh2 = nn.Linear(hid, C)
        self.sym = nn.Parameter(torch.randn(V, D) * 0.5)

    def search_logits(self, q):                     # q: [n,2] (x0, z)
        x = torch.cat([self.sym[q[:, 0]], self.sym[q[:, 1]]], -1)
        return self.k2(torch.tanh(self.k1(x)))

    def answer_logits(self, s, r):
        n = s.shape[0]
        one = torch.zeros(n, V); one.scatter_(1, s.view(-1, 1), 1.0)
        rc = torch.zeros(n, C); rc.scatter_(1, r.view(-1, 1), 1.0)
        return self.bh2(torch.tanh(self.bh1(torch.cat([one, rc], -1))))


class Teacher:
    """Frozen teacher: sharp distribution on (search = gold symbol, answer =
    class(gold symbol))."""

    def __init__(self, world, eps=0.05):
        self.w = world; self.eps = eps

    def probs(self, qs):
        gs = gold_symbol(self.w, qs)
        n = len(qs)
        ps = torch.full((n, V), self.eps / V)
        ps.scatter_(1, gs.view(-1, 1), 1.0 - self.eps + self.eps / V)
        cls = torch.tensor(self.w["f"])[gs]
        pa = torch.full((n, C), self.eps / C)
        pa.scatter_(1, cls.view(-1, 1), 1.0 - self.eps + self.eps / C)
        return ps, pa, gs


# ------------------------------------------------------------- utilities ----
def evaluate(pol, qs, world):
    """Greedy rollout+answer accuracy on a list of questions."""
    pol.eval()
    with torch.no_grad():
        q = torch.tensor(qs, dtype=torch.long)
        s = pol.search_logits(q).argmax(-1)
        r = torch.tensor(world["f"])[s]
        pred = pol.answer_logits(s, r).argmax(-1)
        return float((pred == gold_answer(world, qs)).float().mean())


# --------------------------------------------------------- losses/phases -----
def kd_cold_start(pol, teacher, qs, world, epochs=60, lr=1e-2, lam=0.5, seed=0):
    """Phase 1: supervised on CORRECT teacher trajectories (search = gold symbol,
    answer = class(gold symbol)); hard CE + soft KL."""
    torch.manual_seed(seed)
    q = torch.tensor(qs, dtype=torch.long)
    gs = gold_symbol(world, qs)
    cls = torch.tensor(world["f"])[gs]
    psT, paT, _ = teacher.probs(qs)
    opt = torch.optim.Adam(pol.parameters(), lr=lr)
    for _ in range(epochs):
        ls = torch.log_softmax(pol.search_logits(q), -1)
        la = torch.log_softmax(pol.answer_logits(gs, cls), -1)
        loss = (F.nll_loss(ls, gs) + F.nll_loss(la, cls)
                + lam * (F.kl_div(ls, psT, reduction="batchmean")
                         + F.kl_div(la, paT, reduction="batchmean")))
        opt.zero_grad(); loss.backward(); opt.step()
    return pol


def rl_phase(pol, teacher, qs, world, steps=300, bs=64, lr=3e-3,
             teacher_guidance=True, beta=0.3, seed=0):
    """Phase 2: RL on the student's OWN trajectories (SGOs), REINFORCE + a
    per-branch baseline.
       teacher_guidance=False -> plain RL: reward 1 if correct else 0 (baseline)
       teacher_guidance=True  -> DGPO: reward 1 if correct, else
                                  -beta * KL(pi_theta || pi_teacher)
                                  (joint over the sampled trajectory)."""
    torch.manual_seed(seed)
    q_all = torch.tensor(qs, dtype=torch.long)
    opt = torch.optim.Adam(pol.parameters(), lr=lr)
    for step in range(steps):
        idx = torch.randint(len(qs), (bs,))
        q = q_all[idx]
        sub = [qs[i] for i in idx.tolist()]
        gold = gold_answer(world, sub)
        ls = torch.log_softmax(pol.search_logits(q), -1)
        s = torch.distributions.Categorical(logits=ls).sample()
        r = torch.tensor(world["f"])[s]
        la = torch.log_softmax(pol.answer_logits(s, r), -1)
        a = torch.distributions.Categorical(logits=la).sample()
        correct = (a == gold).float()

        if teacher_guidance:
            psT, paT, _ = teacher.probs(sub)
            # teacher's answer distribution evaluated at the state the student saw
            logpaT = torch.log(paT + 1e-12)
            kl_s = (torch.exp(ls) * (ls - torch.log(psT + 1e-12))).sum(-1)
            kl_a = (torch.exp(la) * (la - logpaT)).sum(-1)
            reward = correct - (1.0 - correct) * beta * (kl_s + kl_a)
        else:
            reward = correct

        adv = reward - reward.mean()
        logp = ls.gather(1, s.view(-1, 1)).squeeze(1) + \
               la.gather(1, a.view(-1, 1)).squeeze(1)
        loss = -(adv * logp).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return pol


# ------------------------------------------------------------- interface -----
def make_student(world, seed=0):
    torch.manual_seed(seed)
    return Policy(world)


def train_method(pol, teacher, qs, world, cfg):
    kd_cold_start(pol, teacher, qs, world, epochs=cfg["kd_epochs"],
                  lr=cfg["kd_lr"], seed=cfg.get("seed", 0))
    rl_phase(pol, teacher, qs, world, steps=cfg["rl_steps"], lr=cfg["rl_lr"],
             teacher_guidance=True, beta=cfg["beta"], seed=cfg.get("seed", 0))
    return pol


def train_baseline(pol, qs, world, cfg):
    rl_phase(pol, None, qs, world, steps=cfg["rl_steps"], lr=cfg["rl_lr"],
             teacher_guidance=False, beta=0.0, seed=cfg.get("seed", 0))
    return pol
