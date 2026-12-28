"""GKD experiment: on-policy student-generated data vs supervised fixed data.

Synthetic task (tiny, CPU-only).  A token sequence y_1..y_T is generated for an
input vector x while an environment state s (S values) advances as
s <- F[s, y].  Given the current state s and the input x, the *task* allows a
pair of tokens A(s, x) out of V; a sequence scores the fraction of positions
whose token is allowed in the state reached at that position.  Errors are
recoverable: every state has allowed tokens, so the model only has to pick one
of them at whatever state it is actually in.

The teacher is an expert policy: it always emits tokens from A(s, x) and returns
its full token-level distribution.  The student is a smaller GRU.

Two ways of using the teacher's feedback, differing ONLY in where the sequences
come from (the GKD student-data fraction lambda):

  method   = on-policy GKD (lambda = 1): sequences sampled by the student itself
  baseline = supervised KD (lambda = 0): sequences of the fixed dataset, i.e. the
             teacher's own token trajectories (the labelled data)

Both use the same student, the same training inputs, the same number of steps,
the same batch size and each picks its own learning rate and divergence on the
validation inputs.  The test score is computed once, at the end.
"""

import argparse
import json

import torch

import method

D, V, S, T = 32, 16, 16, 10          # input dim, vocabulary, env states, length
N_TRAIN, N_VAL, N_TEST = 256, 256, 256
BATCH, STEPS = 64, 800
STUDENT_HIDDEN = 16

GRID = [(lr, div)
        for lr in (3e-3, 1e-2)
        for div in ("forward_kl", "reverse_kl")]


class TaskEnv:
    """The synthetic task: allowed token pair per (x, state) + its transitions."""

    def __init__(self, seed):
        g = torch.Generator().manual_seed(seed)
        hidden = 32
        self.W1 = torch.randn(hidden, D, generator=g) / D ** 0.5
        self.b1 = torch.randn(hidden, generator=g) * 0.5
        self.U = torch.randn(S, hidden, generator=g) * 0.7
        self.W2 = torch.randn(hidden, hidden, generator=g) / hidden ** 0.5
        self.b2 = torch.randn(hidden, generator=g) * 0.5
        self.W3 = torch.randn(V, hidden, generator=g) / hidden ** 0.5
        self.F = torch.randint(0, S, (S, V), generator=g)   # transition table

    def scores(self, x, s):
        h = torch.tanh(x @ self.W1.T + self.b1)
        h = torch.tanh(h @ self.W2.T + self.U[s] + self.b2)
        return h @ self.W3.T                                # [B, V]

    def states(self, y):
        """Environment state before each emitted token: y [B, n] -> s [B, n]."""
        b, n = y.shape
        s = torch.zeros(b, n, dtype=torch.long)
        cur = torch.zeros(b, dtype=torch.long)
        for t in range(n):
            s[:, t] = cur
            cur = self.F[cur, y[:, t]]
        return s

    def _flat(self, x, s):
        b, n = s.shape
        return self.scores(x.unsqueeze(1).expand(-1, n, -1).reshape(-1, D),
                           s.reshape(-1)).view(b, n, V)

    def allowed_scores(self, x, y):
        sc = self._flat(x, self.states(y))
        allowed = torch.zeros_like(sc)
        allowed.scatter_(-1, sc.topk(2, dim=-1).indices, 1.0)
        return sc, allowed.bool()

    # --- teacher: expert policy, token-level distribution for ANY prefix ---
    def __call__(self, x, y):
        sc, allowed = self.allowed_scores(x, y)
        return 5.0 * allowed.float() + sc

    @torch.no_grad()
    def generate(self, x, length):
        y = torch.zeros(x.shape[0], 0, dtype=torch.long)
        for _ in range(length):
            probe = torch.cat([y, torch.zeros(x.shape[0], 1, dtype=torch.long)], 1)
            y = torch.cat([y, self(x, probe)[:, -1].argmax(-1, keepdim=True)], 1)
        return y

    # --- task score of a generated sequence: how many positions obeyed the rule ---
    @torch.no_grad()
    def score(self, x, y):
        sc, allowed = self.allowed_scores(x, y)
        return allowed.gather(-1, y[..., None]).float().mean().item()


def train_student(env, x_train, y_train, lam, lr, div, seed):
    torch.manual_seed(seed)
    student = method.SeqModel(D, V, hidden=STUDENT_HIDDEN, emb=8)
    opt = torch.optim.Adam(student.parameters(), lr=lr)
    n = x_train.shape[0]
    for _ in range(STEPS):
        idx = torch.randint(0, n, (BATCH,))
        loss = method.gkd_loss(student, env, x_train[idx], y_train[idx],
                               lam=lam, divergence=div, length=T)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return student


def rollout_score(student, env, x):
    """Task score of the student's greedy rollout on held-out inputs."""
    return env.score(x, student.generate(x, T, greedy=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    x_train = torch.randn(N_TRAIN, D)
    x_val = torch.randn(N_VAL, D)
    x_test = torch.randn(N_TEST, D)

    env = TaskEnv(seed=args.seed + 1)
    y_train = env.generate(x_train, T)          # the labelled data (teacher paths)

    sides = {"method": 1.0, "baseline": 0.0}
    tried, best_val, test_score, chosen = {}, {}, {}, {}

    for side, lam in sides.items():
        tried[side] = []
        best = None
        for lr, div in GRID:
            student = train_student(env, x_train, y_train, lam, lr, div,
                                    seed=args.seed * 1000 + 7)
            acc = rollout_score(student, env, x_val)
            tried[side].append("lam=%g lr=%g divergence=%s val_score=%.4f"
                               % (lam, lr, div, acc))
            if best is None or acc > best[0]:
                best = (acc, student, lr, div)
        best_val[side] = best[0]
        chosen[side] = "lr=%g divergence=%s" % best[2:]
        # test inputs are used here, once, with the setting chosen on validation
        test_score[side] = rollout_score(best[1], env, x_test)

    def fmt(xs):
        return ["[" + ",".join("%.4f" % v for v in row) + "]" for row in xs.tolist()]

    results = {
        "method_test_score": round(test_score["method"], 4),
        "baseline_test_score": round(test_score["baseline"], 4),
        "method_val_score": round(best_val["method"], 4),
        "baseline_val_score": round(best_val["baseline"], 4),
        "method_setting": chosen["method"],
        "baseline_setting": chosen["baseline"],
    }
    fairness = {
        "train": fmt(x_train),
        "validation": fmt(x_val),
        "test": fmt(x_test),
        "tried": {"method": tried["method"], "baseline": tried["baseline"]},
    }
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
    with open("fairness.json", "w") as f:
        json.dump(fairness, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
