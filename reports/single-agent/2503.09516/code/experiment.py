import argparse, json, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import method as M

# ----------------------------------------------------------------------------
# Two-hop lookup QA over a synthetic corpus (all data generated in code).
#
#   Input:  [ entity_token(e), partner_token(p) ]   -- p is an irrelevant
#           question-wording token; there are N_ENT*N_PARTNER distinct inputs.
#   World:  e --search--> mid(f(e)) --search--> answer(g(f(e))).
#   Search: query token in the ENTITY range returns the mid token of f(e);
#           query token in the MID range returns the answer token.
#   top-k = 3: the useful document comes first and two distractors follow, so
#           the model must read the inserted <information> block, select the
#           useful token and search again.
#
# Method vs baseline: same model, same data, same interleaved rollout, same
# outcome reward, same number of training steps.  Only difference: the method
# applies retrieved-token loss masking (paper Sec. 3.1/5.4); the baseline
# computes the loss over the inserted document tokens as well.
# ----------------------------------------------------------------------------
ANSWER, SEARCH, INFOM, PAD = 0, 1, 2, 3
N_PARTNER, N_ENT, N_ANS = 50, 20, 20
P_BASE = 4
E_BASE = P_BASE + N_PARTNER              # entity tokens (also search keys)
M_BASE = E_BASE + N_ENT                  # mid-hop tokens (first search result)
A_BASE = M_BASE + N_ENT                  # answer tokens (second search result)
V = A_BASE + N_ANS
TOPK = 3
MAX_TURNS = 3
MAX_NEW = 14


def make_world(seed):
    rng = random.Random(seed)
    f = {}
    for e in range(N_ENT):
        nxt = rng.randrange(N_ENT)
        while nxt == e:
            nxt = rng.randrange(N_ENT)
        f[e] = nxt
    g = {x: A_BASE + rng.randrange(N_ANS) for x in range(N_ENT)}
    return f, g


def make_splits(world, seed):
    """All N_ENT*N_PARTNER (entity, partner) pairs, split without overlap."""
    rng = random.Random(seed)
    pairs = [(e, p) for e in range(N_ENT) for p in range(N_PARTNER)]
    rng.shuffle(pairs)
    n = len(pairs)
    train = pairs[: int(0.65 * n)]
    val = pairs[int(0.65 * n): int(0.825 * n)]
    test = pairs[int(0.825 * n):]
    f, g = world

    def ex(pair):
        e, p = pair
        return {"e": e, "p": p, "f": f[e], "g": g[f[e]]}
    return [ex(x) for x in train], [ex(x) for x in val], [ex(x) for x in test]


def make_search_fn(world, seed=0):
    f, g = world
    rng = random.Random(seed + 999)

    def search(queries):
        out = []
        for q in queries:
            qs = q.split()
            last = int(qs[-1]) if qs else -1
            if E_BASE <= last < E_BASE + N_ENT:              # entity -> mid
                e = last - E_BASE
                useful = M_BASE + f[e]
                dis = [M_BASE + x for x in range(TOPK - 1)]
                dis = [d for d in dis if d != useful]
                out.append([useful] + dis)
            elif M_BASE <= last < M_BASE + N_ENT:            # mid -> answer
                mid = last - M_BASE
                useful = g[mid]
                dis = [A_BASE + x for x in range(TOPK - 1)]
                dis = [d for d in dis if d != useful]
                out.append([useful] + dis)
            else:                                            # bad query
                out.append([M_BASE + rng.randrange(N_ENT)]
                           + [M_BASE + x for x in rng.sample(range(N_ENT), TOPK - 1)])
        return out
    return search


class Policy(nn.Module):
    def __init__(self, h=128):
        super().__init__()
        self.emb = nn.Embedding(V + 1, h)
        self.gru = nn.GRU(h, h, batch_first=True)
        self.head = nn.Linear(h, V)

    def forward(self, ids):
        y, _ = self.gru(self.emb(ids.clamp(max=V)))
        return self.head(y)


def prompt(ex):
    return [E_BASE + ex["e"], P_BASE + ex["p"]]


def run_episode(policy, exs, search_fn, sample, generator=None, temp=1.0):
    ctx = [prompt(ex) for ex in exs]
    roll = M.rollout(policy, ctx, search_fn, max_turns=MAX_TURNS,
                     topk=TOPK, max_new=MAX_NEW, sample=sample,
                     temperature=temp, generator=generator)
    return ctx, roll


def score(roll, exs):
    """Outcome reward: the token immediately before the <answer> marker must
    equal the gold answer token.  Substring matching is NOT enough."""
    out = []
    for i, ex in enumerate(exs):
        s = roll["seq"][i]
        ok = 1.0 if (ANSWER in s and s.index(ANSWER) > 0
                     and s[s.index(ANSWER) - 1] == ex["g"]) else 0.0
        out.append(ok)
    return out


def evaluate(policy, exs, search_fn):
    with torch.no_grad():
        _, roll = run_episode(policy, exs, search_fn, sample=False)
    return float(np.mean(score(roll, exs)))


def train(policy, ref, exs, search_fn, use_mask=True, lr=1e-3, steps=300,
          batch=32, kl_coef=0.05, seed=0, temp=1.0):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    rng, g = random.Random(seed), torch.Generator().manual_seed(seed)
    for _step in range(steps):
        sel = [exs[rng.randrange(len(exs))] for _ in range(batch)]
        ctx, roll = run_episode(policy, sel, search_fn, sample=True,
                                generator=g, temp=temp)
        adv = M.group_advantage(score(roll, sel))
        rows, pos, tgt, msk, grp = [], [], [], [], []
        for j in range(len(sel)):
            full = ctx[j] + roll["seq"][j]
            gm = [1] * len(ctx[j]) + roll["gen_mask"][j]
            for t in range(len(full) - 1):
                rows.append(j); pos.append(t); tgt.append(full[t + 1])
                msk.append(gm[t + 1] if use_mask else 1)
                grp.append(j)
        fulls = [ctx[j] + roll["seq"][j] for j in range(len(sel))]
        L = max(len(f) for f in fulls)
        inp = torch.full((len(sel), L), PAD, dtype=torch.long)
        for j, f_ in enumerate(fulls):
            inp[j, :len(f_)] = torch.tensor(f_, dtype=torch.long)
        lg, rlg = policy(inp), ref(inp)
        r, p_, t = torch.tensor(rows), torch.tensor(pos), torch.tensor(tgt)
        loss = M.masked_policy_gradient_loss(
            lg[r, p_], t, torch.tensor(msk, dtype=torch.float32),
            adv[torch.tensor(grp)], ref_logits=rlg[r, p_].detach(), kl_coef=kl_coef)
        opt.zero_grad(); loss.backward(); opt.step()
    return policy


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    world = make_world(100 + a.seed)
    search_fn = make_search_fn(world, seed=a.seed)
    train_ex, val_ex, test_ex = make_splits(world, seed=7 + a.seed)

    lrs = [3e-4, 1e-3, 3e-3]
    results = {}
    for name, use_mask in [("method", True), ("baseline", False)]:
        best_val, best_lr, best_policy, tried = -1.0, None, None, []
        for lr in lrs:
            torch.manual_seed(a.seed)
            ref = Policy(); ref.eval()
            p = Policy(); p.load_state_dict(ref.state_dict())
            train(p, ref, train_ex, search_fn, use_mask=use_mask, lr=lr, seed=a.seed)
            v = evaluate(p, val_ex, search_fn)
            tried.append({"lr": lr, "val": round(v, 4)})
            if v > best_val:
                best_val, best_lr, best_policy = v, lr, p
        results[name] = {"val": best_val, "lr": best_lr,
                         "test": evaluate(best_policy, test_ex, search_fn),
                         "tried": tried}
        print(name, "val", round(best_val, 3), "test", round(results[name]["test"], 3),
              "lr", best_lr, tried)

    json.dump({"method_acc": results["method"]["test"],
               "baseline_acc": results["baseline"]["test"],
               "method_val": results["method"]["val"],
               "baseline_val": results["baseline"]["val"]},
              open("results.json", "w"), indent=2)

    def txt(ex):
        return f"entity_token={E_BASE + ex['e']} partner_token={P_BASE + ex['p']}"
    fair = {"train": [txt(e) for e in train_ex],
            "validation": [txt(e) for e in val_ex],
            "test": [txt(e) for e in test_ex],
            "tried": {"method": lrs, "baseline": lrs}}
    json.dump(fair, open("fairness.json", "w"), indent=2)


if __name__ == "__main__":
    main()
