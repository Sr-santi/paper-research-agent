"""Core of ToolRL (Qian et al., 2025): reward design for tool-call learning.

Implemented parts:
  * a small synthetic tool-calling task (a query must be turned into one tool
    call: tool name, parameter names, parameter values),
  * the paper's reward: format reward + fine-grained correctness reward
    (tool-name match + parameter-name match + parameter-value match, scaled to
    [-3, 3]) and the coarse (exact-match) correctness reward used as baseline,
  * a tiny stochastic policy over tool calls, trained with GRPO-style updates
    (group-normalised advantages, no KL term).
"""

import functools

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------- task layout
N_INTENTS = 8      # number of distinct user intents
N_TOOLS = 5        # number of available tools
N_ATTRS = 4        # number of query attributes
N_VALUES = 3       # possible values of an attribute / parameter
N_PARAM_POOL = 3   # pool of parameter names
PARAMS_PER_TOOL = 2
IN_DIM = N_INTENTS + N_ATTRS * N_VALUES


def tool_name(i):
    return "tool_%d" % i


def param_name(i):
    return "param_%d" % i


@functools.lru_cache(maxsize=None)
def task_spec(spec_seed=1234):
    """Fixed (hidden) mapping query -> ground-truth tool call."""
    rs = np.random.RandomState(int(spec_seed) % (2 ** 31))
    if N_INTENTS <= N_TOOLS:
        tool_of_intent = [int(t) for t in rs.permutation(N_TOOLS)[:N_INTENTS]]
    else:
        tool_of_intent = [int(t) for t in rs.randint(0, N_TOOLS, size=N_INTENTS)]
    params = [sorted(int(p) for p in rs.choice(N_PARAM_POOL, PARAMS_PER_TOOL, replace=False))
              for _ in range(N_TOOLS)]
    src = rs.randint(0, N_ATTRS, size=(N_TOOLS, PARAMS_PER_TOOL)).tolist()
    return {"tool_of_intent": tool_of_intent, "params": params, "src": src}


def query_text(q):
    """The query as the model sees it (rendering of the one-hot input)."""
    return "intent=%d; attrs=[%s]" % (q[0], ", ".join(str(a) for a in q[1:]))


def encode_query(q):
    v = np.zeros(IN_DIM, dtype=np.float32)
    v[q[0]] = 1.0
    for j, a in enumerate(q[1:]):
        v[N_INTENTS + j * N_VALUES + a] = 1.0
    return v


def target_call(q, spec):
    tool = spec["tool_of_intent"][q[0]]
    names = spec["params"][tool]
    vals = [int(q[1 + spec["src"][tool][j]]) for j in range(PARAMS_PER_TOOL)]
    return {"name": tool_name(tool),
            "params": {param_name(names[j]): vals[j] for j in range(PARAMS_PER_TOOL)}}


# --------------------------------------------------------------------- rewards
def match_score(list1, list2):
    """Paper's match_score: frequency-aware overlap of two lists."""
    if list1 == list2:
        return 1.0
    if not list1 or not list2:
        return 0.0
    c1, c2 = {}, {}
    for x in list1:
        c1[x] = c1.get(x, 0) + 1
    for x in list2:
        c2[x] = c2.get(x, 0) + 1
    inter = sum(min(c1[k], c2[k]) for k in set(c1) & set(c2))
    max_possible = len(list1) + len(list2) - inter
    return inter / max_possible if max_possible > 0 else 0.0


def format_reward(pred):
    """R_format in {0, 1}: structural validity of the produced call."""
    ok = (isinstance(pred.get("name"), str) and isinstance(pred.get("params"), dict)
          and len(pred["params"]) == PARAMS_PER_TOOL)
    return 1.0 if ok else 0.0


def correctness_reward(pred, gt, granularity="fine"):
    """R_correct in [-3, 3] (paper Sec. 3.3 / Sec. 5.3)."""
    if granularity == "coarse":
        exact = pred["name"] == gt["name"] and pred["params"] == gt["params"]
        return 3.0 if exact else -3.0

    gt_keys = set(gt["params"])
    pd_keys = set(pred["params"])
    r_name = match_score([gt["name"]], [pred["name"]])
    if pred["name"] == gt["name"]:
        r_param = match_score(list(gt_keys), list(pd_keys))
        r_value = sum(1.0 for k in gt_keys
                      if k in pd_keys and pred["params"][k] == gt["params"][k])
    else:
        r_param, r_value = 0.0, 0.0
    score = r_name + r_param + r_value
    # S_max = 1 (tool names) + |G| (one param-name term per gt tool) + sum|keys|
    s_max = 1.0 + 1.0 + len(gt_keys)
    return 6.0 * score / s_max - 3.0


def total_reward(pred, gt, granularity="fine"):
    return format_reward(pred) + correctness_reward(pred, gt, granularity)


# ----------------------------------------------------------------------- model
class ToolPolicy(nn.Module):
    """Tiny autoregressive policy: tool name -> param/values, one call per query."""

    def __init__(self, hidden=64):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(IN_DIM, hidden), nn.Tanh(),
                                  nn.Linear(hidden, hidden), nn.Tanh())
        self.tool_head = nn.Linear(hidden, N_TOOLS)
        self.p1_head = nn.Linear(hidden + N_TOOLS, N_PARAM_POOL)
        self.v1_head = nn.Linear(hidden + N_TOOLS + N_PARAM_POOL, N_VALUES)
        self.p2_head = nn.Linear(hidden + N_TOOLS + N_PARAM_POOL, N_PARAM_POOL)
        self.v2_head = nn.Linear(hidden + N_TOOLS + 2 * N_PARAM_POOL, N_VALUES)

    def heads(self, feats):
        h = self.body(feats)
        return h, self.tool_head(h)


def _pick(logits, temperature, generator, greedy):
    logp_all = torch.log_softmax(logits / max(temperature, 1e-6), dim=-1)
    if greedy:
        a = logits.argmax(dim=-1)
    else:
        a = torch.multinomial(logp_all.exp(), 1, generator=generator).squeeze(1)
    return a, logp_all.gather(1, a[:, None]).squeeze(1)


def rollout(policy, feats, group_size=1, temperature=1.0, generator=None, greedy=False):
    """Sample `group_size` tool calls per query; returns sampled indices + log-probs."""
    if not greedy:
        feats = feats.repeat_interleave(group_size, dim=0)
    h, lt = policy.heads(feats)
    tool, lp_t = _pick(lt, temperature, generator, greedy)
    z1 = torch.cat([h, F.one_hot(tool, N_TOOLS).float()], 1)
    p1, lp_p1 = _pick(policy.p1_head(z1), temperature, generator, greedy)
    z2 = torch.cat([z1, F.one_hot(p1, N_PARAM_POOL).float()], 1)
    v1, lp_v1 = _pick(policy.v1_head(z2), temperature, generator, greedy)
    p2, lp_p2 = _pick(policy.p2_head(z2), temperature, generator, greedy)
    z3 = torch.cat([z2, F.one_hot(p2, N_PARAM_POOL).float()], 1)
    v2, lp_v2 = _pick(policy.v2_head(z3), temperature, generator, greedy)
    return {"tool": tool, "p1": p1, "v1": v1, "p2": p2, "v2": v2,
            "logprob": lp_t + lp_p1 + lp_v1 + lp_p2 + lp_v2}


def sample_calls(samples):
    cols = [samples[k].tolist() for k in ("tool", "p1", "v1", "p2", "v2")]
    return [{"name": tool_name(t),
             "params": {param_name(p1): v1, param_name(p2): v2}}
            for t, p1, v1, p2, v2 in zip(*cols)]


# -------------------------------------------------------------------- training
def train_policy(examples, spec, granularity="fine", lr=0.01, temperature=1.0,
                 steps=150, batch_size=16, group_size=12, seed=0, hidden=64):
    """GRPO-style training: sample a group per query, normalise rewards, update."""
    torch.manual_seed(seed)
    feats = torch.tensor(np.stack([encode_query(e["query"]) for e in examples]))
    gts = [e["target"] for e in examples]
    policy = ToolPolicy(hidden)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed + 7)
    n = len(examples)
    for _ in range(steps):
        idx = torch.randint(0, n, (batch_size,), generator=gen)
        out = rollout(policy, feats[idx], group_size, temperature, gen)
        calls = sample_calls(out)
        flat_idx = idx.repeat_interleave(group_size).tolist()
        rewards = torch.tensor(
            [total_reward(calls[i], gts[flat_idx[i]], granularity) for i in range(len(calls))],
            dtype=torch.float32).view(batch_size, group_size)
        adv = (rewards - rewards.mean(1, keepdim=True)) / \
              (rewards.std(1, keepdim=True, unbiased=False) + 1e-6)
        loss = -(adv.reshape(-1).detach() * out["logprob"]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return policy


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def predict_calls(policy, examples):
    feats = torch.tensor(np.stack([encode_query(e["query"]) for e in examples]))
    return sample_calls(rollout(policy, feats, greedy=True))


def accuracy(policy, examples):
    """Task metric: fraction of held-out queries whose whole tool call is exact."""
    preds = predict_calls(policy, examples)
    return float(np.mean([p == e["target"] for p, e in zip(preds, examples)]))
