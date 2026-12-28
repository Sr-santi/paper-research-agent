"""Toy implementation of "Agent Distillation" (Kang et al., 2025).

The paper distills reason-act-observe trajectories of a large LLM agent
(retrieval / code tools) into a small language model, instead of distilling
static chain-of-thought traces.  Everything is shrunk to something that trains
in seconds on a CPU.

Synthetic task: a question is a triple of numbers (a, b, c), tokens 0..49,
where c is the id of the record that is asked about.

  * a < 8 and b < 8: the answer is a*b.  A student can learn this from its
    weights alone; no tool is needed.
  * otherwise: the answer is in a knowledge base and is found by an
    *interactive* retrieval chain: v = KB[(a, b, c)]; while v < STOP the agent
    must call the tool again with KB[(v, b, c)]; the first value >= STOP is the
    answer.  All questions of train / validation / test are distinct, so these
    facts cannot be memorised and the test facts are never seen in training.

The question does not say which case it is, and an observation does not say
whether it is the last hop: the student has to learn when to call the tool.

Teacher: an oracle agent that solves every training question.  It produces
  * agent trajectories:  <question> CALL a b c <obs v1> CALL v1 b c <obs v2> ... ans EOS
    where the observations (returned by the tool) are *not* trained on, exactly
    as in Eq. 4 of the paper, and
  * chain-of-thought traces: <question> answer EOS (no tool; the teacher knows
    the fact from the knowledge base).

The student is a tiny causal transformer trained with next-token prediction on
one of the two trajectory formats.
"""

import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------- vocabulary
NUM = 50          # numeric tokens: 0..49
SMALL = 8         # a < SMALL and b < SMALL: plain multiplication, no tool
STOP = 25         # first retrieved value >= STOP is the answer
MAX_HOPS = 4      # at most this many retrieval calls
CALL = 52         # tool call token
OBS = 53          # "observation follows" token
SEP = 54          # end of question
BOS = 55
EOS = 56
VOCAB = 57

MAX_LEN = 36


# ----------------------------------------------------------------------- data
def ret_chain(a, b, c, kb, max_hops=MAX_HOPS):
    """Values returned by the retrieval tool, one per hop."""
    out, key = [], (a, b, c)
    for _ in range(max_hops):
        v = kb[key]
        out.append(v)
        if v >= STOP:
            break
        key = (v, b, c)
    return out


def make_task(seed=0, n_train=1000, n_val=200, n_test=300):
    """Build the synthetic task and its knowledge base.

    Every question of train / validation / test is distinct, so no test
    question (and no retrieved fact) is seen during training.
    Every example is {"a", "b", "c", "answer", "needs_tool"}.
    """
    rng = random.Random(seed)
    kb = {}

    def fact(key):
        if key not in kb:
            kb[key] = rng.randrange(NUM)
        return kb[key]

    seen = set()                       # every question is used at most once

    def split(n):
        out = []
        while len(out) < n:
            if rng.random() < 0.5:                      # needs the tool
                q = (rng.randrange(NUM), rng.randrange(NUM), rng.randrange(NUM))
                if q in seen or (q[0] < SMALL and q[1] < SMALL):
                    continue
                seen.add(q)
                a, b, c = q
                chain = []
                key = (a, b, c)
                for _ in range(MAX_HOPS):
                    v = fact(key)
                    chain.append(v)
                    if v >= STOP:
                        break
                    key = (v, b, c)
                out.append({"a": a, "b": b, "c": c, "answer": chain[-1],
                            "needs_tool": True})
            else:                                        # plain multiplication
                q = (rng.randrange(SMALL), rng.randrange(SMALL),
                     rng.randrange(NUM))
                if q in seen:
                    continue
                seen.add(q)
                out.append({"a": q[0], "b": q[1], "c": q[2],
                            "answer": q[0] * q[1], "needs_tool": False})
        rng.shuffle(out)
        return out

    return {"kb": kb, "train": split(n_train),
            "validation": split(n_val), "test": split(n_test)}


def render(ex):
    """The question as the model sees it (no answer)."""
    return f"{ex['a']} {ex['b']} {ex['c']}"


def prompt_tokens(ex):
    return [BOS, ex["a"], ex["b"], ex["c"], SEP]


# ------------------------------------------------------------- trajectories
def agent_sequence(ex, kb):
    """Agent trajectory tokens + labels (observation tokens are masked out)."""
    p = prompt_tokens(ex)
    gen, masked = [], set()
    if not ex["needs_tool"]:
        gen = [ex["answer"], EOS]
    else:
        obs = ret_chain(ex["a"], ex["b"], ex["c"], kb)
        for i, v in enumerate(obs):
            prev = ex["a"] if i == 0 else obs[i - 1]
            gen += [CALL, prev, ex["b"], ex["c"]]
            masked.add(len(gen)); gen.append(OBS)   # observation: not trained on
            masked.add(len(gen)); gen.append(v)
        gen += [obs[-1], EOS]
    labels = [-100] * len(p) + list(gen)
    for i in masked:
        labels[len(p) + i] = -100
    return p + gen, labels


def cot_sequence(ex, kb=None):
    """Static chain-of-thought trajectory: question -> answer, no tools."""
    p = prompt_tokens(ex)
    gen = [ex["answer"], EOS]
    return p + gen, [-100] * len(p) + list(gen)


# ---------------------------------------------------------------- tiny model
class _Block(nn.Module):
    def __init__(self, d, nhead):
        super().__init__()
        self.nhead = nhead
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 2 * d)
        self.fc2 = nn.Linear(2 * d, d)

    def forward(self, x):
        B, T, D = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.nhead, D // self.nhead).transpose(1, 2)
        k = k.view(B, T, self.nhead, D // self.nhead).transpose(1, 2)
        v = v.view(B, T, self.nhead, D // self.nhead).transpose(1, 2)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        att = att.transpose(1, 2).reshape(B, T, D)
        x = x + self.proj(att)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class TinyLM(nn.Module):
    """Small causal transformer: this is the student language model."""

    def __init__(self, vocab=VOCAB, d=64, nhead=4, nlayer=2, maxlen=MAX_LEN):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(maxlen, d)
        self.blocks = nn.ModuleList([_Block(d, nhead) for _ in range(nlayer)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def forward(self, idx):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln(x))


# ------------------------------------------------------------------ training
def train_student(sequences, epochs=8, lr=1e-3, batch_size=64, seed=0):
    """Distil a student on (tokens, labels) pairs with next-token prediction."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TinyLM()
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    inputs = [s[:-1] for s, _ in sequences]
    labels = [l[1:] for _, l in sequences]
    n = len(inputs)
    rng = np.random.RandomState(seed)

    model.train()
    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            L = max(len(inputs[i]) for i in idx)
            xb = torch.zeros(len(idx), L, dtype=torch.long)
            yb = torch.full((len(idx), L), -100, dtype=torch.long)
            for j, i in enumerate(idx):
                t = len(inputs[i])
                xb[j, :t] = torch.tensor(inputs[i])
                yb[j, :t] = torch.tensor(labels[i])
            logits = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, VOCAB), yb.reshape(-1),
                                   ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


# ----------------------------------------------------------------- inference
@torch.no_grad()
def _next_token(model, seq):
    logits = model(torch.tensor([seq]))[0, -1]
    return int(logits.argmax())


@torch.no_grad()
def agent_answer(model, ex, kb, max_steps=MAX_HOPS + 4):
    """Run the student as an agent: it may call the retrieval tool, whose
    observation is injected into the context by the environment.  Its final
    answer is the token it emits right after the last observation."""
    seq = prompt_tokens(ex)
    gen, obs_marks = [], []
    for _ in range(max_steps):
        if len(seq) >= MAX_LEN:
            break
        nxt = _next_token(model, seq)
        if nxt == EOS:
            break
        seq.append(nxt)
        gen.append(nxt)
        if nxt == CALL:                       # tool call -> emit 3 key tokens
            for _ in range(3):
                q = _next_token(model, seq)
                seq.append(q)
                gen.append(q)
            value = kb.get((gen[-3], gen[-2], gen[-1]))
            if value is None:                 # unknown key: tool returns nothing
                value = 0
            obs_marks.append(len(gen))        # answer = token after last obs
            seq.extend([OBS, value])
    if CALL in gen:
        return gen[obs_marks[-1]] if obs_marks and obs_marks[-1] < len(gen) else None
    return gen[0] if gen else None


@torch.no_grad()
def cot_answer(model, ex, max_steps=3):
    """Run the student as a plain chain-of-thought model (no tools)."""
    seq = prompt_tokens(ex)
    gen = []
    for _ in range(max_steps):
        if len(seq) >= MAX_LEN:
            break
        nxt = _next_token(model, seq)
        if nxt == EOS:
            break
        seq.append(nxt)
        gen.append(nxt)
    return gen[0] if gen else None


def evaluate(model, examples, kb, mode):
    """Exact-match accuracy. mode is 'agent' or 'cot'."""
    if mode == "agent":
        preds = [agent_answer(model, ex, kb) for ex in examples]
    else:
        preds = [cot_answer(model, ex) for ex in examples]
    correct = sum(int(p == ex["answer"]) for p, ex in zip(preds, examples))
    return correct / len(examples)
