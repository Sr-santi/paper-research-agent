import argparse
import json
import random
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from method import make_trajectory, parse_step, simulate_agent, tool_observe, encode

OPS = ['ADD', 'MUL', 'SET']
D = 16
NHEAD = 2
NLAYER = 2
STEPS = 300
LR = 1e-2
BS = 16


def build_vocab():
    toks = ['THOUGHT:', 'CODE:', 'ARG:', '|', '<STEP>', '<END>', '<OBS>', '<END_OBS>', 'Q:', 'A:',
            'THOUGHT', 'CODE', 'ARG', 'ADD', 'MUL', 'SET', 'ANSWER', 'compute', 'answer',
            'OBS', 'NOISE0', 'NOISE1', 'NOISE2']
    toks += ['op', 'arg', 'secret', 'is', 'OK', 'ERR', 'parse_error', 'invalid_code',
             'invalid_arg', 'invalid_state', 'unknown_code']
    toks += [str(i) for i in range(30)]
    return {t: i for i, t in enumerate(toks)}


class TinyLM(nn.Module):
    def __init__(self, vocab_size, d=D, nhead=NHEAD, nlayer=NLAYER):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d)
        self.pos = nn.Embedding(256, d)
        self.layers = nn.ModuleList([nn.MultiheadAttention(d, nhead, batch_first=True) for _ in range(nlayer)])
        self.mlps = nn.ModuleList([nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)) for _ in range(nlayer)])
        self.head = nn.Linear(d, vocab_size)

    def forward(self, x):
        T = x.shape[1]
        p = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.emb(x) + self.pos(p)
        mask = torch.triu(torch.ones(T, T, device=x.device), 1).bool()
        for attn, mlp in zip(self.layers, self.mlps):
            a, _ = attn(h, h, h, attn_mask=mask, need_weights=False)
            h = h + a
            h = h + mlp(h)
        return self.head(h)


def make_task(rng):
    op = rng.choice(OPS)
    arg = rng.randint(1, 9)
    secret = rng.randint(1, 9)
    v1 = tool_observe(op, arg, {'value': 0, 'history': []})['output']
    question = 'op %s arg %d secret %d' % (op, arg, secret)
    return {'question': question, 'op': op, 'arg': arg, 'secret': secret, 'answer': v1 + secret}


def pad_batch(seqs):
    L = max(len(s) for s in seqs)
    out = torch.zeros(len(seqs), L, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = torch.tensor(s)
    return out


def train(model, xs, ys, masks, seed):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    g = torch.Generator().manual_seed(seed)
    n = len(xs)
    for _ in range(STEPS):
        idx = torch.randint(0, n, (BS,), generator=g).tolist()
        x = pad_batch([xs[i] for i in idx])
        y = pad_batch([ys[i] for i in idx])
        m = pad_batch([masks[i] for i in idx]).bool()
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction='none')
        loss = loss * m.reshape(-1)
        opt.zero_grad()
        loss.sum().backward()
        opt.step()


def build_method_data(tasks, vocab):
    xs, ys, ms = [], [], []
    for t in tasks:
        tr = make_trajectory(t['question'], t['secret'], t['op'], t['arg'], vocab)
        # mirror simulate_agent's prompt: '<STEP>' then action then observation
        inv = {i: t for t, i in vocab.items()}
        full = list(tr['prompt_tokens'])
        lab = [0] * len(full)
        for st in tr['steps']:
            obs_val = inv[st['observation_tokens'][1]]
            full.append(vocab['<STEP>'])
            lab.append(0)
            step_txt = 'THOUGHT: %s | CODE: %s | ARG: %d <END>' % (st['thought'], st['code'], st['arg'])
            for tok in encode(step_txt, vocab):
                full.append(tok)
                lab.append(1)
            # exactly the observation text simulate_agent feeds back
            for tok in encode('<OBS> OK ' + obs_val + ' <END_OBS>', vocab):
                full.append(tok)
                lab.append(0)
        xs.append(full[:-1])
        ys.append(full[1:])
        ms.append(lab[1:])
    return xs, ys, ms


def build_baseline_data(tasks, vocab):
    xs, ys, ms = [], [], []
    for t in tasks:
        p = encode('Q: ' + t['question'], vocab)
        tgt = encode('A: ' + str(t['answer']) + ' <END>', vocab)
        x = p + tgt[:-1]
        y = p[1:] + tgt
        mask = [0] * (len(p) - 1) + [1] * len(tgt)
        # labels so far align; padding handled by pad_batch
        xs.append(x)
        ys.append(y)
        ms.append(mask)
    return xs, ys, ms


def baseline_predict(model, vocab, inv):
    def pred(prompt_tokens, seed, step_index):
        torch.manual_seed(seed + step_index)
        x = torch.tensor([prompt_tokens], dtype=torch.long)
        out = []
        for _ in range(4):
            with torch.no_grad():
                logits = model(x)[0, -1]
            tok = int(logits.argmax())
            out.append(tok)
            x = torch.cat([x, torch.tensor([[tok]])], 1)
        # build answer text from tokens except Q/A markers
        return out
    return pred


def state_from_prompt(prompt_tokens, vocab, inv):
    """Replay the already-serialized steps in the prompt to recover the tool state."""
    text = ' '.join(inv.get(t, '') for t in prompt_tokens)
    state = {'value': 0, 'history': []}
    for seg in text.split('<STEP>')[1:]:
        body = seg.split('<OBS>')[0].strip()
        try:
            parsed = parse_step(body)
        except ValueError:
            continue
        res = tool_observe(parsed['code'], parsed['arg'], state)
        if res['ok']:
            state = res['state']
    return state


def sample_step(model, vocab, inv, tokens, temperature, rng):
    x = torch.tensor([tokens], dtype=torch.long)
    seq = []
    for _ in range(12):
        with torch.no_grad():
            logits = model(x)[0, -1]
        if temperature is None:
            tok = int(logits.argmax())
        else:
            probs = F.softmax(logits / temperature, -1)
            tok = int(torch.multinomial(probs, 1, generator=rng))
        seq.append(tok)
        if inv.get(tok) == '<END>':
            break
        x = torch.cat([x, torch.tensor([[tok]])], 1)
    return seq


def decode_step(seq, inv):
    toks = [inv.get(t, '') for t in seq]
    if '<END>' in toks:
        toks = toks[:toks.index('<END>')]
    return ' '.join(toks)


def method_predict(model, vocab, inv, N=8, temperature=0.4):
    """Self-consistent action generation over N sampled step candidates."""
    def pred(prompt_tokens, seed, step_index):
        tokens = list(prompt_tokens)
        state = state_from_prompt(tokens, vocab, inv)
        rng = torch.Generator().manual_seed(seed * 1000 + step_index)
        cands = [sample_step(model, vocab, inv, tokens, temperature, rng) for _ in range(N)]
        valid = []
        for seq in cands:
            try:
                parsed = parse_step(decode_step(seq, inv))
            except ValueError:
                continue
            res = tool_observe(parsed['code'], parsed['arg'], state)
            if res['ok']:
                valid.append((res['output'], seq))
        if not valid:
            return cands[0]
        counts = Counter(o for o, _ in valid)
        best = max(counts.items(), key=lambda kv: (kv[1], -next(i for i, (o, _) in enumerate(valid) if o == kv[0])))[0]
        for o, seq in valid:
            if o == best:
                return seq
        return cands[0]
    return pred


def baseline_answer(model, vocab, inv, ex):
    """Greedy generation of 'A: <n> <END>', parsed the same way the method parses ANSWER."""
    p = encode('Q: ' + ex['question'], vocab)
    seq = sample_step(model, vocab, inv, p, None, None)
    toks = [t for t in decode_step(seq, inv).split() if t != 'A:']
    for t in toks:
        if t.lstrip('+-').isdigit():
            return int(t)
    return None


def run(seed):
    rng = random.Random(seed)
    vocab = build_vocab()
    inv = {v: k for k, v in vocab.items()}
    train_tasks = [make_task(rng) for _ in range(400)]
    test_tasks = [make_task(rng) for _ in range(200)]

    mx, my, mm = build_method_data(train_tasks, vocab)
    bx, by, bm = build_baseline_data(train_tasks, vocab)

    torch.manual_seed(seed)
    m_model = TinyLM(len(vocab))
    torch.manual_seed(seed)
    b_model = TinyLM(len(vocab))

    train(m_model, mx, my, mm, seed)
    train(b_model, bx, by, bm, seed)

    m_correct = 0
    m_success = 0
    m_steps = []
    for i, ex in enumerate(test_tasks):
        out = simulate_agent(method_predict(m_model, vocab, inv), ex['question'], vocab, 3, i)
        m_steps.append(len(out['steps']))
        if out['final_answer'] == ex['answer']:
            m_correct += 1
        if out['final_answer'] is not None:
            m_success += 1

    b_correct = 0
    b_success = 0
    b_steps = []
    for ex in test_tasks:
        ans = baseline_answer(b_model, vocab, inv, ex)
        b_steps.append(1)
        if ans == ex['answer']:
            b_correct += 1
        if ans is not None:
            b_success += 1

    n = len(test_tasks)
    return {
        'method_accuracy': m_correct / n,
        'baseline_accuracy': b_correct / n,
        'method_success_rate': m_success / n,
        'baseline_success_rate': b_success / n,
        'method_avg_steps': float(np.mean(m_steps)),
        'baseline_avg_steps': float(np.mean(b_steps)),
    }


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    res = run(a.seed)
    print(json.dumps(res, indent=2))
    with open('results.json', 'w') as f:
        json.dump(res, f, indent=2)
