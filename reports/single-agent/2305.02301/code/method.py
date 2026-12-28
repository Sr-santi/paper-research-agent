"""Tiny implementation of "Distilling step-by-step": multi-task training of a
small sequence model with task prefixes, where the label-prediction loss is
combined with a rationale-generation loss.

Contract (used by experiment.py):
    solve(digits)                            -> (label, rationale tokens)
    train_model(examples, use_rationale, alpha, lr, epochs, seed, batch_size,
                d_model)                     -> trained model
    predict_label(model, digits)             -> predicted label token (str)
    predict_rationale(model, digits)         -> list of predicted rationale tokens
"""

import random

import torch
import torch.nn as nn

PAD = "<pad>"
LABEL_PREFIX = "<label>"
RATIO_PREFIX = "<expl>"
SEP = ";"

VOCAB = [PAD, LABEL_PREFIX, RATIO_PREFIX] + [str(d) for d in range(10)] + [SEP]
TOK2ID = {t: i for i, t in enumerate(VOCAB)}
ID2TOK = {i: t for t, i in TOK2ID.items()}

MAX_LEN = 16
N_RATIONALE_TOKENS = 2


# ---------------------------------------------------------------- task -----
def solve(digits):
    """Ground truth: s = (a+b) mod 10, t = (c+d) mod 10, label = (s*t) mod 10."""
    a, b, c, d = (int(x) for x in digits)
    s = (a + b) % 10
    t = (c + d) % 10
    label = str((s * t) % 10)
    rationale = [str(s), str(t)]
    return label, rationale


def label_input(digits):
    return [LABEL_PREFIX] + list(digits) + [SEP]


def rationale_input(digits):
    return [RATIO_PREFIX] + list(digits) + [SEP]


# --------------------------------------------------------------- model -----
class TinyModel(nn.Module):
    def __init__(self, d_model=32, heads=2, layers=2, max_len=MAX_LEN):
        super().__init__()
        self.emb = nn.Embedding(len(VOCAB), d_model)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=2 * d_model,
            dropout=0.0, batch_first=True, activation="gelu",
        )
        self.tr = nn.TransformerEncoder(layer, num_layers=layers)
        self.head = nn.Linear(d_model, len(VOCAB))

    def forward(self, ids):
        T = ids.shape[1]
        h = self.emb(ids) + self.pos(torch.arange(T))
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
        h = self.tr(h, mask=causal)
        return self.head(h)


def _row(prefix, target):
    toks = prefix + list(target)
    return [TOK2ID[t] for t in toks], len(prefix)


def _batch(rows):
    T = max(len(r[0]) for r in rows)
    x = torch.full((len(rows), T), TOK2ID[PAD], dtype=torch.long)
    m = torch.zeros(len(rows), T, dtype=torch.bool)
    for i, (ids, start) in enumerate(rows):
        x[i, :len(ids)] = torch.tensor(ids)
        m[i, start:len(ids)] = True  # positions whose token is a target token
    return x, m


def _row_losses(model, rows):
    x, m = _batch(rows)
    logits = model(x)[:, :-1]
    logp = torch.log_softmax(logits, dim=-1)
    tgt = x[:, 1:]
    mm = m[:, 1:].float()
    lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    return -(lp * mm).sum(1) / mm.sum(1).clamp(min=1.0)


def train_model(examples, use_rationale=True, alpha=0.5, lr=3e-3,
                epochs=30, seed=0, batch_size=32, d_model=32):
    """Train the tiny model on `examples` (list of dicts with keys
    digits, label, rationale). If use_rationale is False this is standard
    label-only finetuning; otherwise the loss is
    alpha * L_label + (1 - alpha) * L_rationale (Distilling step-by-step)."""
    torch.manual_seed(seed)
    random.seed(seed)
    model = TinyModel(d_model=d_model)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    exs = list(examples)
    for _ in range(epochs):
        random.shuffle(exs)
        for i in range(0, len(exs), batch_size):
            chunk = exs[i:i + batch_size]
            lab_rows, rat_rows = [], []
            for ex in chunk:
                lab_rows.append(_row(label_input(ex["digits"]), [ex["label"]]))
                if use_rationale:
                    rat_rows.append(_row(rationale_input(ex["digits"]), ex["rationale"]))
            loss_lab = _row_losses(model, lab_rows).mean()
            if use_rationale:
                loss_rat = _row_losses(model, rat_rows).mean()
                loss = alpha * loss_lab + (1.0 - alpha) * loss_rat
            else:
                loss = loss_lab
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


# ----------------------------------------------------------- inference -----
def _generate(model, prefix, n_steps):
    ids = [TOK2ID[t] for t in prefix]
    out = []
    with torch.no_grad():
        for _ in range(n_steps):
            logits = model(torch.tensor([ids]))
            nxt = int(logits[0, -1].argmax())
            out.append(ID2TOK[nxt])
            ids.append(nxt)
    return out


def predict_label(model, digits):
    return _generate(model, label_input(digits), 1)[0]


def predict_rationale(model, digits):
    return _generate(model, rationale_input(digits), N_RATIONALE_TOKENS)
