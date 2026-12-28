"""Core of Generalized Knowledge Distillation (GKD) for a tiny auto-regressive model.

Paper: "On-Policy Distillation of Language Models: Learning from Self-Generated
Mistakes" (Agarwal et al.).  Algorithm 1 of the paper:

  * a student auto-regressive policy p_S generates its own output sequences
    (on-policy, lam = 1) or the batch comes from a fixed dataset (lam = 0,
    supervised KD);
  * the teacher p_T gives token-level feedback (its full next-token distribution)
    on exactly those sequences;
  * the student minimises a divergence D(p_T || p_S) averaged over the tokens of
    the sequence; gradients are NOT back-propagated through the sampling.

Everything is deliberately tiny: a GRU language model whose conditioning input x
is a small real vector.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SeqModel(nn.Module):
    """Tiny auto-regressive sequence model: input vector x -> token sequence."""

    def __init__(self, input_dim, vocab, hidden=32, emb=8):
        super().__init__()
        self.input_dim = input_dim
        self.vocab = vocab
        self.hidden = hidden
        self.x_proj = nn.Linear(input_dim, hidden)
        self.start = nn.Parameter(torch.zeros(emb))
        self.tok_emb = nn.Embedding(vocab, emb)
        self.cell = nn.GRUCell(emb, hidden)
        self.head = nn.Linear(hidden, vocab)

    def init_state(self, x):
        return torch.tanh(self.x_proj(x))

    def forward(self, x, y):
        """Logits [B, T, V]: distribution of y[:, t] given x and y[:, :t]."""
        b = x.shape[0]
        h = self.init_state(x)
        inp = self.start.unsqueeze(0).expand(b, -1)
        outs = []
        for t in range(y.shape[1]):
            h = self.cell(inp, h)
            outs.append(self.head(h))
            inp = self.tok_emb(y[:, t])
        return torch.stack(outs, dim=1)

    @torch.no_grad()
    def generate(self, x, length, temperature=1.0, greedy=True):
        """Roll out a sequence [B, length] from the model's own policy."""
        b = x.shape[0]
        h = self.init_state(x)
        inp = self.start.unsqueeze(0).expand(b, -1)
        toks = []
        for _ in range(length):
            h = self.cell(inp, h)
            logits = self.head(h)
            if greedy:
                tok = logits.argmax(-1)
            else:
                tok = torch.multinomial(F.softmax(logits / temperature, -1), 1).squeeze(-1)
            toks.append(tok)
            inp = self.tok_emb(tok)
        return torch.stack(toks, dim=1)


def token_divergence(student_logits, teacher_logits, kind="forward_kl", beta=0.5):
    """Per-token divergence between teacher and student, shape [B, T].

    kind: "forward_kl" = KL(p_T || p_S), "reverse_kl" = KL(p_S || p_T),
          "jsd"        = generalized JSD(beta), eq. (1) of the paper.
    """
    log_pT = F.log_softmax(teacher_logits, dim=-1)
    log_pS = F.log_softmax(student_logits, dim=-1)
    pT, pS = log_pT.exp(), log_pS.exp()
    if kind == "forward_kl":
        return (pT * (log_pT - log_pS)).sum(-1)
    if kind == "reverse_kl":
        return (pS * (log_pS - log_pT)).sum(-1)
    if kind == "jsd":
        mix = (beta * pT + (1.0 - beta) * pS).clamp_min(1e-9)
        log_m = mix.log()
        return (beta * (pT * (log_pT - log_m)).sum(-1)
                + (1.0 - beta) * (pS * (log_pS - log_m)).sum(-1))
    raise ValueError("unknown divergence: %s" % kind)


def make_sequences(student, x, y_fixed, lam, length, temperature=1.0):
    """GKD data: on-policy student samples with probability lam, else fixed data."""
    if torch.rand(1).item() <= lam:
        return student.generate(x, length, temperature=temperature, greedy=False)
    return y_fixed


def gkd_loss(student, teacher, x, y_fixed, lam, divergence="forward_kl",
             beta=0.5, length=5, temperature=1.0):
    """The boxed GKD objective of the paper (Section 3):

    (1 - lam) * E_{(x,y) ~ data} D(p_T || p_S)(y | x)
    +    lam   * E_{x}  E_{y ~ p_S(.|x)} D(p_T || p_S)(y | x)

    The teacher's token-level distribution is evaluated on those very sequences;
    no gradient flows through the student's sampling.
    """
    with torch.no_grad():
        y = make_sequences(student, x, y_fixed, lam, length, temperature)
        teacher_logits = teacher(x, y)
    student_logits = student(x, y)
    return token_divergence(student_logits, teacher_logits, divergence, beta).mean()
