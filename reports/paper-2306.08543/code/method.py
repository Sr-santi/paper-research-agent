"""Core of on-policy reverse-KL distillation (single-step + long-term, teacher-mixed rollouts)."""
import numpy as np


def _log_softmax(z):
    z = np.asarray(z, dtype=np.float64)
    m = np.max(z)
    return z - (m + np.log(np.sum(np.exp(z - m))))


def _softmax(z):
    z = np.asarray(z, dtype=np.float64)
    m = np.max(z)
    e = np.exp(z - m)
    return e / np.sum(e)


def _check_x(x, n_features):
    if not isinstance(x, np.ndarray) or x.ndim != 1 or x.shape[0] != n_features:
        raise ValueError("x must be a 1-D ndarray of length n_features")
    return np.asarray(x, dtype=np.float64)


def _check_alpha(alpha):
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.integer, np.floating)):
        raise ValueError("alpha must be a number in [0,1]")
    a = float(alpha)
    if not (0.0 <= a <= 1.0):
        raise ValueError("alpha must be in [0,1]")
    return a


def _get_Wb(params):
    if not isinstance(params, dict) or "W" not in params or "b" not in params:
        raise ValueError("params must be a dict with keys 'W' and 'b'")
    W = np.asarray(params["W"], dtype=np.float64)
    b = np.asarray(params["b"], dtype=np.float64)
    if W.ndim != 3:
        raise ValueError("W must have shape (max_len, vocab_size+1, n_features)")
    if b.ndim != 2:
        raise ValueError("b must have shape (max_len, vocab_size+1)")
    max_len, n_sym, n_features = W.shape
    if b.shape != (max_len, n_sym):
        raise ValueError("b.shape must be (max_len, vocab_size+1)")
    if n_sym < 2 or max_len < 1:
        raise ValueError("W shape too small")
    return W, b, max_len, n_sym, n_features


def init_params(n_features: int, max_len: int, vocab_size: int, scale: float,
                eos_bias: list[float], seed: int) -> dict:
    if len(eos_bias) != max_len:
        raise ValueError("len(eos_bias) must equal max_len")
    rng = np.random.default_rng(seed)
    W = rng.normal(0.0, scale, size=(max_len, vocab_size + 1, n_features))
    W = np.ascontiguousarray(W, dtype=np.float64)
    b = np.zeros((max_len, vocab_size + 1), dtype=np.float64)
    for t in range(max_len):
        b[t, vocab_size] = float(eos_bias[t])
    return {"W": W, "b": b}


def logits_at(params: dict, x: np.ndarray, position: int) -> np.ndarray:
    W, b, max_len, n_sym, n_features = _get_Wb(params)
    x = _check_x(x, n_features)
    if isinstance(position, bool) or not isinstance(position, (int, np.integer)):
        raise ValueError("position must be an int")
    position = int(position)
    if position < 0 or position >= max_len:
        raise IndexError("position out of range")
    return np.asarray(W[position] @ x + b[position], dtype=np.float64)


def sequence_log_prob(params: dict, x: np.ndarray, tokens: list[int], eos: bool) -> float:
    W, b, max_len, n_sym, n_features = _get_Wb(params)
    x = _check_x(x, n_features)
    EOS = n_sym - 1
    seq = list(tokens)
    if eos and (len(seq) == 0 or seq[-1] != EOS):
        seq.append(EOS)
    if len(seq) == 0:
        raise ValueError("empty sequence")
    if len(seq) > max_len:
        raise ValueError("sequence longer than max_len")
    toks = []
    for tok in seq:
        if isinstance(tok, bool) or not isinstance(tok, (int, np.integer)):
            raise ValueError("tokens must be ints")
        tok = int(tok)
        if tok < 0 or tok > EOS:
            raise ValueError("token out of range")
        toks.append(tok)
    if EOS in toks[:-1]:
        raise ValueError("EOS may only appear at the final position")
    total = 0.0
    for t, tok in enumerate(toks):
        lp = _log_softmax(logits_at(params, x, t))
        total += float(lp[tok])
    return float(total)


def sample_sequence(params: dict, teacher: dict, x: np.ndarray, alpha: float,
                    rng: np.random.Generator) -> list[int]:
    W, b, max_len, n_sym, n_features = _get_Wb(params)
    Wt, bt, _, _, _ = _get_Wb(teacher)
    if W.shape != Wt.shape or b.shape != bt.shape:
        raise ValueError("params and teacher must have identical shapes")
    alpha = _check_alpha(alpha)
    x = _check_x(x, n_features)
    vocab_size = n_sym - 1
    out = []
    for t in range(max_len):
        q = _softmax(W[t] @ x + b[t])
        p = _softmax(Wt[t] @ x + bt[t])
        mix = alpha * p + (1.0 - alpha) * q
        mix = mix / np.sum(mix)
        k = int(rng.choice(n_sym, p=mix))
        out.append(k)
        if k == vocab_size:
            return out
    return out


def kd_gradient(params: dict, teacher: dict, x: np.ndarray, tokens: list[int],
                alpha: float, method: str) -> dict:
    W, b, max_len, n_sym, n_features = _get_Wb(params)
    Wt, bt, _, _, _ = _get_Wb(teacher)
    if W.shape != Wt.shape or b.shape != bt.shape:
        raise ValueError("params and teacher must have identical shapes")
    alpha = _check_alpha(alpha)
    if method not in ("seqkd", "rl"):
        raise ValueError("unknown method")
    x = _check_x(x, n_features)
    EOS = n_sym - 1
    if not isinstance(tokens, (list, tuple)):
        raise ValueError("tokens must be a list of ints")
    if len(tokens) < 1 or len(tokens) > max_len:
        raise ValueError("tokens length must be in 1..max_len")
    toks = []
    for tok in tokens:
        if isinstance(tok, bool) or not isinstance(tok, (int, np.integer)):
            raise ValueError("tokens must be ints")
        tok = int(tok)
        if tok < 0 or tok > EOS:
            raise ValueError("token out of range")
        toks.append(tok)
    if EOS in toks[:-1]:
        raise ValueError("EOS may only appear as the final token")
    T = len(toks)
    gW = np.zeros((max_len, n_sym, n_features), dtype=np.float64)
    gb = np.zeros((max_len, n_sym), dtype=np.float64)

    if method == "seqkd":
        for t in range(T):
            q = _softmax(W[t] @ x + b[t])
            g = q.copy()
            g[toks[t]] -= 1.0
            gW[t] += np.outer(g, x)
            gb[t] += g
        return {"W": gW, "b": gb}

    qs, ps, lqs, lps = [], [], [], []
    for t in range(T):
        lq = _log_softmax(W[t] @ x + b[t])
        lp = _log_softmax(Wt[t] @ x + bt[t])
        qs.append(np.exp(lq))
        ps.append(np.exp(lp))
        lqs.append(lq)
        lps.append(lp)
    for t in range(T):
        q, p, lq, lp = qs[t], ps[t], lqs[t], lps[t]
        r = lp - lq
        single = q * (r - float(np.dot(q, r)))
        R = 0.0
        for u in range(t + 1, T):
            R += float(lps[u][toks[u]] - lqs[u][toks[u]])
        k = toks[t]
        denom = alpha * float(p[k]) + (1.0 - alpha) * float(q[k])
        if denom <= 0.0:
            raise ValueError("importance weight denominator <= 0")
        w = float(q[k]) / denom
        onehot = np.zeros(n_sym, dtype=np.float64)
        onehot[k] = 1.0
        g = -w * (single + R * (onehot - q))
        gW[t] += np.outer(g, x)
        gb[t] += g
    return {"W": gW, "b": gb}
