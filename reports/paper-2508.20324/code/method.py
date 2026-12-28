"""Core loss / teacher-target primitives for the DGPO agentic-QA method."""

import numpy as np

# token ids
PAD, BOS, Q_BASE, THINK, SEARCH, INFO, ANSWER, ANS_BASE = 0, 1, 2, 6, 7, 8, 9, 10


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _is_real(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _as_float_2d(x):
    """Validate a floating numpy array and normalize 1-D (C,) -> (1, C)."""
    if not isinstance(x, np.ndarray):
        raise ValueError('expected numpy array')
    if not np.issubdtype(x.dtype, np.floating):
        raise ValueError('expected floating dtype')
    if x.ndim == 1:
        x = x.reshape(1, -1)
    elif x.ndim != 2:
        raise ValueError('expected 1-D or 2-D array')
    if x.size == 0:
        raise ValueError('empty array')
    return np.asarray(x, dtype=np.float64)


def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p2 = _as_float_2d(p)
    q2 = _as_float_2d(q)
    if p2.shape != q2.shape:
        raise ValueError('shape mismatch')
    qc = np.maximum(q2, 1e-12)
    safe_p = np.where(p2 == 0, 1.0, p2)
    with np.errstate(divide='ignore', invalid='ignore'):
        contrib = p2 * (np.log(safe_p) - np.log(qc))
    contrib = np.where(p2 == 0, 0.0, contrib)
    return float(contrib.sum(axis=1).mean())


def teacher_probs(stage: str, info_answer: int | None, n_options: int = 4) -> np.ndarray:
    if not isinstance(stage, str) or stage not in ('decision', 'answer'):
        raise ValueError('stage must be "decision" or "answer"')
    if stage == 'decision':
        return np.array([0.1, 0.9], dtype=np.float64)
    if not _is_int(n_options) or n_options < 1:
        raise ValueError('n_options must be a Python int >= 1')
    if info_answer is None:
        return np.full(n_options, 1.0 / n_options, dtype=np.float64)
    if not _is_int(info_answer) or not (0 <= info_answer < n_options):
        raise ValueError('info_answer out of range')
    if n_options == 1:
        return np.array([1.0], dtype=np.float64)
    p = np.full(n_options, 0.15 / (n_options - 1), dtype=np.float64)
    p[info_answer] = 0.85
    return p


def teacher_demo(q_class: int, gold: int, n_answers: int = 4, max_len: int = 8) -> dict:
    if not _is_int(q_class) or not (0 <= q_class <= 3):
        raise ValueError('q_class must be a Python int in 0..3')
    try:
        gold_ok = _is_int(gold) and _is_int(n_answers) and 0 <= gold < n_answers
    except TypeError:
        gold_ok = False
    if not gold_ok:
        raise ValueError('gold must be a Python int in 0..n_answers-1')
    if not _is_int(n_answers) or not (1 <= n_answers <= 4):
        raise ValueError('n_answers must be a Python int in 1..4')
    if not _is_int(max_len) or max_len < 7:
        raise ValueError('max_len must be a Python int >= 7')
    tokens = [BOS, Q_BASE + q_class, SEARCH, INFO, ANS_BASE + gold, ANSWER, ANS_BASE + gold]
    mask = [0, 0, 1, 0, 0, 0, 1]
    pad = max_len - 7
    tokens = tokens + [0] * pad
    mask = mask + [0] * pad
    return {
        'tokens': [int(t) for t in tokens],
        'mask': [int(m) for m in mask],
        'gold': int(gold),
        'info_answer': int(gold),
    }


def kd_loss(student_probs: np.ndarray, teacher_probs: np.ndarray, lambda_kl: float = 1.0) -> float:
    if not _is_real(lambda_kl) or not (lambda_kl >= 0):
        raise ValueError('lambda_kl must be a real number >= 0')
    s2 = _as_float_2d(student_probs)
    t2 = _as_float_2d(teacher_probs)
    if s2.shape != t2.shape:
        raise ValueError('shape mismatch')
    s = np.maximum(s2, 1e-12)
    t = np.maximum(t2, 1e-12)
    with np.errstate(divide='ignore', invalid='ignore'):
        ce = -t2 * np.log(s)
        kl = float(lambda_kl) * t2 * (np.log(t) - np.log(s))
    contrib = np.where(t2 == 0, 0.0, ce + kl)
    return float(contrib.sum(axis=1).mean())


def selective_reward(correct: bool, student_probs: np.ndarray, teacher_probs: np.ndarray,
                     beta: float = 0.05) -> float:
    if not _is_real(beta) or not (beta >= 0):
        raise ValueError('beta must be a real number >= 0')
    s2 = _as_float_2d(student_probs)
    t2 = _as_float_2d(teacher_probs)
    if s2.shape != t2.shape:
        raise ValueError('shape mismatch')
    if correct:
        return 1.0
    val = float(-float(beta) * kl_divergence(s2, t2))
    if val == 0.0:
        return 0.0
    return val
