"""Core functions of the DGPO selective-KL reward method."""
import numpy as np


def format_trajectory(question: str, query: str, passages: list[str], answer: str) -> str:
    info = " | ".join(passages)
    return f"<search>{query}</search><information>{info}</information><answer>{answer}</answer>"


def _clean(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


def exact_match(pred: str, gold: str) -> bool:
    return _clean(pred) == _clean(gold)


def retrieve(query: str, corpus: dict[str, str], k: int) -> list[str]:
    if k <= 0 or not query:
        return []
    keys = sorted(kk for kk in corpus if query in kk)
    return [corpus[kk] for kk in keys[:k]]


def kd_loss(student_logp: np.ndarray, teacher_logp: np.ndarray, lambda_kl: float) -> float:
    s = np.asarray(student_logp, dtype=float)
    t = np.asarray(teacher_logp, dtype=float)
    if s.shape[0] == 0:
        return 0.0
    p = np.exp(t)
    with np.errstate(invalid="ignore"):
        ce = np.where(p > 0, -p * s, 0.0)
        kl = np.where(p > 0, p * (t - s), 0.0)
    return float(np.mean(ce.sum(1) + lambda_kl * kl.sum(1)))


def selective_kl_reward(answer_correct: bool, student_logp: np.ndarray,
                        teacher_logp: np.ndarray, beta: float) -> float:
    if answer_correct:
        return 1.0
    s = np.asarray(student_logp, dtype=float)
    t = np.asarray(teacher_logp, dtype=float)
    if s.shape[0] == 0:
        return 0.0
    p = np.exp(s)
    with np.errstate(invalid="ignore"):
        kl = np.where(p > 0, p * (s - t), 0.0)
    return float(-beta * np.mean(kl.sum(1)))
