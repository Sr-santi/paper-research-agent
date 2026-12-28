"""Core of on-policy generalized knowledge distillation (GKD) with a tabular Markov student.

Contract functions: softmax, generalized_jsd, sample_sequence,
sequence_discrepancy, sgd_update.
"""
import numpy as np


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    logits = np.asarray(logits, dtype=float)
    if logits.ndim < 1:
        raise ValueError("logits must have ndim >= 1")
    if logits.shape[-1] == 0:
        return np.empty(logits.shape, dtype=float)
    scaled = logits / temperature
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def generalized_jsd(teacher_probs: np.ndarray, student_probs: np.ndarray, beta: float) -> float:
    teacher = np.asarray(teacher_probs, dtype=float)
    student = np.asarray(student_probs, dtype=float)
    if teacher.ndim < 1 or student.ndim < 1:
        raise ValueError("inputs must have ndim >= 1")
    if teacher.shape != student.shape:
        raise ValueError("shape mismatch")
    beta = float(beta)
    if not (0.0 <= beta <= 1.0):
        raise ValueError("beta must be in [0, 1]")
    if beta == 0.0 or beta == 1.0:
        return 0.0
    if teacher.shape[-1] == 0:
        return 0.0
    mix = beta * teacher + (1.0 - beta) * student
    tiny = np.finfo(float).tiny
    log_mix = np.log(np.clip(mix, tiny, None))

    def kl(p):
        safe = np.where(p > 0.0, p, 1.0)
        terms = np.where(p > 0.0, p * (np.log(safe) - log_mix), 0.0)
        return terms.sum(axis=-1)

    per_position = beta * kl(teacher) + (1.0 - beta) * kl(student)
    if per_position.size == 0:
        return 0.0
    return float(per_position.mean())


def sample_sequence(context: int, logits: np.ndarray, length: int,
                    rng: np.random.Generator, temperature: float = 1.0) -> np.ndarray:
    try:
        temperature = float(temperature)
    except (TypeError, ValueError):
        raise ValueError("temperature must be a real number")
    if not (temperature > 0.0):
        raise ValueError("temperature must be > 0")
    try:
        logits = np.asarray(logits, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("logits must be a numeric array")
    if logits.ndim != 3:
        raise ValueError("logits must be 3-D")
    num_contexts, second, vocab_size = logits.shape
    if second != vocab_size + 1:
        raise ValueError("logits shape must be (num_contexts, vocab_size+1, vocab_size)")
    if isinstance(length, bool) or not isinstance(length, (int, np.integer)):
        raise ValueError("length must be an integer")
    length = int(length)
    if length < 0:
        raise ValueError("length must be >= 0")
    if isinstance(context, bool) or not isinstance(context, (int, np.integer)):
        raise ValueError("context must be an integer")
    context = int(context)
    if context < 0 or context >= num_contexts:
        raise ValueError("context out of range")
    if vocab_size == 0:
        raise ValueError("cannot sample with empty vocabulary")
    if length == 0:
        return np.empty(0, dtype=np.int64)
    tokens = np.empty(length, dtype=np.int64)
    # row-wise softmax over the given context equals softmax(logits[context, prev, :])
    probs_all = softmax(logits[context], temperature)
    for n in range(length):
        previous = vocab_size if n == 0 else int(tokens[n - 1])
        probs = probs_all[previous]
        tokens[n] = rng.choice(vocab_size, p=probs)
    return tokens


def sequence_discrepancy(context: int, tokens: np.ndarray, teacher_logits: np.ndarray,
                         student_logits: np.ndarray, beta: float,
                         teacher_temperature: float = 1.0,
                         student_temperature: float = 1.0) -> float:
    tokens = np.asarray(tokens)
    if tokens.ndim != 1:
        raise ValueError("tokens must be 1-D")
    if not np.issubdtype(tokens.dtype, np.integer):
        raise ValueError("tokens must be integers")
    teacher_logits = np.asarray(teacher_logits, dtype=float)
    student_logits = np.asarray(student_logits, dtype=float)
    if teacher_logits.ndim != 3 or student_logits.ndim != 3:
        raise ValueError("logits must be 3-D")
    if teacher_logits.shape != student_logits.shape:
        raise ValueError("logits shape mismatch")
    num_contexts, second, vocab_size = teacher_logits.shape
    if second != vocab_size + 1:
        raise ValueError("logits shape must be (num_contexts, vocab_size+1, vocab_size)")
    if context < 0 or context >= num_contexts:
        raise ValueError("context out of range")
    beta = float(beta)
    if not (0.0 <= beta <= 1.0):
        raise ValueError("beta must be in [0, 1]")
    if teacher_temperature <= 0 or student_temperature <= 0:
        raise ValueError("temperatures must be > 0")
    values = tokens.astype(np.int64)
    bad = np.nonzero((values < 0) | (values >= vocab_size))[0]
    if bad.size > 0:
        raise ValueError("invalid token value")
    length = values.shape[0]
    if length == 0:
        return 0.0
    totals = np.zeros(length, dtype=float)
    for n in range(length):
        previous = vocab_size if n == 0 else int(values[n - 1])
        teacher_probs = softmax(teacher_logits[context, previous, :], teacher_temperature)
        student_probs = softmax(student_logits[context, previous, :], student_temperature)
        totals[n] = generalized_jsd(teacher_probs, student_probs, beta)
    return float(totals.mean())


def sgd_update(student_logits: np.ndarray, contexts: np.ndarray, tokens: np.ndarray,
               teacher_logits: np.ndarray, beta: float, learning_rate: float,
               teacher_temperature: float = 1.0,
               student_temperature: float = 1.0) -> np.ndarray:
    contexts = np.asarray(contexts)
    tokens = np.asarray(tokens)
    student_logits = np.asarray(student_logits, dtype=float)
    teacher_logits = np.asarray(teacher_logits, dtype=float)
    if contexts.ndim != 1 or not np.issubdtype(contexts.dtype, np.integer):
        raise ValueError("contexts must be a 1-D integer array")
    if tokens.ndim != 2 or not np.issubdtype(tokens.dtype, np.integer):
        raise ValueError("tokens must be a 2-D integer array")
    if contexts.shape[0] != tokens.shape[0]:
        raise ValueError("contexts and tokens must have the same row count")
    if student_logits.ndim != 3 or teacher_logits.ndim != 3:
        raise ValueError("logits must be 3-D")
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("logits shape mismatch")
    beta = float(beta)
    if not (0.0 <= beta <= 1.0):
        raise ValueError("beta must be in [0, 1]")
    if teacher_temperature <= 0 or student_temperature <= 0:
        raise ValueError("temperatures must be > 0")
    num_contexts, second, vocab_size = student_logits.shape
    if second != vocab_size + 1:
        raise ValueError("logits shape must be (num_contexts, vocab_size+1, vocab_size)")
    ctx = contexts.astype(np.int64)
    tok = tokens.astype(np.int64)
    if np.any((ctx < 0) | (ctx >= num_contexts)):
        raise ValueError("context out of range")
    if np.any((tok < 0) | (tok >= vocab_size)):
        raise ValueError("token out of range")
    batch, length = tok.shape
    result = student_logits.copy()
    if batch == 0 or length == 0:
        return result

    previous = np.empty((batch, length), dtype=np.int64)
    previous[:, 0] = vocab_size
    if length > 1:
        previous[:, 1:] = tok[:, :-1]
    ctx_grid = np.broadcast_to(ctx[:, None], (batch, length))

    teacher_probs = softmax(teacher_logits[ctx_grid, previous], teacher_temperature)
    student_probs = softmax(student_logits[ctx_grid, previous], student_temperature)
    mix = beta * teacher_probs + (1.0 - beta) * student_probs
    tiny = np.finfo(float).tiny
    # d(jsd)/d(student_probs)
    grad_probs = (1.0 - beta) * (np.log(np.clip(student_probs, tiny, None))
                                 - np.log(np.clip(mix, tiny, None)))
    # backprop through the student softmax
    grad_scaled = student_probs * (grad_probs
                                   - np.sum(student_probs * grad_probs, axis=-1, keepdims=True))
    grad_rows = grad_scaled / student_temperature
    grad = np.zeros_like(student_logits)
    scale = 1.0 / (batch * length)
    np.add.at(grad, (ctx_grid, previous), grad_rows * scale)
    return student_logits - learning_rate * grad
