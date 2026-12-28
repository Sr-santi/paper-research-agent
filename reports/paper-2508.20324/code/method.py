import numpy as np

N_ACTIONS = 4


def _softmax(z):
    z = np.asarray(z, dtype=np.float64)
    e = np.exp(z - np.max(z))
    return e / e.sum()


def _check_vec4(x, name):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 1 or a.shape[0] != 4:
        raise ValueError("%s must be a 1-D array of length 4" % name)
    if not np.all(np.isfinite(a)):
        raise ValueError("%s must be finite" % name)
    return a


def teacher_distribution(state, seed):
    s = _check_vec4(state, "state")
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((4, 4))
    logits = W @ s
    return _softmax(logits).astype(np.float64)


def sample_action(policy_logits, seed):
    z = _check_vec4(policy_logits, "policy_logits")
    rng = np.random.default_rng(seed)
    probs = _softmax(z)
    return int(rng.choice(N_ACTIONS, p=probs))


def distill_step(student_w, steps, lr=1e-2):
    W = np.asarray(student_w, dtype=np.float64)
    if W.shape != (4, 4):
        raise ValueError("student_w must have shape (4, 4)")
    W = W.copy()
    if steps is None:
        raise ValueError("steps must be a list")
    steps = list(steps)
    if len(steps) == 0:
        return W
    grad = np.zeros((4, 4), dtype=np.float64)
    for item in steps:
        state = _check_vec4(item["state"], "state")
        tlog = _check_vec4(item["teacher_logits"], "teacher_logits")
        action = item["action"]
        if not isinstance(action, (int, np.integer)) or not (0 <= int(action) < 4):
            raise ValueError("action must be an int in 0..3")
        p_s = _softmax(W @ state)
        p_t = _softmax(tlog)
        g = 2.0 * p_s - p_t
        g[int(action)] -= 1.0
        grad += np.outer(g, state)
    grad /= float(len(steps))
    return W - lr * grad


def selective_reward(action, gold_action, student_logits, teacher_logits, beta=0.1):
    s = _check_vec4(student_logits, "student_logits")
    t = _check_vec4(teacher_logits, "teacher_logits")
    if int(action) == int(gold_action):
        return 1.0
    p_s = _softmax(s)
    p_t = _softmax(t)
    log_ps = np.log(np.where(p_s > 0.0, p_s, 1.0))
    log_pt = np.log(np.where(p_t > 0.0, p_t, 1.0))
    kl = float(np.sum(np.where(p_t > 0.0, p_t * (log_pt - log_ps), 0.0)))
    return float(-beta * kl)


def binary_reward(action, gold_action):
    return float(1.0) if int(action) == int(gold_action) else float(0.0)
