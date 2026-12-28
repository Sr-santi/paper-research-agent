"""Core of decoupled weight decay (AdamW, Algorithm 2 of Loshchilov & Hutter)."""
import numpy as np


def _as_1d(x, name="array"):
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D")
    return arr.copy()


def _finite_nonneg(val, name):
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite float >= 0")
    val = float(val)
    if not np.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be a finite float >= 0")
    return val


def adam_step(theta, grad, m, v, t, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    theta = _as_1d(theta, "theta")
    grad = _as_1d(grad, "grad")
    m = _as_1d(m, "m")
    v = _as_1d(v, "v")
    if not (theta.shape == grad.shape == m.shape == v.shape):
        raise ValueError("theta, grad, m and v must have the same shape")
    if isinstance(t, bool) or not isinstance(t, (int, np.integer)):
        raise ValueError("t must be an int >= 1")
    t = int(t)
    if t < 1:
        raise ValueError("t must be an int >= 1")
    lr = float(lr)

    new_m = beta1 * m + (1.0 - beta1) * grad
    new_v = beta2 * v + (1.0 - beta2) * grad ** 2
    mhat = new_m / (1.0 - beta1 ** t)
    vhat = new_v / (1.0 - beta2 ** t)
    new_theta = theta - lr * mhat / (np.sqrt(vhat) + eps)
    return new_theta, new_m, new_v


def l2_gradient(theta, data_grad, lam):
    theta = _as_1d(theta, "theta")
    data_grad = _as_1d(data_grad, "data_grad")
    if theta.shape != data_grad.shape:
        raise ValueError("theta and data_grad must have the same shape")
    lam = _finite_nonneg(lam, "lam")
    if lam == 0.0:
        return data_grad.copy()
    return data_grad + lam * theta


def decoupled_decay(theta, lam, lr):
    theta = _as_1d(theta, "theta")
    lam = _finite_nonneg(lam, "lam")
    lr = _finite_nonneg(lr, "lr")
    return (1.0 - lr * lam) * theta


def train_adam_variant(task, theta0, steps, lr, wd, use_decoupled, seed):
    theta = _as_1d(theta0, "theta0")
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)):
        raise ValueError("steps must be an int >= 0")
    steps = int(steps)
    if steps < 0:
        raise ValueError("steps must be an int >= 0")
    lr = _finite_nonneg(lr, "lr")
    wd = _finite_nonneg(wd, "wd")
    if not isinstance(use_decoupled, bool):
        raise ValueError("use_decoupled must be a bool")
    if not callable(task):
        raise ValueError("task must be callable")

    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    rng = np.random.default_rng(seed)
    for t in range(1, steps + 1):
        _, grad = task(theta.copy(), rng)
        grad = _as_1d(grad, "grad")
        if grad.shape != theta.shape:
            raise ValueError("grad must have the same shape as theta")
        if use_decoupled:
            theta, m, v = adam_step(theta, grad, m, v, t, lr)
            theta = decoupled_decay(theta, wd, lr)
        else:
            grad = l2_gradient(theta, grad, wd)
            theta, m, v = adam_step(theta, grad, m, v, t, lr)
    return theta


def evaluate(task, theta):
    theta = _as_1d(theta, "theta")
    if not callable(task):
        raise ValueError("task must be callable")
    loss, _ = task(theta)
    return float(loss)
