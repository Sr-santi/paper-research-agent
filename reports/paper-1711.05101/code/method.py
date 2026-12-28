"""AdamW (decoupled weight decay) and the L2-coupled Adam baseline.

Core of "Decoupled Weight Decay Regularization" (Loshchilov & Hutter).
"""
import math

import numpy as np


def _check(theta, grad, m, v, t):
    for name, lst in (("grad", grad), ("m", m), ("v", v)):
        if len(lst) != len(theta):
            raise ValueError("theta and %s must have equal length" % name)
    if isinstance(t, bool) or not isinstance(t, (int, np.integer)) or t < 1:
        raise ValueError("t must be an integer >= 1")


def _adam_core(theta, grad, m, v, t, alpha, lambda_wd, beta1, beta2, eps, eta):
    """Shared Adam moment update: returns (marginal step, m_new, v_new, theta_f)."""
    bc1 = 1.0 - beta1 ** t
    bc2 = 1.0 - beta2 ** t
    step, m_new, v_new = [], [], []
    for th, gr, mo, vo in zip(theta, grad, m, v):
        th = float(th)
        g = float(gr) + lambda_wd * th
        mn = beta1 * float(mo) + (1.0 - beta1) * g
        vn = beta2 * float(vo) + (1.0 - beta2) * g * g
        mhat = mn / bc1
        vhat = vn / bc2
        step.append(alpha * mhat / (math.sqrt(vhat) + eps))
        m_new.append(mn)
        v_new.append(vn)
    return step, m_new, v_new


def adamw_step(theta: list, grad: list, m: list, v: list, t: int, alpha: float,
               lambda_wd: float, beta1: float, beta2: float, eps: float,
               eta: float) -> tuple:
    """One decoupled-AdamW step (Algorithm 2). Inputs are never mutated."""
    _check(theta, grad, m, v, t)
    step, m_new, v_new = _adam_core(theta, grad, m, v, t, alpha, lambda_wd,
                                    beta1, beta2, eps, eta)
    theta_new = [float(th) - eta * (s + lambda_wd * float(th))
                 for th, s in zip(theta, step)]
    return theta_new, m_new, v_new


def adam_l2_step(theta: list, grad: list, m: list, v: list, t: int, alpha: float,
                 lambda_wd: float, beta1: float, beta2: float, eps: float,
                 eta: float) -> tuple:
    """One L2-coupled Adam step: decay only inside the gradient."""
    _check(theta, grad, m, v, t)
    step, m_new, v_new = _adam_core(theta, grad, m, v, t, alpha, lambda_wd,
                                    beta1, beta2, eps, eta)
    theta_new = [float(th) - eta * s for th, s in zip(theta, step)]
    return theta_new, m_new, v_new


def _grads(xs, ys, theta):
    """Gradient of the MSE of y_hat = theta[0] + theta[1]*x on a minibatch."""
    n = len(xs)
    g0 = 0.0
    g1 = 0.0
    for xi, yi in zip(xs, ys):
        r = (theta[0] + theta[1] * xi) - yi
        g0 += r
        g1 += r * xi
    return [2.0 * g0 / n, 2.0 * g1 / n]


def _mse(xs, ys, theta):
    if len(xs) == 0:
        return 0.0
    s = 0.0
    for xi, yi in zip(xs, ys):
        r = (theta[0] + theta[1] * xi) - yi
        s += r * r
    return s / len(xs)


def train_model(x: list, y: list, theta_init: list, steps: int, batch_size: int,
                alpha: float, lambda_wd: float, beta1: float, beta2: float,
                eps: float, eta: float, decoupled: bool, seed: int) -> dict:
    """Fit y_hat = theta[0] + theta[1]*x with AdamW or L2-coupled Adam."""
    if len(x) != len(y):
        raise ValueError("x and y must have equal length")
    if len(theta_init) != 2:
        raise ValueError("theta_init must have exactly two numbers")
    if steps < 0:
        raise ValueError("steps must be >= 0")
    if len(x) > 0 and batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    theta = [float(theta_init[0]), float(theta_init[1])]
    m = [0.0, 0.0]
    v = [0.0, 0.0]
    n = len(x)
    step_fn = adamw_step if decoupled else adam_l2_step
    rng = np.random.default_rng(seed)

    for t in range(1, steps + 1):
        if n == 0:
            break
        if batch_size >= n:
            idx = list(range(n))
        else:
            idx = [int(i) for i in rng.permutation(n)[:min(batch_size, n)]]
        xs = [x[i] for i in idx]
        ys = [y[i] for i in idx]
        g = _grads(xs, ys, theta)
        theta, m, v = step_fn(theta, g, m, v, t, alpha, lambda_wd,
                              beta1, beta2, eps, eta)

    loss = _mse(list(x), list(y), theta) if n > 0 else 0.0
    norm = float(math.sqrt(sum(val * val for val in theta)))
    return {"theta": [float(theta[0]), float(theta[1])],
            "loss": float(loss), "theta_norm": norm}


def cosine_eta(t: int, T_i: int, eta_min: float, eta_max: float) -> float:
    """Cosine-annealing schedule multiplier eta_t."""
    T_i = float(T_i)
    if T_i <= 0:
        raise ValueError("T_i must be > 0")
    return float(eta_min + 0.5 * (eta_max - eta_min) *
                 (1.0 + math.cos(math.pi * t / T_i)))
