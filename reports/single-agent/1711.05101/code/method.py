"""Core optimizers from Loshchilov & Hutter, "Decoupled Weight Decay Regularization".

Contract
--------
adam_l2_step(theta, grad, m, v, t, lr, weight_decay, beta1=0.9,
             beta2=0.999, eps=1e-8, schedule=1.0)
    One Adam step using the common L2-regularized gradient:
        g_t = grad + weight_decay * theta
    and then the usual Adam moment and bias-correction steps.

adamw_step(...)
    One AdamW step with decoupled weight decay. The moments use only `grad`;
    weight decay is applied directly to theta, separately from the adaptive
    update:
        theta <- theta - schedule * (lr * m_hat / (sqrt(v_hat) + eps)
                                     + weight_decay * theta)

Both functions take torch tensors for theta, grad, m and v and return
(theta_new, m_new, v_new) without modifying the input tensors in place.
`t` is the 1-based update number.  `schedule` is the schedule multiplier eta_t
from Algorithm 2 of the paper (1.0 for a constant schedule).
"""

import torch


def adam_l2_step(theta, grad, m, v, t, lr, weight_decay,
                 beta1=0.9, beta2=0.999, eps=1e-8, schedule=1.0):
    """Adam with L2 regularization folded into the gradient (Algorithm 2, L2)."""
    if t < 1:
        raise ValueError("t must be >= 1")
    g = grad + weight_decay * theta
    m_new = beta1 * m + (1.0 - beta1) * g
    v_new = beta2 * v + (1.0 - beta2) * g * g
    m_hat = m_new / (1.0 - beta1 ** t)
    v_hat = v_new / (1.0 - beta2 ** t)
    theta_new = theta - schedule * lr * m_hat / (torch.sqrt(v_hat) + eps)
    return theta_new, m_new, v_new


def adamw_step(theta, grad, m, v, t, lr, weight_decay,
               beta1=0.9, beta2=0.999, eps=1e-8, schedule=1.0):
    """AdamW: Adam with weight decay decoupled from the adaptive update."""
    if t < 1:
        raise ValueError("t must be >= 1")
    m_new = beta1 * m + (1.0 - beta1) * grad
    v_new = beta2 * v + (1.0 - beta2) * grad * grad
    m_hat = m_new / (1.0 - beta1 ** t)
    v_hat = v_new / (1.0 - beta2 ** t)
    theta_new = theta - schedule * (
        lr * m_hat / (torch.sqrt(v_hat) + eps) + weight_decay * theta
    )
    return theta_new, m_new, v_new


# Common alternative names for the same two contract functions.
adam_l2_update = adam_l2_step
adamw_update = adamw_step
