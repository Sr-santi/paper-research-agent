import numpy as np


def make_task(n_total: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    x = np.zeros((n_total, 6), dtype=np.float32)
    x[:, :2] = rng.uniform(0, 1, (n_total, 2)).astype(np.float32)
    a = (x[:, 0] > 0.5).astype(np.int64)
    b = (x[:, 1] > 0.5).astype(np.int64)
    x[:, 2] = (a ^ b).astype(np.float32)
    x[:, 3:6] = rng.normal(0, 1, (n_total, 3)).astype(np.float32)
    y = (a ^ b).astype(np.int64)
    r = np.zeros((n_total, 12), dtype=np.int64)
    r[:, 0] = a
    r[:, 1] = b
    r[:, 2] = a * b
    r[:, 3] = a | b
    r[:, 4] = a + b
    r[:, 5] = (a != b).astype(np.int64)
    r[:, 6] = a
    r[:, 7] = b
    r[:, 8] = a
    r[:, 9] = b
    r[:, 10] = a ^ b
    r[:, 11] = np.clip(
        np.floor(2.0 * np.round(x[:, 0].astype(np.float64), 6)), 0, 2
    ).astype(np.int64)
    return {"x": x, "y": y, "r": r}


def split_data(task: dict, n_train: int, n_val: int, n_test: int, seed: int) -> dict:
    n_total = task["x"].shape[0]
    if n_train + n_val + n_test > n_total:
        raise ValueError("n_train + n_val + n_test exceeds n_total")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_total)
    idx = {
        "train": perm[:n_train],
        "val": perm[n_train:n_train + n_val],
        "test": perm[n_train + n_val:n_train + n_val + n_test],
    }
    return {
        k: {"x": task["x"][i], "y": task["y"][i], "r": task["r"][i]}
        for k, i in idx.items()
    }


def init_params(seed: int, n_in: int = 6, hidden: int = 16,
                n_classes: int = 2, n_rat: int = 12) -> dict:
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, 0.1, (n_in, hidden))
    b1 = np.zeros(hidden)
    W2l = rng.normal(0, 0.1, (hidden, n_classes))
    b2l = np.zeros(n_classes)
    W2r = rng.normal(0, 0.1, (hidden, n_rat))
    b2r = np.zeros(n_rat)
    return {"W1": W1, "b1": b1, "W2l": W2l, "b2l": b2l,
            "W2r": W2r, "b2r": b2r}


def _label_loss_and_grads(X, y, params, n_classes):
    h = np.tanh(X @ params["W1"] + params["b1"])
    logits = h @ params["W2l"] + params["b2l"]
    m = logits - logits.max(axis=1, keepdims=True)
    logp = m - np.log(np.exp(m).sum(axis=1, keepdims=True))
    n = X.shape[0]
    onehot = np.zeros_like(logits)
    onehot[np.arange(n), y] = 1.0
    loss = float(-logp[np.arange(n), y].mean())
    dlogits = (np.exp(logp) - onehot) / n
    g = {"W2l": h.T @ dlogits, "b2l": dlogits.sum(axis=0)}
    dh = dlogits @ params["W2l"].T
    return h, loss, g, dh


def _rationale_loss_and_grads(h, r, params):
    z = h @ params["W2r"] + params["b2r"]
    p = 1.0 / (1.0 + np.exp(-z))
    r64 = r.astype(np.float64)
    eps = 1e-12
    bce = -(r64 * np.log(p + eps) + (1.0 - r64) * np.log(1.0 - p + eps))
    loss = float(bce.mean())
    n, k = r64.shape
    dz = (p - r64) / (n * k)
    g = {"W2r": h.T @ dz, "b2r": dz.sum(axis=0)}
    return loss, g, dz @ params["W2r"].T


def fit_label(X: np.ndarray, y: np.ndarray, seed: int, n_classes: int = 2,
              hidden: int = 16, steps: int = 200, lr: float = 0.1) -> dict:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    if y.size and (y.min() < 0 or y.max() >= n_classes):
        raise ValueError("y values out of range")
    params = init_params(seed, X.shape[1], hidden, n_classes)
    loss = None
    for _ in range(steps):
        h, loss, g, dh = _label_loss_and_grads(X, y, params, n_classes)
        dz = dh * (1.0 - h * h)
        g["W1"] = X.T @ dz
        g["b1"] = dz.sum(axis=0)
        for k in ("W1", "b1", "W2l", "b2l"):
            params[k] = params[k] - lr * g[k]
    if loss is None:
        _, loss, _, _ = _label_loss_and_grads(X, y, params, n_classes)
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v)
           for k, v in params.items()}
    out["W2r"] = np.zeros((params["W1"].shape[1], 12))
    out["b2r"] = np.zeros(12)
    out["loss"] = np.float64(loss)
    return out


def multitask_loss_and_step(X: np.ndarray, y: np.ndarray, r: np.ndarray,
                            params: dict, alpha: float, lr: float,
                            steps: int = 200) -> dict:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    r64 = np.asarray(r, dtype=np.float64)
    n_classes = params["W2l"].shape[1]
    label_loss = rationale_loss = None
    for _ in range(steps):
        h, label_loss, gl, dh_l = _label_loss_and_grads(X, y, params, n_classes)
        rationale_loss, gr, dh_r = _rationale_loss_and_grads(h, r64, params)
        dh = alpha * dh_l + (1.0 - alpha) * dh_r
        dz = dh * (1.0 - h * h)
        g = {
            "W1": X.T @ dz,
            "b1": dz.sum(axis=0),
            "W2l": alpha * gl["W2l"],
            "b2l": alpha * gl["b2l"],
            "W2r": (1.0 - alpha) * gr["W2r"],
            "b2r": (1.0 - alpha) * gr["b2r"],
        }
        # the given dict is updated in place (keys rebound, arrays replaced)
        for k in ("W1", "b1", "W2l", "b2l", "W2r", "b2r"):
            params[k] = params[k] - lr * g[k]
    if label_loss is None:
        h, label_loss, _, _ = _label_loss_and_grads(X, y, params, n_classes)
        rationale_loss, _, _ = _rationale_loss_and_grads(h, r64, params)
    out = dict(params)
    out["label_loss"] = np.float64(label_loss)
    out["rationale_loss"] = np.float64(rationale_loss)
    return out


def predict(X: np.ndarray, params: dict) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    if X.ndim != 2:
        raise ValueError("X must be 2-D")
    h = np.tanh(X @ params["W1"] + params["b1"])
    logits = h @ params["W2l"] + params["b2l"]
    return np.argmax(logits, axis=1).astype(np.int64)


def evaluate(X: np.ndarray, y_true: np.ndarray, params: dict) -> float:
    pred = predict(X, params)
    y_true = np.asarray(y_true, dtype=np.int64)
    if y_true.shape[0] != pred.shape[0]:
        raise ValueError("shape mismatch")
    return float(np.mean(pred == y_true))
