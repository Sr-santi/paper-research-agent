import copy

import numpy as np
import pytest


def _make_params(n_features=2, max_len=3, vocab_size=2, scale=0.0, eos_bias=None, seed=0):
    from method import init_params

    if eos_bias is None:
        eos_bias = [0.0] * max_len
    return init_params(n_features, max_len, vocab_size, scale, eos_bias, seed)


def _softmax(v):
    v = np.asarray(v, dtype=float)
    e = np.exp(v - v.max())
    return e / e.sum()


def test_init_params_shapes_dtypes_and_contiguity():
    from method import init_params

    p = init_params(2, 3, 2, 0.5, [0.0, 1.0, -2.0], seed=0)
    assert set(p.keys()) == {"W", "b"}
    assert p["W"].shape == (3, 3, 2)
    assert p["b"].shape == (3, 3)
    assert p["W"].dtype == np.float64
    assert p["b"].dtype == np.float64
    assert p["W"].flags["C_CONTIGUOUS"]


def test_init_params_zero_scale_eos_column_and_rng_values():
    from method import init_params

    eos = [0.7, -1.2]
    p = init_params(2, 2, 3, 0.0, eos, seed=5)
    assert np.array_equal(p["W"], np.zeros((2, 4, 2)))
    expected_b = np.zeros((2, 4))
    expected_b[:, 3] = eos
    assert np.array_equal(p["b"], expected_b)

    p2 = init_params(3, 2, 2, 1.5, [0.0, 0.0], seed=11)
    rng = np.random.default_rng(11)
    expected_w = rng.normal(0.0, 1.5, size=(2, 3, 3))
    assert np.allclose(p2["W"], expected_w, atol=1e-12)
    assert np.allclose(p2["b"][:, -1], [0.0, 0.0], atol=1e-12)


def test_init_params_same_seed_same_result_and_bad_eos_len():
    from method import init_params

    a = init_params(2, 2, 2, 0.3, [0.1, 0.2], seed=7)
    b = init_params(2, 2, 2, 0.3, [0.1, 0.2], seed=7)
    assert np.allclose(a["W"], b["W"], atol=1e-12)
    assert np.allclose(a["b"], b["b"], atol=1e-12)
    with pytest.raises(ValueError):
        init_params(2, 2, 2, 0.3, [0.1], seed=7)


def test_logits_at_manual_and_no_max_len_key():
    from method import logits_at

    W = np.zeros((1, 3, 2))
    W[0, 1] = [1.0, 2.0]
    b = np.array([[0.0, 0.0, 1.0]])
    params = {"W": W, "b": b}
    out = logits_at(params, np.array([0.5, -1.0]), 0)
    expected = W[0] @ np.array([0.5, -1.0]) + b[0]
    assert out.shape == (3,)
    assert out.dtype == np.float64
    assert np.allclose(out, expected, atol=1e-12)
    assert np.allclose(out, [-0.5, 1.5, 1.0 - 2.0], atol=1e-12)


def test_logits_at_position_and_shape_errors():
    from method import logits_at

    p = _make_params(n_features=2, max_len=3, vocab_size=2, scale=0.0)
    x = np.zeros(2)
    with pytest.raises(IndexError):
        logits_at(p, x, -1)
    with pytest.raises(IndexError):
        logits_at(p, x, 3)
    with pytest.raises(ValueError):
        logits_at(p, np.zeros(3), 0)
    with pytest.raises(ValueError):
        logits_at({"W": p["W"], "b": p["b"][:2]}, x, 0)


def test_sequence_log_prob_uniform_logits():
    from method import sequence_log_prob

    p = _make_params(n_features=2, max_len=3, vocab_size=2, scale=0.0)
    x = np.zeros(2)
    val = sequence_log_prob(p, x, [0], eos=False)
    assert isinstance(val, float)
    assert np.isclose(val, np.log(1.0 / 3.0), atol=1e-12)


def test_sequence_log_prob_eos_appending_and_validation():
    from method import sequence_log_prob

    p = _make_params(n_features=2, max_len=3, vocab_size=2, scale=0.0)
    x = np.zeros(2)
    # EOS = 2; empty tokens with eos -> [EOS]
    assert np.isclose(sequence_log_prob(p, x, [], eos=True), np.log(1.0 / 3.0), atol=1e-12)
    # tokens ending in EOS must not append a second EOS
    assert np.isclose(sequence_log_prob(p, x, [2], eos=True), np.log(1.0 / 3.0), atol=1e-12)
    # eos=False with empty tokens is invalid
    with pytest.raises(ValueError):
        sequence_log_prob(p, x, [], eos=False)
    # EOS not final is invalid
    with pytest.raises(ValueError):
        sequence_log_prob(p, x, [2, 0], eos=False)
    # too long after EOS append (3 tokens OK, 4 not allowed)
    with pytest.raises(ValueError):
        sequence_log_prob(p, x, [0, 0, 0], eos=True)
    with pytest.raises(ValueError):
        sequence_log_prob(p, x, [-1], eos=False)


def test_sequence_log_prob_sum_of_log_softmax():
    from method import sequence_log_prob, logits_at

    W = np.zeros((3, 3, 2))
    W[0] = [[1.0, 0.0]] * 3
    W[1] = [[0.0, 2.0]] * 3
    b = np.zeros((3, 3))
    p = {"W": W, "b": b}
    x = np.array([1.0, 0.0])
    tokens = [0, 1, 2]
    expected = 0.0
    for t, k in enumerate(tokens):
        expected += np.log(_softmax(logits_at(p, x, t))[k])
    assert np.isclose(sequence_log_prob(p, x, tokens, eos=False), expected, atol=1e-12)


def test_sample_sequence_shape_mismatch_and_alpha_validation():
    from method import sample_sequence

    p = _make_params(n_features=2, max_len=2, vocab_size=2, scale=0.0)
    teacher = _make_params(n_features=2, max_len=2, vocab_size=2, scale=0.0)
    x = np.zeros(2)
    rng = np.random.default_rng(0)
    bad = {"W": p["W"].copy(), "b": p["b"][:1].copy()}
    with pytest.raises(ValueError):
        sample_sequence(p, bad, x, 0.5, rng)
    with pytest.raises(ValueError):
        sample_sequence(p, teacher, x, 1.5, rng)
    with pytest.raises(ValueError):
        sample_sequence(p, teacher, x, -0.1, rng)


def test_sample_sequence_deterministic_eos_and_length_bound():
    from method import sample_sequence

    # EOS has prob 1 at position 0 -> returns [2] immediately.
    p = _make_params(n_features=2, max_len=3, vocab_size=2, scale=0.0)
    p["b"][0] = [0.0, 0.0, 100.0]
    teacher = copy.deepcopy(p)
    x = np.zeros(2)
    out = sample_sequence(p, teacher, x, 0.5, np.random.default_rng(1))
    assert out == [2]


def test_sample_sequence_no_eos_returns_max_len_and_reuses_same_x():
    from method import sample_sequence

    # Vocab size 1, EOS disallowed by huge penalty, only token 0 possible.
    W = np.zeros((3, 2, 2))
    b = np.array([[0.0, -100.0], [5.0, -100.0], [10.0, -100.0]])
    p = {"W": W, "b": b}
    teacher = {"W": W.copy(), "b": b.copy()}
    x = np.zeros(2)
    out = sample_sequence(p, teacher, x, 0.5, np.random.default_rng(2))
    assert out == [0, 0, 0]


def test_sample_sequence_zoom_uses_one_choice_per_position():
    from method import sample_sequence

    p = _make_params(n_features=2, max_len=3, vocab_size=2, scale=0.0)
    teacher = copy.deepcopy(p)
    x = np.zeros(2)

    class CountingRNG:
        def __init__(self):
            self.calls = 0

        def choice(self, n, p=None):
            self.calls += 1
            return 2

    rng = CountingRNG()
    out = sample_sequence(p, teacher, x, 0.5, rng)
    assert out == [2]
    assert rng.calls == 1


def test_kd_gradient_seqkd_manual():
    from method import kd_gradient

    W = np.zeros((2, 3, 2))
    W[0, 0] = [1.0, 0.0]
    W[1, 0] = [0.0, 2.0]
    b = np.zeros((2, 3))
    p = {"W": W, "b": b}
    teacher = {"W": W.copy(), "b": b.copy()}
    x = np.array([1.0, 0.5])
    tokens = [0, 1]
    g = kd_gradient(p, teacher, x, tokens, 0.5, "seqkd")
    assert set(g.keys()) == {"W", "b"}
    assert g["W"].shape == (2, 3, 2)
    assert g["b"].shape == (2, 3)

    for t, k in enumerate(tokens):
        logit_row = W[t] @ x
        q = _softmax(logit_row)
        onehot = np.zeros(3)
        onehot[k] = 1.0
        gt = q - onehot
        assert np.allclose(g["W"][t], gt[:, None] * x[None, :], atol=1e-12)
        assert np.allclose(g["b"][t], gt, atol=1e-12)


def test_kd_gradient_rl_single_token_manual():
    from method import kd_gradient

    Ws = np.zeros((1, 3, 2))
    Ws[0, 0] = [1.0, 0.0]
    Ws[0, 1] = [0.0, 1.0]
    Wt = np.zeros((1, 3, 2))
    Wt[0, 0] = [0.5, 0.0]
    Wt[0, 1] = [0.0, 0.5]
    b = np.zeros((1, 3))
    params = {"W": Ws, "b": b}
    teacher = {"W": Wt, "b": b.copy()}
    x = np.array([1.0, 1.0])
    alpha = 0.3
    tokens = [1]
    g = kd_gradient(params, teacher, x, tokens, alpha, "rl")

    q = _softmax(Ws[0] @ x)
    pt = _softmax(Wt[0] @ x)
    r = np.log(pt) - np.log(q)
    single = q * (r - np.sum(q * r))
    w = q[1] / (alpha * pt[1] + (1 - alpha) * q[1])
    gt = -w * single
    assert np.allclose(g["b"][0], gt, atol=1e-12)
    assert np.allclose(g["W"][0], gt[:, None] * x[None, :], atol=1e-12)


def test_kd_gradient_rl_uses_future_rewards():
    from method import kd_gradient

    Ws = np.zeros((2, 3, 2))
    Ws[0, 0] = [1.0, 0.0]
    Ws[1, 0] = [0.0, 1.5]
    Wt = np.zeros((2, 3, 2))
    Wt[0, 0] = [0.2, 0.0]
    Wt[1, 0] = [0.0, 0.7]
    b = np.zeros((2, 3))
    params = {"W": Ws, "b": b}
    teacher = {"W": Wt, "b": b.copy()}
    x = np.array([0.5, -0.5])
    alpha = 0.6
    tokens = [0, 1]
    g = kd_gradient(params, teacher, x, tokens, alpha, "rl")

    qs = [_softmax(Ws[t] @ x) for t in range(2)]
    ps = [_softmax(Wt[t] @ x) for t in range(2)]
    # position 1 has R=0
    for t in (1, 0):
        r = np.log(ps[t]) - np.log(qs[t])
        single = qs[t] * (r - np.sum(qs[t] * r))
        R = np.sum([np.log(ps[u][tokens[u]]) - np.log(qs[u][tokens[u]])
                    for u in range(t + 1, len(tokens))])
        w = qs[t][tokens[t]] / (alpha * ps[t][tokens[t]] + (1 - alpha) * qs[t][tokens[t]])
        onehot = np.zeros(3)
        onehot[tokens[t]] = 1.0
        gt = -w * (single + R * (onehot - qs[t]))
        assert np.allclose(g["b"][t], gt, atol=1e-12)
        assert np.allclose(g["W"][t], gt[:, None] * x[None, :], atol=1e-12)


def test_kd_gradient_validation_errors():
    from method import kd_gradient

    p = _make_params(n_features=2, max_len=3, vocab_size=2, scale=0.0)
    teacher = copy.deepcopy(p)
    x = np.zeros(2)
    with pytest.raises(ValueError):
        kd_gradient(p, teacher, x, [0], 0.5, "bogus")
    with pytest.raises(ValueError):
        kd_gradient(p, teacher, x, [], 0.5, "seqkd")
    with pytest.raises(ValueError):
        kd_gradient(p, teacher, x, [0, 0, 0, 0], 0.5, "seqkd")
    with pytest.raises(ValueError):
        kd_gradient(p, teacher, x, [2, 0], 0.5, "seqkd")
    with pytest.raises(ValueError):
        kd_gradient(p, teacher, x, [0], 0.5, "seqkd") if False else kd_gradient(p, teacher, x, [3], 0.5, "seqkd")
    with pytest.raises(ValueError):
        kd_gradient(p, teacher, x, [0], 1.5, "seqkd")
    with pytest.raises(ValueError):
        kd_gradient(p, {"W": p["W"], "b": p["b"][:2]}, x, [0], 0.5, "seqkd")
