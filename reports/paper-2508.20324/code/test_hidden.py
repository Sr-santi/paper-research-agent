import numpy as np
import pytest

from method import (
    teacher_distribution,
    sample_action,
    distill_step,
    selective_reward,
    binary_reward,
)


def softmax(x):
    x = np.asarray(x, dtype=float)
    e = np.exp(x - np.max(x))
    return e / e.sum()


# ---------------- teacher_distribution ----------------

def test_teacher_distribution_shape_dtype_and_sum():
    p = teacher_distribution(np.array([1.0, 0.0, 0.0, 0.0]), 0)
    assert isinstance(p, np.ndarray)
    assert p.shape == (4,)
    assert p.dtype == np.float64
    assert np.all(p >= 0)
    assert np.isclose(p.sum(), 1.0, atol=1e-8)


def test_teacher_distribution_matches_formula_for_seed():
    seed = 123
    state = np.array([0.5, -1.0, 2.0, 0.25])
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((4, 4))
    logits = W @ state
    expected = softmax(logits)
    got = teacher_distribution(state, seed)
    assert np.allclose(got, expected, atol=1e-8)


def test_teacher_distribution_same_seed_same_result():
    state = np.array([0.1, 0.2, 0.3, 0.4])
    a = teacher_distribution(state, 7)
    b = teacher_distribution(state, 7)
    assert np.allclose(a, b, atol=0)


def test_teacher_distribution_different_seed_changes_result():
    state = np.array([1.0, 2.0, -1.0, 0.5])
    a = teacher_distribution(state, 0)
    b = teacher_distribution(state, 1)
    assert not np.allclose(a, b, atol=1e-8)


def test_teacher_distribution_state_changes_result():
    a = teacher_distribution(np.array([0.0, 0.0, 0.0, 0.0]), 5)
    b = teacher_distribution(np.array([1.0, 0.0, 0.0, 0.0]), 5)
    assert not np.allclose(a, b, atol=1e-8)


def test_teacher_distribution_scale_of_state_matters():
    # Since logits = W @ state, scaling state changes logits and thus probs.
    state = np.array([1.0, 0.0, 0.0, 0.0])
    a = teacher_distribution(state, 0)
    b = teacher_distribution(2 * state, 0)
    assert not np.allclose(a, b, atol=1e-8)


def test_teacher_distribution_invalid_state_raises():
    with pytest.raises(ValueError):
        teacher_distribution(np.array([1.0, 2.0, 3.0]), 0)
    with pytest.raises(ValueError):
        teacher_distribution(np.zeros((4, 1)), 0)


# ---------------- sample_action ----------------

def test_sample_action_deterministic_for_seed():
    logits = np.array([0.5, 1.0, -0.3, 0.2])
    a = sample_action(logits, 11)
    b = sample_action(logits, 11)
    assert a == b
    assert isinstance(a, int)
    assert 0 <= a <= 3


def test_sample_action_strong_logit_returns_that_action():
    logits = np.array([10.0, 0.0, 0.0, 0.0])
    assert sample_action(logits, 0) == 0
    assert sample_action(logits, 1) == 0
    assert sample_action(logits, 2) == 0


def test_sample_action_different_seeds_can_differ():
    logits = np.array([0.0, 0.0, 0.0, 0.0])
    vals = {sample_action(logits, s) for s in range(30)}
    # With 30 seeds and uniform probs, we expect more than one action.
    assert len(vals) > 1


def test_sample_action_invalid_logits_raise():
    with pytest.raises(ValueError):
        sample_action(np.array([1.0, 2.0, 3.0]), 0)
    with pytest.raises(ValueError):
        sample_action(np.array([1.0, np.nan, 0.0, 0.0]), 0)
    with pytest.raises(ValueError):
        sample_action(np.array([1.0, np.inf, 0.0, 0.0]), 0)


# ---------------- distill_step ----------------

def test_distill_step_empty_steps_returns_unchanged_copy():
    W = np.arange(16, dtype=float).reshape(4, 4)
    W_copy = W.copy()
    out = distill_step(W, [], lr=1e-2)
    assert out.shape == (4, 4)
    assert np.allclose(out, W_copy, atol=0)
    assert out is not W


def test_distill_step_gradient_formula_single_step():
    W = np.zeros((4, 4))
    state = np.array([1.0, 2.0, -1.0, 0.5])
    action = 2
    tl = np.array([0.3, -0.1, 1.2, 0.0])
    lr = 0.1
    p_s = softmax(W @ state)
    p_t = softmax(tl)
    e = np.zeros(4)
    e[action] = 1.0
    g = 2 * p_s - (p_t + e)
    expected = W - lr * np.outer(g, state)
    out = distill_step(W, [{"state": state, "action": action, "teacher_logits": tl}], lr=lr)
    assert isinstance(out, np.ndarray)
    assert out.shape == (4, 4)
    assert np.allclose(out, expected, atol=1e-8)


def test_distill_step_moves_column_to_increase_correct_logit():
    W = np.zeros((4, 4))
    state = np.array([1.0, 0.0, 0.0, 0.0])
    tl = np.zeros(4)
    lr = 0.1
    out = distill_step(W, [{"state": state, "action": 0, "teacher_logits": tl}], lr=lr)
    before = (W @ state)[0]
    after = (out @ state)[0]
    assert after > before


def test_distill_step_mean_over_multiple_steps():
    W = np.zeros((4, 4))
    steps = [
        {"state": np.array([1.0, 0.0, 0.0, 0.0]), "action": 0, "teacher_logits": np.zeros(4)},
        {"state": np.array([0.0, 1.0, 0.0, 0.0]), "action": 1, "teacher_logits": np.array([0.1, 0.2, 0.3, 0.4])},
    ]
    lr = 0.05
    total = np.zeros((4, 4))
    for st in steps:
        st_state = st["state"]
        ps = softmax(W @ st_state)
        pt = softmax(st["teacher_logits"])
        e = np.zeros(4)
        e[st["action"]] = 1.0
        g = 2 * ps - (pt + e)
        total += np.outer(g, st_state)
    expected = W - lr * (total / len(steps))
    out = distill_step(W, steps, lr=lr)
    assert np.allclose(out, expected, atol=1e-8)


def test_distill_step_wrong_shapes_raise():
    with pytest.raises(ValueError):
        distill_step(np.zeros((3, 4)), [])
    with pytest.raises(ValueError):
        distill_step(np.zeros((4, 4)), [
            {"state": np.array([1.0, 2.0]), "action": 0, "teacher_logits": np.zeros(4)}
        ])
    with pytest.raises(ValueError):
        distill_step(np.zeros((4, 4)), [
            {"state": np.zeros(4), "action": 0, "teacher_logits": np.zeros(3)}
        ])


# ---------------- selective_reward ----------------

def test_selective_reward_correct_action_is_one():
    logits = np.array([0.2, -0.5, 1.0, 0.0])
    r = selective_reward(1, 1, logits, logits, 0.1)
    assert isinstance(r, float)
    assert r == 1.0
    assert selective_reward(3, 3, logits + 1.0, logits, 0.5) == 1.0


def test_selective_reward_incorrect_same_distributions_zero():
    logits = np.array([0.2, -0.5, 1.0, 0.0])
    r = selective_reward(0, 1, logits, logits, 0.1)
    assert isinstance(r, float)
    assert np.isclose(r, 0.0, atol=1e-12)


def test_selective_reward_kl_value_and_beta_scaling():
    s = np.array([0.0, 0.0, 0.0, 0.0])
    t = np.array([1.0, 0.0, 0.0, 0.0])
    ps = softmax(s)
    pt = softmax(t)
    kl = np.sum(pt * (np.log(pt) - np.log(ps)))
    r1 = selective_reward(0, 1, s, t, beta=0.1)
    r2 = selective_reward(0, 1, s, t, beta=0.2)
    assert np.isclose(r1, -0.1 * kl, atol=1e-8)
    assert np.isclose(r2, -0.2 * kl, atol=1e-8)
    assert r1 < 0


def test_selective_reward_invalid_logits_raise():
    ok = np.zeros(4)
    with pytest.raises(ValueError):
        selective_reward(0, 1, np.zeros(3), ok)
    with pytest.raises(ValueError):
        selective_reward(0, 1, ok, np.zeros(3))
    with pytest.raises(ValueError):
        selective_reward(0, 1, np.array([0.0, np.nan, 0.0, 0.0]), ok)
    with pytest.raises(ValueError):
        selective_reward(0, 1, ok, np.array([0.0, np.inf, 0.0, 0.0]))


# ---------------- binary_reward ----------------

def test_binary_reward_values_and_types():
    a = binary_reward(2, 2)
    b = binary_reward(0, 2)
    c = binary_reward(3, 1)
    assert a == 1.0 and isinstance(a, float)
    assert b == 0.0 and isinstance(b, float)
    assert c == 0.0 and isinstance(c, float)
    assert not isinstance(a, int)
