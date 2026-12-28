import numpy as np
import pytest

from method import kl_divergence, teacher_probs, teacher_demo, kd_loss, selective_reward


TOL = 1e-9


# ---------------- kl_divergence ----------------

def test_kl_identical_is_zero():
    p = np.array([0.5, 0.5])
    assert kl_divergence(p, p) == pytest.approx(0.0, abs=TOL)


def test_kl_1d_hand_computed():
    p = np.array([1.0, 0.0])
    q = np.array([0.5, 0.5])
    assert kl_divergence(p, q) == pytest.approx(0.6931471805599453, abs=TOL)


def test_kl_clipping_only_q_and_zero_p_cell():
    p = np.array([0.5, 0.5])
    q = np.array([0.0, 1.0])
    expected = 0.5 * np.log(0.5 / 1e-12) + 0.5 * np.log(0.5 / 1.0)
    assert kl_divergence(p, q) == pytest.approx(expected, abs=TOL)


def test_kl_mean_over_rows():
    p = np.array([[1.0, 0.0], [1.0, 0.0]])
    q = np.array([[0.5, 0.5], [0.5, 0.5]])
    # each row sum = log(2); mean = log(2)
    assert kl_divergence(p, q) == pytest.approx(np.log(2.0), abs=TOL)


def test_kl_different_float_dtypes_allowed():
    p = np.array([1.0, 0.0], dtype=np.float32)
    q = np.array([0.5, 0.5], dtype=np.float64)
    assert kl_divergence(p, q) == pytest.approx(0.6931471805599453, abs=TOL)


def test_kl_rejects_int_and_shape_mismatch():
    with pytest.raises(ValueError):
        kl_divergence(np.array([1, 0]), np.array([1, 0]))
    with pytest.raises(ValueError):
        kl_divergence(np.array([0.5, 0.5]), np.array([0.5, 0.25, 0.25]))


# ---------------- teacher_probs ----------------

def test_teacher_probs_decision_ignores_info_answer():
    out = teacher_probs("decision", "totally invalid")
    assert out.shape == (2,)
    assert out.dtype == np.float64
    assert np.allclose(out, [0.1, 0.9], atol=TOL)


def test_teacher_probs_answer_with_info():
    out = teacher_probs("answer", 1, 4)
    assert np.allclose(out, [0.05, 0.85, 0.05, 0.05], atol=TOL)


def test_teacher_probs_answer_none_and_single_option():
    assert np.allclose(teacher_probs("answer", None, 1), [1.0], atol=TOL)
    assert np.allclose(teacher_probs("answer", 0, 1), [1.0], atol=TOL)


def test_teacher_probs_invalid_stage_and_args():
    with pytest.raises(ValueError):
        teacher_probs("Decision", None)
    with pytest.raises(ValueError):
        teacher_probs("answer", 4, 4)
    with pytest.raises(ValueError):
        teacher_probs("answer", None, True)


# ---------------- teacher_demo ----------------

def test_teacher_demo_example():
    res = teacher_demo(0, 1)
    assert res["tokens"][:7] == [1, 2, 7, 8, 11, 9, 11]
    assert res["mask"][:7] == [0, 0, 1, 0, 0, 0, 1]
    assert len(res["tokens"]) == 8 and len(res["mask"]) == 8
    assert res["tokens"][7] == 0 and res["mask"][7] == 0
    assert res["gold"] == 1 and res["info_answer"] == 1


def test_teacher_demo_min_len_and_types():
    res = teacher_demo(3, 0, 1, 7)
    assert res["tokens"] == [1, 5, 7, 8, 10, 9, 10]
    assert res["mask"] == [0, 0, 1, 0, 0, 0, 1]
    assert isinstance(res["tokens"], list)
    assert all(type(x) is int for x in res["tokens"])
    assert type(res["gold"]) is int


def test_teacher_demo_validation():
    with pytest.raises(ValueError):
        teacher_demo(4, 0)
    with pytest.raises(ValueError):
        teacher_demo(0, 4)
    with pytest.raises(ValueError):
        teacher_demo(0, 0, 5)
    with pytest.raises(ValueError):
        teacher_demo(0, 0, 4, 6)


# ---------------- kd_loss ----------------

def test_kd_loss_examples_and_lambda():
    assert kd_loss(np.array([0.5, 0.5]), np.array([0.5, 0.5]), 1.0) == pytest.approx(
        np.log(2.0), abs=TOL
    )
    assert kd_loss(np.array([0.0, 1.0]), np.array([1.0, 0.0]), 0.0) == pytest.approx(
        27.631021115928547, abs=TOL
    )
    # lambda does not affect a cell where teacher == 0; here teacher all nonzero so lambda changes result
    a = kd_loss(np.array([0.5, 0.5]), np.array([0.5, 0.5]), 0.0)
    b = kd_loss(np.array([0.5, 0.5]), np.array([0.5, 0.5]), 2.0)
    assert b > a


def test_kd_loss_teacher_zero_cell_contributes_zero():
    s = np.array([0.0, 1.0])
    t = np.array([0.0, 1.0])
    val = kd_loss(s, t, 1.0)
    assert val == pytest.approx(0.0, abs=TOL)


def test_kd_loss_validation_lambda_first():
    with pytest.raises(ValueError):
        kd_loss(np.array([1.0]), np.array([1.0]), -1.0)
    with pytest.raises(ValueError):
        kd_loss(np.array([1.0]), np.array([1.0]), True)
    with pytest.raises(ValueError):
        kd_loss(np.array([1, 0]), np.array([1.0, 0.0]), 1.0)


# ---------------- selective_reward ----------------

def test_selective_reward_correct_and_false():
    p = np.array([[0.5, 0.5]])
    q = np.array([[0.5, 0.5]])
    assert selective_reward(True, p, q, 0.05) == 1.0
    r = selective_reward(False, p, q, 0.05)
    assert r == 0.0
    assert np.signbit(r) is False


def test_selective_reward_kl_term():
    s = np.array([1.0, 0.0])
    t = np.array([0.5, 0.5])
    assert selective_reward(False, s, t, 0.05) == pytest.approx(-0.03465735902799726, abs=TOL)


def test_selective_reward_validates_even_when_correct():
    with pytest.raises(ValueError):
        selective_reward(True, np.array([1, 0]), np.array([1.0, 0.0]), 0.05)
    with pytest.raises(ValueError):
        selective_reward(True, np.array([[0.5, 0.5]]), np.array([[0.5, 0.5]]), -0.1)
