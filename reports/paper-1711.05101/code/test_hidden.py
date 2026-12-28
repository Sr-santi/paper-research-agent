import numpy as np
import pytest

from method import adam_step, l2_gradient, decoupled_decay, train_adam_variant, evaluate


# ---------------- adam_step ----------------

def test_adam_step_example():
    theta, m, v = adam_step(np.array([1.0]), np.array([0.5]), np.zeros(1), np.zeros(1), 1, 0.1)
    np.testing.assert_allclose(theta, np.array([0.9]), atol=1e-9)
    np.testing.assert_allclose(m, np.array([0.05]), atol=1e-12)
    np.testing.assert_allclose(v, np.array([0.00025]), atol=1e-12)


def test_adam_step_raw_moments_uncorrected():
    # beta1=0.9, beta2=0.999: new_m = 0.9*0.1 + 0.1*2.0 = 0.29; new_v = 0.999*0.5 + 0.001*4 = 0.5035
    new_theta, new_m, new_v = adam_step(
        np.array([0.0]), np.array([2.0]), np.array([0.1]), np.array([0.5]), 3, 0.01
    )
    np.testing.assert_allclose(new_m, np.array([0.29]), atol=1e-12)
    np.testing.assert_allclose(new_v, np.array([0.5035]), atol=1e-12)


def test_adam_step_bias_correction_uses_t():
    # grad=1, m=v=0. t=1: mhat=1, vhat=1 -> update = lr*1/(1+eps)
    th1, _, _ = adam_step(np.array([0.0]), np.array([1.0]), np.zeros(1), np.zeros(1), 1, 0.1)
    np.testing.assert_allclose(th1, np.array([-0.1]), atol=1e-6)
    # t=2 same raw moments: mhat=0.1/(1-0.81)=0.5263..., vhat=0.001/(1-0.998001)=0.5005...
    th2, _, _ = adam_step(np.array([0.0]), np.array([1.0]), np.zeros(1), np.zeros(1), 2, 0.1)
    mhat = 0.1 / (1 - 0.9**2)
    vhat = 0.001 / (1 - 0.999**2)
    expected = -0.1 * mhat / (np.sqrt(vhat) + 1e-8)
    np.testing.assert_allclose(th2, np.array([expected]), atol=1e-6)


def test_adam_step_zero_gradient_no_update():
    theta = np.array([2.0, -3.0])
    out, m, v = adam_step(theta, np.zeros(2), np.zeros(2), np.zeros(2), 1, 0.5)
    np.testing.assert_allclose(out, theta, atol=1e-12)
    np.testing.assert_allclose(m, np.zeros(2), atol=1e-12)
    np.testing.assert_allclose(v, np.zeros(2), atol=1e-12)


def test_adam_step_does_not_mutate_inputs_and_copies():
    theta = np.array([1.0])
    grad = np.array([0.5])
    m = np.array([0.2])
    v = np.array([0.3])
    theta0, grad0, m0, v0 = theta.copy(), grad.copy(), m.copy(), v.copy()
    out, new_m, new_v = adam_step(theta, grad, m, v, 1, 0.1)
    np.testing.assert_array_equal(theta, theta0)
    np.testing.assert_array_equal(grad, grad0)
    np.testing.assert_array_equal(m, m0)
    np.testing.assert_array_equal(v, v0)
    assert out is not theta and new_m is not m and new_v is not v


def test_adam_step_empty_arrays():
    out, m, v = adam_step(np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0), 1, 0.1)
    assert out.shape == (0,) and m.shape == (0,) and v.shape == (0,)


def test_adam_step_validation_errors():
    with pytest.raises(ValueError):
        adam_step(np.zeros(2), np.zeros(3), np.zeros(2), np.zeros(2), 1, 0.1)
    with pytest.raises(ValueError):
        adam_step(np.zeros((2, 2)), np.zeros((2, 2)), np.zeros(4), np.zeros(4), 1, 0.1)
    with pytest.raises(ValueError):
        adam_step(np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1), 0, 0.1)


# ---------------- l2_gradient ----------------

def test_l2_gradient_example_and_zero_lam_copy():
    out = l2_gradient(np.array([2.0, 1.0]), np.array([0.1, 0.2]), 0.5)
    np.testing.assert_allclose(out, np.array([1.1, 0.7]), atol=1e-12)
    dg = np.array([1.0, 2.0])
    out0 = l2_gradient(np.array([5.0, 5.0]), dg, 0.0)
    np.testing.assert_array_equal(out0, dg)
    assert out0 is not dg


def test_l2_gradient_validation_and_empty():
    with pytest.raises(ValueError):
        l2_gradient(np.zeros(2), np.zeros(3), 0.5)
    with pytest.raises(ValueError):
        l2_gradient(np.zeros(2), np.zeros(2), -0.1)
    out = l2_gradient(np.zeros(0), np.zeros(0), 0.5)
    assert out.shape == (0,)


# ---------------- decoupled_decay ----------------

def test_decoupled_decay_example_and_negative_factor():
    out = decoupled_decay(np.array([1.0, 2.0]), 0.1, 0.5)
    np.testing.assert_allclose(out, np.array([0.95, 1.9]), atol=1e-12)
    # factor = 1 - 2*1 = -1, no clipping
    out2 = decoupled_decay(np.array([3.0]), 2.0, 1.0)
    np.testing.assert_allclose(out2, np.array([-3.0]), atol=1e-12)


def test_decoupled_decay_validation():
    with pytest.raises(ValueError):
        decoupled_decay(np.zeros((2, 2)), 0.1, 0.5)
    with pytest.raises(ValueError):
        decoupled_decay(np.zeros(2), -0.1, 0.5)
    with pytest.raises(ValueError):
        decoupled_decay(np.zeros(2), 0.1, float("inf"))


# ---------------- train_adam_variant ----------------

def _quadratic_task(theta, rng):
    # loss = 0.5 * sum(theta^2), grad = theta
    return 0.5 * float(np.sum(theta ** 2)), theta.copy()


def test_train_steps_zero_returns_copy():
    theta0 = np.array([1.0, -2.0])
    out = train_adam_variant(_quadratic_task, theta0, 0, 0.1, 0.0, True, 0)
    np.testing.assert_array_equal(out, theta0)
    assert out is not theta0


def test_train_same_seed_same_result_and_no_weight_decay_matches():
    out1 = train_adam_variant(_quadratic_task, np.array([1.0, 2.0]), 5, 0.1, 0.0, False, 7)
    out2 = train_adam_variant(_quadratic_task, np.array([1.0, 2.0]), 5, 0.1, 0.0, False, 7)
    np.testing.assert_allclose(out1, out2, atol=1e-12)
    # with wd=0 the two variants must agree
    out3 = train_adam_variant(_quadratic_task, np.array([1.0, 2.0]), 5, 0.1, 0.0, True, 7)
    np.testing.assert_allclose(out1, out3, atol=1e-12)


def test_train_rng_passed_same_and_advances():
    seen = []

    def task(theta, rng):
        seen.append(rng.random())
        return 0.0, np.zeros_like(theta)

    train_adam_variant(task, np.zeros(1), 3, 0.1, 0.0, False, 42)
    assert len(seen) == 3
    expected = np.random.default_rng(42).random(3)
    np.testing.assert_allclose(seen, expected, atol=1e-12)


def test_train_variant_differs_with_wd():
    out_l2 = train_adam_variant(_quadratic_task, np.array([1.0]), 1, 0.1, 0.5, False, 0)
    out_dec = train_adam_variant(_quadratic_task, np.array([1.0]), 1, 0.1, 0.5, True, 0)
    assert not np.allclose(out_l2, out_dec, atol=1e-12)
    # decoupled: adam step on grad=1 (theta=1) then multiply by (1-lr*wd)
    th_step, _, _ = adam_step(np.array([1.0]), np.array([1.0]), np.zeros(1), np.zeros(1), 1, 0.1)
    expected_dec = (1.0 - 0.1 * 0.5) * th_step
    np.testing.assert_allclose(out_dec, expected_dec, atol=1e-9)


def test_train_validation_and_theta_copy_protection():
    def bad_task(theta, rng):
        theta[:] = 99.0
        return 0.0, np.zeros(1)

    out = train_adam_variant(bad_task, np.array([1.0]), 1, 0.1, 0.0, False, 0)
    # zero grad -> theta unchanged (task mutation must not leak)
    np.testing.assert_allclose(out, np.array([1.0]), atol=1e-12)

    with pytest.raises(ValueError):
        train_adam_variant(_quadratic_task, np.zeros((2, 2)), 1, 0.1, 0.0, False, 0)
    with pytest.raises(ValueError):
        train_adam_variant(_quadratic_task, np.zeros(1), -1, 0.1, 0.0, False, 0)
    with pytest.raises(ValueError):
        train_adam_variant(lambda th, rng: (0.0, np.zeros(2)), np.zeros(1), 1, 0.1, 0.0, False, 0)
    with pytest.raises(ValueError):
        train_adam_variant(_quadratic_task, np.zeros(1), 1, 0.1, 0.0, 1, 0)


# ---------------- evaluate ----------------

def test_evaluate_example_and_single_call():
    calls = []

    def task(theta):
        calls.append(theta.copy())
        return float(np.sum(theta ** 2)), np.zeros_like(theta)

    res = evaluate(task, np.array([3.0]))
    assert isinstance(res, float)
    np.testing.assert_allclose(res, 9.0, atol=1e-12)
    assert len(calls) == 1


def test_evaluate_empty_and_validation():
    def task(theta):
        assert theta.shape == (0,)
        return 1.5, np.zeros(0)

    assert evaluate(task, []) == 1.5
    with pytest.raises(ValueError):
        evaluate(lambda th: (0.0, np.zeros(1)), np.zeros((2, 2)))
