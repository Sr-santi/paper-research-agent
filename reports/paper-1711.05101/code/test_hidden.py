import math
import numpy as np
import pytest

from method import adamw_step, adam_l2_step, train_model, cosine_eta


def test_adamw_step_contract_example():
    theta, m, v = adamw_step([1.0], [0.0], [0.0], [0.0], 1, 0.001, 0.1, 0.9, 0.999, 1e-8, 1.0)
    assert theta == pytest.approx([0.8990000001], abs=1e-6)
    assert m == pytest.approx([0.01], abs=1e-12)
    assert v == pytest.approx([1e-5], abs=1e-12)


def test_adam_l2_step_contract_example():
    theta, m, v = adam_l2_step([1.0], [0.0], [0.0], [0.0], 1, 0.001, 0.1, 0.9, 0.999, 1e-8, 1.0)
    assert theta == pytest.approx([0.9990000001], abs=1e-6)
    assert m == pytest.approx([0.01], abs=1e-12)
    assert v == pytest.approx([1e-5], abs=1e-12)


def test_decoupled_vs_l2_only_differs_by_extra_decay_term():
    kwargs = dict(t=3, alpha=0.01, lambda_wd=0.2, beta1=0.8, beta2=0.95, eps=1e-8, eta=0.5)
    theta = [1.0, -2.0]
    grad = [0.3, 0.4]
    m = [0.1, -0.1]
    v = [0.2, 0.3]
    theta_w, m_w, v_w = adamw_step(theta, grad, m, v, **kwargs)
    theta_l, m_l, v_l = adam_l2_step(theta, grad, m, v, **kwargs)
    assert m_w == pytest.approx(m_l, abs=1e-15)
    assert v_w == pytest.approx(v_l, abs=1e-15)
    assert theta_w == pytest.approx([theta_l[i] - 0.5 * 0.2 * theta[i] for i in range(2)], abs=1e-12)


def test_both_steps_do_not_mutate_inputs_and_return_floats():
    theta = [1, 2]
    grad = [0.5, 0.5]
    m = [0, 0]
    v = [0, 0]
    for fn in (adamw_step, adam_l2_step):
        theta_before = list(theta)
        grad_before = list(grad)
        m_before = list(m)
        v_before = list(v)
        out_theta, out_m, out_v = fn(theta, grad, m, v, 1, 0.01, 0.1, 0.9, 0.999, 1e-8, 1.0)
        assert theta == theta_before
        assert grad == grad_before
        assert m == m_before
        assert v == v_before
        assert all(isinstance(x, float) for x in out_theta + out_m + out_v)


def test_both_steps_empty_lists_return_empty():
    for fn in (adamw_step, adam_l2_step):
        out = fn([], [], [], [], 1, 0.01, 0.1, 0.9, 0.999, 1e-8, 1.0)
        assert out == ([], [], [])


def test_both_steps_validate_lengths_and_t():
    for fn in (adamw_step, adam_l2_step):
        with pytest.raises(ValueError):
            fn([1.0], [], [0.0], [0.0], 1, 0.01, 0.1, 0.9, 0.999, 1e-8, 1.0)
        with pytest.raises(ValueError):
            fn([1.0], [0.0], [0.0], [0.0], 0, 0.01, 0.1, 0.9, 0.999, 1e-8, 1.0)


def test_both_steps_hand_t_ge_1_and_second_step_values():
    # t=2, beta1=0.5, beta2=0.5, alpha=1, lambda_wd=0, eta=1, eps=0
    for fn in (adamw_step, adam_l2_step):
        theta_new, m_new, v_new = fn([1.0], [2.0], [1.0], [1.0], 2, 1.0, 0.0, 0.5, 0.5, 0.0, 1.0)
        # g=2; m_new=0.5*1+0.5*2=1.5; v_new=0.5*1+0.5*4=2.5
        # mhat=1.5/(1-0.25)=2; vhat=2.5/0.75=10/3
        # theta_new = 1 - (2/sqrt(10/3))
        assert m_new == pytest.approx([1.5], abs=1e-12)
        assert v_new == pytest.approx([2.5], abs=1e-12)
        assert theta_new == pytest.approx([1.0 - 2.0 / math.sqrt(10.0 / 3.0)], abs=1e-9)


def test_cosine_eta_endpoints_and_midpoint():
    assert cosine_eta(0, 10, 0.0, 1.0) == pytest.approx(1.0, abs=1e-12)
    assert cosine_eta(10, 10, 0.0, 1.0) == pytest.approx(0.0, abs=1e-12)
    assert cosine_eta(5, 10, 0.0, 1.0) == pytest.approx(0.5, abs=1e-12)
    assert cosine_eta(2 * 10, 10, 0.0, 1.0) == pytest.approx(1.0, abs=1e-12)


def test_cosine_eta_invalid_T_i():
    with pytest.raises(ValueError):
        cosine_eta(0, 0, 0.0, 1.0)
    with pytest.raises(ValueError):
        cosine_eta(0, -5, 0.0, 1.0)


def test_train_model_validation_and_theta_init_copy():
    with pytest.raises(ValueError):
        train_model([1.0], [1.0, 2.0], [0.0, 0.0], 1, 1, 0.01, 0.1, 0.9, 0.999, 1e-8, 1.0, True, 0)
    with pytest.raises(ValueError):
        train_model([1.0], [1.0], [0.0], 1, 1, 0.01, 0.1, 0.9, 0.999, 1e-8, 1.0, True, 0)
    with pytest.raises(ValueError):
        train_model([1.0], [1.0], [0.0, 0.0], -1, 1, 0.01, 0.1, 0.9, 0.999, 1e-8, 1.0, True, 0)
    with pytest.raises(ValueError):
        train_model([1.0], [1.0], [0.0, 0.0], 1, 0, 0.01, 0.1, 0.9, 0.999, 1e-8, 1.0, True, 0)


def test_train_model_zero_steps_returns_theta_init_copy():
    theta_init = [1, 2]
    x = [0.0, 1.0]
    y = [0.0, 1.0]
    res = train_model(x, y, theta_init, 0, 2, 0.01, 0.1, 0.9, 0.999, 1e-8, 1.0, True, 0)
    assert res["theta"] == [1.0, 2.0]
    assert theta_init == [1, 2]
    assert all(isinstance(v, float) for v in res["theta"])
    # MSE over all points: mean((1+2x - y)^2) = mean((1+0)^2, (3-1)^2) = mean(1,4)=2.5
    assert res["loss"] == pytest.approx(2.5, abs=1e-12)
    assert res["theta_norm"] == pytest.approx(math.sqrt(5.0), abs=1e-12)


def test_train_model_empty_data():
    res = train_model([], [], [1.0, 2.0], 5, 2, 0.01, 0.1, 0.9, 0.999, 1e-8, 1.0, True, 0)
    assert res["theta"] == [1.0, 2.0]
    assert res["loss"] == 0.0
    assert res["theta_norm"] == pytest.approx(math.sqrt(5.0), abs=1e-12)


def test_train_model_same_seed_same_result_and_different_seed_differs():
    x = [float(i) for i in range(10)]
    y = [2.0 + 3.0 * xi for xi in x]
    kwargs = dict(steps=6, batch_size=3, alpha=0.01, lambda_wd=0.1, beta1=0.9, beta2=0.999,
                  eps=1e-8, eta=1.0, decoupled=True, seed=42)
    r1 = train_model(x, y, [0.0, 0.0], **kwargs)
    r2 = train_model(x, y, [0.0, 0.0], **kwargs)
    assert r1["theta"] == pytest.approx(r2["theta"], abs=1e-15)
    assert r1["loss"] == pytest.approx(r2["loss"], abs=1e-15)

    kwargs_seed = dict(kwargs)
    kwargs_seed["seed"] = 43
    r3 = train_model(x, y, [0.0, 0.0], **kwargs_seed)
    assert r3["theta"] != pytest.approx(r1["theta"], abs=1e-9)


def test_train_model_decoupled_flag_changes_theta():
    x = [float(i) for i in range(8)]
    y = [1.0 + xi for xi in x]
    common = dict(steps=5, batch_size=4, alpha=0.01, lambda_wd=0.5, beta1=0.9, beta2=0.999,
                  eps=1e-8, eta=1.0, seed=7)
    r_dec = train_model(x, y, [0.0, 0.0], decoupled=True, **common)
    r_l2 = train_model(x, y, [0.0, 0.0], decoupled=False, **common)
    assert r_dec["theta"] != pytest.approx(r_l2["theta"], abs=1e-9)
