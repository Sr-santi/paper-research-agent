import numpy as np
import pytest

from method import (
    make_task,
    split_data,
    init_params,
    fit_label,
    multitask_loss_and_step,
    predict,
    evaluate,
)


def test_make_task_shapes_and_dtypes():
    t = make_task(40, 0)
    assert set(t.keys()) == {"x", "y", "r"}
    assert t["x"].shape == (40, 6)
    assert t["x"].dtype == np.float32
    assert t["y"].shape == (40,)
    assert t["y"].dtype == np.int64
    assert t["r"].shape == (40, 12)
    assert t["r"].dtype == np.int64


def test_make_task_labels_follow_thresholds():
    t = make_task(50, 3)
    x = t["x"]
    a = (x[:, 0] > 0.5).astype(np.int64)
    b = (x[:, 1] > 0.5).astype(np.int64)
    assert np.array_equal(a, t["r"][:, 0])
    assert np.array_equal(b, t["r"][:, 1])
    assert np.array_equal(a ^ b, t["y"])
    assert np.array_equal(a ^ b, t["r"][:, 10])
    assert np.array_equal(x[:, 2].astype(np.int64), a ^ b)
    assert set(np.unique(t["y"])).issubset({0, 1})


def test_make_task_rationale_columns():
    t = make_task(60, 1)
    r = t["r"]
    a, b = r[:, 0], r[:, 1]
    assert np.array_equal(r[:, 2], a * b)
    assert np.array_equal(r[:, 3], a | b)
    assert np.array_equal(r[:, 4], a + b)
    assert np.array_equal(r[:, 5], (a != b).astype(np.int64))
    assert np.array_equal(r[:, 6], a)
    assert np.array_equal(r[:, 7], b)
    assert np.array_equal(r[:, 8], a)
    assert np.array_equal(r[:, 9], b)


def test_make_task_r_column11_range_and_definition():
    t = make_task(50, 7)
    x, r = t["x"], t["r"]
    assert set(np.unique(r[:, 11])).issubset({0, 1, 2})
    expected = np.floor(
        2.0 * np.round(x[:, 0].astype(np.float64), 6)
    ).astype(np.int64)
    assert np.array_equal(r[:, 11], expected)


def test_make_task_deterministic_same_seed():
    t1 = make_task(30, 5)
    t2 = make_task(30, 5)
    assert np.array_equal(t1["x"], t2["x"])
    assert np.array_equal(t1["y"], t2["y"])
    assert np.array_equal(t1["r"], t2["r"])


def test_split_data_shapes_keys_and_disjoint():
    task = make_task(60, 0)
    s = split_data(task, 20, 20, 20, 1)
    assert set(s.keys()) == {"train", "val", "test"}
    assert s["test"]["x"].shape == (20, 6)
    assert s["train"]["y"].shape == (20,)
    assert s["val"]["r"].shape == (20, 12)

    x0 = task["x"]
    idx = {}
    for name, arr in (("train", s["train"]["x"]),
                      ("val", s["val"]["x"]),
                      ("test", s["test"]["x"])):
        # map each row back to a source index via unique first 4 cols
        ids = []
        for row in arr:
            matches = np.where((x0 == row).all(axis=1))[0]
            assert len(matches) >= 1
            ids.append(matches[0])
        idx[name] = set(ids)
    assert idx["train"].isdisjoint(idx["val"])
    assert idx["train"].isdisjoint(idx["test"])
    assert idx["val"].isdisjoint(idx["test"])
    assert len(idx["train"] | idx["val"] | idx["test"]) == 60


def test_split_data_too_many_rows_raises():
    task = make_task(10, 0)
    with pytest.raises(ValueError):
        split_data(task, 5, 5, 5, 0)


def test_split_data_seed_changes_order_but_keep_rows():
    task = make_task(40, 2)
    s1 = split_data(task, 10, 10, 10, 1)
    s2 = split_data(task, 10, 10, 10, 1)
    for name in ("train", "val", "test"):
        assert np.array_equal(s1[name]["x"], s2[name]["x"])
        assert np.array_equal(s1[name]["y"], s2[name]["y"])


def test_init_params_shapes_dtypes_and_bitwise_seed0():
    p = init_params(0)
    assert p["W1"].shape == (6, 16)
    assert p["W1"].dtype == np.float64
    assert p["b1"].shape == (16,)
    assert p["W2l"].shape == (16, 2)
    assert p["b2l"].shape == (2,)
    assert p["W2r"].shape == (16, 12)
    assert p["b2r"].shape == (12,)
    assert np.all(p["b1"] == 0) and np.all(p["b2l"] == 0) and np.all(p["b2r"] == 0)

    q = init_params(0)
    for k in p:
        assert np.array_equal(p[k], q[k])


def test_fit_label_returns_zero_rationale_head_and_loss():
    t = make_task(40, 0)
    X, y = t["x"], t["y"]
    out = fit_label(X, y, 0, steps=20)
    assert out["W1"].shape == (6, 16)
    assert np.all(out["W2r"] == 0)
    assert np.all(out["b2r"] == 0)
    assert out["loss"].dtype == np.float64
    assert np.isfinite(out["loss"])


def test_fit_label_rejects_out_of_range_labels():
    t = make_task(30, 1)
    X = t["x"]
    y = t["y"].copy()
    y[0] = 2
    with pytest.raises(ValueError):
        fit_label(X, y, 0, steps=5)


def test_multitask_alpha_one_matches_fit_label():
    t = make_task(50, 0)
    X, y, r = t["x"], t["y"], t["r"]
    mt = multitask_loss_and_step(X, y, r, init_params(0), 1.0, 0.1, steps=30)
    fl = fit_label(X, y, 0, steps=30)
    assert mt["label_loss"] == pytest.approx(fl["loss"], rel=1e-4, abs=1e-6)
    assert np.allclose(mt["W2r"], 0.0, atol=1e-7)
    assert np.allclose(mt["b2r"], 0.0, atol=1e-7)
    assert np.allclose(mt["W1"], fl["W1"], atol=1e-5)


def test_multitask_updates_rationale_head_when_alpha_zero():
    t = make_task(50, 0)
    X, y, r = t["x"], t["y"], t["r"]
    p0 = init_params(0)
    out = multitask_loss_and_step(X, y, r, p0, 0.0, 0.1, steps=10)
    assert not np.allclose(out["W2r"], 0.0)
    assert not np.allclose(out["W2l"], p0["W2l"])
    assert np.isfinite(out["rationale_loss"])
    assert np.isfinite(out["label_loss"])


def test_predict_shapes_and_one_dimensional_input():
    p = init_params(0)
    t = make_task(7, 0)
    preds = predict(t["x"], p)
    assert preds.shape == (7,)
    assert preds.dtype == np.int64
    assert set(np.unique(preds)).issubset({0, 1})

    one = predict(np.zeros(6), p)
    assert one.shape == (1,)
    assert one[0] in (0, 1)
    assert np.array_equal(one, predict(np.zeros((1, 6)), p))


def test_evaluate_accuracy_and_length_mismatch():
    t = make_task(30, 0)
    X, y = t["x"], t["y"]
    params = fit_label(X, y, 0, steps=10)
    acc = evaluate(X, y, params)
    assert isinstance(acc, float)
    assert 0.0 <= acc <= 1.0
    assert acc == pytest.approx(float(np.mean(predict(X, params) == y.astype(np.int64))))

    with pytest.raises(ValueError):
        evaluate(X, y[:-1], params)
