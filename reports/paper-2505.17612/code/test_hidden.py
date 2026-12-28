import numpy as np
import pytest

from method import (
    accuracy,
    agent_features,
    answer_features,
    execute_action,
    make_samples,
)


# ---------------------------------------------------------------- make_samples

def _pool(forbid=None):
    fs = set(forbid) if forbid else set()
    return [
        (a, b, c)
        for a in range(10)
        for b in range(10)
        for c in range(10)
        if (a, b, c) not in fs
    ]


def test_make_samples_count_zero_returns_empty():
    assert make_samples(0, 0, None) == []


def test_make_samples_lexicographic_pool_matches_contract():
    out = make_samples(5, 1)
    P = _pool()
    for d in out:
        t = (d["a"], d["b"], d["c"])
        assert t in P
        assert d["ans"] == t[0] * t[1] + t[2]


def test_make_samples_draw_order_matches_rng_choice():
    seed = 42
    out = make_samples(6, seed)
    rng = np.random.default_rng(seed)
    idx = rng.choice(1000, size=6, replace=False)
    P = _pool()
    assert [(d["a"], d["b"], d["c"]) for d in out] == [P[i] for i in idx]
    assert [d["ans"] for d in out] == [P[i][0] * P[i][1] + P[i][2] for i in idx]


def test_make_samples_distinct_and_same_seed_same_result():
    first = make_samples(10, 7)
    second = make_samples(10, 7)
    assert first == second
    tuples = [(d["a"], d["b"], d["c"]) for d in first]
    assert len(set(tuples)) == 10


def test_make_samples_forbid_reduces_pool_and_ignores_duplicates():
    forbid = {(0, 0, 0), (0, 0, 0), (5, 5, 5)}
    seed = 3
    out = make_samples(4, seed, forbid)
    P = _pool(forbid)
    assert len(P) == 998
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(P), size=4, replace=False)
    assert [(d["a"], d["b"], d["c"]) for d in out] == [P[i] for i in idx]


def test_make_samples_forbid_outside_range_ignored_and_empty_equals_none():
    forbid_out = {(10, 0, 0), (-1, 2, 3), (0, 0, 100)}
    assert make_samples(5, 9, forbid_out) == make_samples(5, 9, None)
    assert make_samples(5, 9, set()) == make_samples(5, 9, None)


def test_make_samples_forbidden_triple_never_returned():
    forbid = {(0, 0, 0), (0, 0, 1)}
    out = make_samples(50, 11, forbid)
    assert all((d["a"], d["b"], d["c"]) not in forbid for d in out)


def test_make_samples_errors():
    with pytest.raises(ValueError):
        make_samples(-1, 0)
    with pytest.raises(ValueError):
        make_samples(1001, 0)
    with pytest.raises(ValueError):
        make_samples(999, 0, {(0, 0, 0), (0, 0, 1)})


# --------------------------------------------------------------- agent_features

def test_agent_features_values():
    out = agent_features(3, 4, 5)
    assert len(out) == 3
    assert all(isinstance(x, float) for x in out)
    assert out[0] == pytest.approx(3 / 9)
    assert out[1] == pytest.approx(4 / 9)
    assert out[2] == pytest.approx(5 / 9)


def test_agent_features_bounds_and_errors():
    assert agent_features(0, 0, 0) == [0.0, 0.0, 0.0]
    assert agent_features(9, 9, 9) == [1.0, 1.0, 1.0]
    with pytest.raises(TypeError):
        agent_features(True, 0, 0)
    with pytest.raises(ValueError):
        agent_features(10, 0, 0)
    with pytest.raises(ValueError):
        agent_features(-1, 0, 0)


# -------------------------------------------------------------- answer_features

def test_answer_features_values():
    out = answer_features(3, 4, 5, 12)
    assert len(out) == 4
    assert all(isinstance(x, float) for x in out)
    assert out[3] == pytest.approx(12 / 81)


def test_answer_features_obs_any_int_and_errors():
    assert answer_features(0, 0, 0, -81)[3] == pytest.approx(-1.0)
    assert answer_features(0, 0, 0, 10000)[3] == pytest.approx(10000 / 81)
    with pytest.raises(TypeError):
        answer_features(0, 0, 0, True)
    with pytest.raises(TypeError):
        answer_features(0, 0, 0, 1.0)
    with pytest.raises(ValueError):
        answer_features(0, 10, 0, 0)


# -------------------------------------------------------------- execute_action

def test_execute_action_known_actions():
    assert execute_action(0, 3, 4, 5) == 3
    assert execute_action(1, 3, 4, 5) == 12
    assert execute_action(2, 3, 4, 5) == 7
    for act in (3, 4, -1, 100):
        with pytest.raises(ValueError):
            execute_action(act, 3, 4, 5)


def test_execute_action_errors():
    with pytest.raises(TypeError):
        execute_action(True, 3, 4, 5)
    with pytest.raises(TypeError):
        execute_action(0, True, 4, 5)
    with pytest.raises(ValueError):
        execute_action(0, 3, 4, 10)


# -------------------------------------------------------------------- accuracy

def test_accuracy_value_and_lengths():
    assert accuracy([12, 13, 14], [12, 13, 15]) == pytest.approx(2 / 3)
    assert accuracy([1, 2], [1, 2]) == pytest.approx(1.0)
    assert isinstance(accuracy([1], [2]), float)
    with pytest.raises(ValueError):
        accuracy([], [])
    with pytest.raises(ValueError):
        accuracy([1, 2], [1])


def test_accuracy_type_errors():
    with pytest.raises(TypeError):
        accuracy([True], [True])
    with pytest.raises(TypeError):
        accuracy([1], [1.0])
    with pytest.raises(TypeError):
        accuracy((1,), (1,))
