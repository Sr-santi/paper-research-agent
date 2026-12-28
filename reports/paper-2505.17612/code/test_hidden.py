import ast
import math

import numpy as np
import pytest

import method


# ---------------------------------------------------------------------------
# sample_action_candidates
# ---------------------------------------------------------------------------

def test_sample_candidates_deterministic_with_single_nonzero_probability():
    rng = np.random.default_rng(0)
    out = method.sample_action_candidates([1.0, 0.0], ["a", "b"], 3, 1.0, 1.0, rng)
    assert out == ["a", "a", "a"]


def test_sample_candidates_top_p_zero_keeps_single_best():
    rng = np.random.default_rng(0)
    out = method.sample_action_candidates([0.2, 0.8], ["a", "b"], 5, 1.0, 0.0, rng)
    assert out == ["b"] * 5


def test_sample_candidates_masks_action_outside_top_p():
    # p == 0 for the last action; identity temperature; top_p keeps prefix.
    rng = np.random.default_rng(0)
    out = method.sample_action_candidates([0.5, 0.5, 0.0], ["a", "b", "c"], 50, 1.0, 0.9, rng)
    assert set(out) <= {"a", "b"}
    assert "c" not in out


def test_sample_candidates_top_p_one_keeps_all_and_honours_weights():
    rng = np.random.default_rng(0)
    out = method.sample_action_candidates([0.9, 0.1], ["a", "b"], 2000, 1.0, 1.0, rng)
    assert set(out) <= {"a", "b"}
    frac_a = out.count("a") / len(out)
    assert abs(frac_a - 0.9) < 0.05
    assert len(out) == 2000


def test_sample_candidates_temperature_zero_greedy_repeats():
    rng = np.random.default_rng(0)
    out = method.sample_action_candidates([0.3, 0.7, 0.1], ["a", "b", "c"], 4, 0.0, 1.0, rng)
    assert out == ["b", "b", "b", "b"]


def test_sample_candidates_temperature_changes_distribution():
    rng = np.random.default_rng(0)
    hot = method.sample_action_candidates([0.9, 0.1], ["a", "b"], 2000, 2.0, 1.0, rng)
    frac_a = hot.count("a") / len(hot)
    # tempered weight ratio 9**(1/2) = 3 -> a has probability 0.75
    assert abs(frac_a - 0.75) < 0.05


def test_sample_candidates_same_seed_same_result():
    r1 = np.random.default_rng(123)
    r2 = np.random.default_rng(123)
    probs = [0.4, 0.3, 0.2, 0.1]
    actions = ["a", "b", "c", "d"]
    out1 = method.sample_action_candidates(probs, actions, 20, 1.0, 0.8, r1)
    out2 = method.sample_action_candidates(probs, actions, 20, 1.0, 0.8, r2)
    assert out1 == out2
    assert len(out1) == 20


def test_sample_candidates_edge_cases_empty_and_nonpositive_n():
    rng = np.random.default_rng(0)
    assert method.sample_action_candidates([], [], 5, 1.0, 1.0, rng) == []
    assert method.sample_action_candidates([0.5, 0.5], ["a", "b"], 0, 1.0, 1.0, rng) == []
    assert method.sample_action_candidates([0.5, 0.5], ["a", "b"], -2, 1.0, 1.0, rng) == []


def test_sample_candidates_validation_errors():
    rng = np.random.default_rng(0)
    with pytest.raises(TypeError):
        method.sample_action_candidates((0.5, 0.5), ["a", "b"], 1, 1.0, 1.0, rng)
    with pytest.raises(TypeError):
        method.sample_action_candidates([0.5, 0.5], ("a", "b"), 1, 1.0, 1.0, rng)
    with pytest.raises(ValueError):
        method.sample_action_candidates([0.5], ["a", "b"], 1, 1.0, 1.0, rng)
    with pytest.raises(ValueError):
        method.sample_action_candidates([0.5, -0.1], ["a", "b"], 1, 1.0, 1.0, rng)
    with pytest.raises(ValueError):
        method.sample_action_candidates([0.5, float("inf")], ["a", "b"], 1, 1.0, 1.0, rng)


def test_sample_candidates_zero_sum_is_uniform():
    rng = np.random.default_rng(0)
    out = method.sample_action_candidates([0.0, 0.0], ["a", "b"], 2000, 1.0, 1.0, rng)
    assert set(out) <= {"a", "b"}
    frac = out.count("a") / len(out)
    assert abs(frac - 0.5) < 0.05


# ---------------------------------------------------------------------------
# execute_action
# ---------------------------------------------------------------------------

def test_execute_action_lookup_found_and_missing():
    assert method.execute_action("lookup('alpha')", {"alpha": "42"}) == (True, "42")
    assert method.execute_action("lookup('missing')", {}) == (
        False,
        "Code execution failed: key not found",
    )


def test_execute_action_lookup_non_string_value():
    ok, msg = method.execute_action("lookup('k')", {"k": 42})
    assert ok is False
    assert msg == "Code execution failed: value is not a string"


def test_execute_action_add_and_negative_rejected():
    assert method.execute_action("add(2,3)", {}) == (True, "5")
    assert method.execute_action("add(1,2)", {}) == (True, "3")
    # unary minus is not a constant -> unsupported
    ok, msg = method.execute_action("add(-1,2)", {})
    assert ok is False
    assert msg == "Error in code parsing"
    # bools are not ints here
    ok, msg = method.execute_action("add(True,2)", {})
    assert ok is False
    assert msg == "Error in code parsing"


@pytest.mark.parametrize(
    "action",
    [
        "",
        "   ",
        "1 + 2",
        "lookup('a') + lookup('b')",
        "open('x')",
        "lookup()",
        "lookup('a', 'b')",
        "def f(): pass",
        "lookup(name)",
        "add(1)",
        "add(1, 2, 3)",
        "lookup('a',)",
    ],
)
def test_execute_action_invalid_actions(action):
    ok, msg = method.execute_action(action, {"a": "x"})
    assert ok is False
    assert msg == "Error in code parsing"


# ---------------------------------------------------------------------------
# sag_select
# ---------------------------------------------------------------------------

def test_sag_select_majority():
    env = {"a": "42", "b": "42", "c": "7"}
    out = method.sag_select(["lookup('a')", "lookup('b')", "lookup('c')"], env)
    assert out == {"action": "lookup('a')", "observation": "42", "n_valid": 3, "count": 2}


def test_sag_select_tie_breaks_by_first_successful_candidate():
    env = {"a": "1", "b": "2"}
    out = method.sag_select(["lookup('a')", "lookup('b')"], env)
    assert out["observation"] == "1"
    assert out["action"] == "lookup('a')"
    assert out["count"] == 1
    assert out["n_valid"] == 2


def test_sag_select_empty_and_all_failing():
    assert method.sag_select([], {}) == {
        "action": "",
        "observation": "Error: no candidates",
        "n_valid": 0,
        "count": 0,
    }
    all_fail = method.sag_select(["lookup('x')", "lookup('y')"], {})
    assert all_fail["action"] == "lookup('x')"
    assert all_fail["observation"] == "Code execution failed: key not found"
    assert all_fail["n_valid"] == 0
    assert all_fail["count"] == 0


# ---------------------------------------------------------------------------
# baseline_select
# ---------------------------------------------------------------------------

def test_baseline_select_only_uses_first_candidate():
    env = {"a": "42", "b": "42"}
    out = method.baseline_select(["lookup('a')", "lookup('b')"], env)
    assert out == {"action": "lookup('a')", "observation": "42", "n_valid": 1, "count": 1}


def test_baseline_select_empty_and_failure():
    assert method.baseline_select([], {}) == {
        "action": "",
        "observation": "Error: no candidates",
        "n_valid": 0,
        "count": 0,
    }
    out = method.baseline_select(["lookup('missing')"], {})
    assert out["action"] == "lookup('missing')"
    assert out["observation"] == "Code execution failed: key not found"
    assert out["n_valid"] == 0
    assert out["count"] == 0
