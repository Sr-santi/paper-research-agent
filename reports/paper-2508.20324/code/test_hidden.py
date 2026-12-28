import numpy as np
import pytest

from method import (
    format_trajectory,
    exact_match,
    retrieve,
    kd_loss,
    selective_kl_reward,
)


def test_format_trajectory_basic():
    assert format_trajectory("q", "p", ["doc"], "A") == (
        "<search>p</search><information>doc</information><answer>A</answer>"
    )


def test_format_trajectory_joins_passages_with_pipe():
    out = format_trajectory("q", "p", ["d1", "d2", "d3"], "A")
    assert "<information>d1 | d2 | d3</information>" in out


def test_format_trajectory_empty_passages():
    out = format_trajectory("q", "p", [], "A")
    assert out == (
        "<search>p</search><information></information><answer>A</answer>"
    )


def test_format_trajectory_question_does_not_appear():
    out = format_trajectory("hiddenquestion", "p", ["d"], "A")
    assert "hiddenquestion" not in out


def test_exact_match_punctuation_and_case():
    assert exact_match("A.", "a") is True
    assert exact_match("Hello, World!", "helloworld") is True


def test_exact_match_empty_strings():
    assert exact_match("", "") is True
    assert exact_match("...", "") is True


def test_exact_match_different_content():
    assert exact_match("ab", "ba") is False
    assert exact_match("abc", "ab") is False
    assert exact_match("", "a") is False


def test_retrieve_filters_and_sorts_by_key():
    corpus = {"1_cat": "meow", "2_cat": "purr", "3_dog": "woof"}
    assert retrieve("cat", corpus, 2) == ["meow", "purr"]


def test_retrieve_k_zero_or_negative():
    corpus = {"1_cat": "meow"}
    assert retrieve("cat", corpus, 0) == []
    assert retrieve("cat", corpus, -3) == []


def test_retrieve_empty_query():
    corpus = {"1_cat": "meow", "": "empty"}
    assert retrieve("", corpus, 5) == []


def test_retrieve_k_caps_result_count():
    corpus = {f"{i}_cat": f"d{i}" for i in range(5)}
    assert retrieve("cat", corpus, 3) == ["d0", "d1", "d2"]


def test_kd_loss_identical_one_hot_is_zero():
    lp = np.log(np.array([[1.0, 0.0]]))
    lp = np.full_like(lp, -np.inf)
    lp[0, 0] = 0.0
    for lam in (0.0, 0.5, 2.0):
        assert kd_loss(lp, lp, lam) == pytest.approx(0.0, abs=1e-9)


def test_kd_loss_formula_matches_manual():
    teacher = np.log(np.array([[0.5, 0.5], [0.25, 0.75]]))
    student = np.log(np.array([[0.8, 0.2], [0.6, 0.4]]))
    lam = 0.7

    p_t = np.array([[0.5, 0.5], [0.25, 0.75]])
    s_lp = student
    t_lp = teacher
    per_t = -np.sum(p_t * s_lp, axis=1) + lam * np.sum(
        p_t * (t_lp - s_lp), axis=1
    )
    expected = float(np.mean(per_t))
    assert kd_loss(student, teacher, lam) == pytest.approx(expected, rel=1e-6)


def test_kd_loss_empty_time_axis():
    empty = np.zeros((0, 3))
    assert kd_loss(empty, empty, 1.0) == 0.0


def test_selective_kl_reward_correct_always_one():
    student = np.log(np.array([[0.9, 0.1]]))
    teacher = np.log(np.array([[0.2, 0.8]]))
    assert selective_kl_reward(True, student, teacher, 5.0) == 1.0
    assert selective_kl_reward(True, np.zeros((0, 2)), np.zeros((0, 2)), 1.0) == 1.0


def test_selective_kl_reward_incorrect_formula_and_zero_cases():
    s_lp = np.log(np.array([[0.5, 0.5], [0.2, 0.8]]))
    t_lp = np.log(np.array([[0.6, 0.4], [0.3, 0.7]]))
    p_s = np.exp(s_lp)
    expected = -2.5 * float(np.mean(np.sum(p_s * (s_lp - t_lp), axis=1)))
    assert selective_kl_reward(False, s_lp, t_lp, 2.5) == pytest.approx(
        expected, rel=1e-6
    )
    # identical distributions -> zero
    assert selective_kl_reward(False, s_lp, s_lp, 1.0) == pytest.approx(
        0.0, abs=1e-9
    )
    # beta = 0 -> zero
    assert selective_kl_reward(False, s_lp, t_lp, 0.0) == pytest.approx(
        0.0, abs=1e-9
    )
    # T = 0 incorrect -> zero
    assert selective_kl_reward(
        False, np.zeros((0, 2)), np.zeros((0, 2)), 1.0
    ) == 0.0
