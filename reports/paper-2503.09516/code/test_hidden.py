import math
import numpy as np
import pytest

from method import (
    make_split,
    retriever,
    run_rollout,
    extract_answer,
    masked_pg_loss,
)


def _policy_const(probs):
    arr = np.asarray(probs, dtype=float)

    def fn(tokens):
        return arr.copy()

    return fn


def _policy_seq(heads):
    """Returns arrays in order, one per call."""
    calls = iter(heads)

    def fn(tokens):
        return np.asarray(next(calls), dtype=float)

    return fn


def _probs_with(allowed, chosen):
    p = np.zeros(40, dtype=float)
    for t in allowed:
        p[t] = 1.0 / len(allowed)
    if chosen is not None:
        p[chosen] = 100.0
    return p


def _retriever_const(value):
    calls = []

    def fn(context, query_map):
        calls.append((list(context), dict(query_map)))
        return [12, value, 13]

    return fn, calls


# ---------------- make_split ----------------


def test_make_split_unknown_split_raises():
    with pytest.raises(ValueError):
        make_split(0, 3, "dev")


@pytest.mark.parametrize("n", [0, -1, -5])
def test_make_split_nonpositive_returns_empty(n):
    out = make_split(0, n, "train")
    assert out == {"examples": [], "query_map": {}}


def test_make_split_exceeds_range_raises():
    with pytest.raises(ValueError):
        make_split(0, 101, "val")  # val has 100 items (1000..1099)
    make_split(0, 100, "val")  # exactly fits


def test_make_split_structure_and_ordering():
    out = make_split(123, 5, "train")
    exs = out["examples"]
    assert [e["hops"] for e in exs] == [1, 1, 2, 2, 2]  # n//2 = 2 single-hop
    assert [e["item_token"] for e in exs] == [20, 21, 22, 23, 24]
    assert set(exs[0].keys()) == {"prompt", "item_token", "answer", "hops"}
    for e in exs:
        assert e["prompt"] == [17, 18, 15, e["item_token"], 16]
        assert 0 <= e["answer"] <= 9


def test_make_split_query_map_relations():
    out = make_split(123, 5, "train")
    qm = out["query_map"]
    exs = out["examples"]
    for e in exs:
        tok, ans, hops = e["item_token"], e["answer"], e["hops"]
        if hops == 1:
            assert qm[tok] == ans
        else:
            p = (ans + 1) % 10
            assert p != ans
            assert qm[tok] == p
            assert qm[p] == ans


def test_make_split_deterministic_same_seed():
    a = make_split(7, 6, "test")
    b = make_split(7, 6, "test")
    assert a == b
    assert [e["item_token"] for e in a["examples"]] == list(range(2000, 2006))


def test_make_split_different_seed_changes_answers():
    a = make_split(0, 10, "train")
    b = make_split(1, 10, "train")
    assert a != b


def test_make_split_uses_rng_sequentially():
    # Each example draws one digit from RandomState(seed) uniform over 0..9.
    out = make_split(5, 4, "train")
    rng = np.random.RandomState(5)
    expected = [int(rng.randint(0, 10)) for _ in range(4)]
    assert [e["answer"] for e in out["examples"]] == expected


# ---------------- retriever ----------------


def test_retriever_plain_lookup():
    assert retriever([15, 23, 16], {23: 4, 4: 7}) == [12, 4, 13]


def test_retriever_last_13_uses_preceding_digit():
    # token before last 13 is 4 -> query_map[4] == 7
    assert retriever([15, 23, 16, 12, 4, 13], {23: 4, 4: 7}) == [12, 7, 13]


def test_retriever_non_digit_before_13_falls_back():
    # last 13 preceded by 16 (not in 0..9) -> fallback scan finds 23
    assert retriever([23, 99, 16, 13], {23: 4}) == [12, 4, 13]


def test_retriever_13_at_start_falls_back():
    # no token before 13 -> fallback scan, no key -> -1
    assert retriever([13, 99], {23: 4}) == [12, -1, 13]


def test_retriever_unknown_key_unchanged_and_empty():
    assert retriever([15, 99, 16], {23: 4}) == [12, 99, 13]
    assert retriever([], {}) == [12, -1, 13]


def test_retriever_only_last_13_matters():
    # earlier 13 followed by digit 5; last 13 preceded by 7
    ctx = [13, 5, 0, 7, 13]
    assert retriever(ctx, {5: 1, 7: 2}) == [12, 2, 13]


# ---------------- run_rollout ----------------


def test_run_rollout_invalid_inputs():
    pol = _policy_const(_probs_with([0, 1], 0))
    ret = lambda c, q: [12, 0, 13]
    with pytest.raises(ValueError):
        run_rollout(pol, [1, 2], ret, {}, 3, 0, "bogus")
    bad_pol = lambda t: np.zeros(39)
    with pytest.raises(ValueError):
        run_rollout(bad_pol, [1, 2], ret, {}, 3, 0, "rag")


@pytest.mark.parametrize("mode", ["interleaved", "rag"])
def test_run_rollout_zero_turns(mode):
    pol = _policy_const(_probs_with(range(40), 0))
    ret, calls = _retriever_const(5)
    prompt = [1, 2, 3]
    out = run_rollout(pol, prompt, ret, {1: 2}, 0, 0, mode)
    assert out["tokens"] == [1, 2, 3]
    assert out["mask"] == [0, 0, 0]
    assert out["done"] is False and out["answer"] == -1
    assert calls == []
    assert prompt == [1, 2, 3]


def test_run_rollout_interleaved_search_then_answer():
    search_p = _probs_with([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14], 10)
    answer_p = _probs_with([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14], 11)
    digit_p = _probs_with(range(10), 7)
    pol = _policy_seq([search_p, answer_p, digit_p])
    ret, calls = _retriever_const(3)
    prompt = [17, 18, 15, 23, 16]
    out = run_rollout(pol, prompt, ret, {23: 4}, 5, 0, "interleaved")

    assert out["answer"] == 7
    assert out["done"] is True
    assert out["tokens"] == prompt + [10, 12, 3, 13, 11, 7]
    assert out["mask"] == [0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1]
    assert len(out["tokens"]) == len(out["mask"]) == 11
    assert len(calls) == 1
    assert calls[0][1] == {23: 4}


def test_run_rollout_interleaved_eos_and_exhaustion():
    eos_p = _probs_with([0, 1, 10, 11, 14], 14)
    pol = _policy_const(eos_p)
    ret, calls = _retriever_const(3)
    out = run_rollout(pol, [1, 2], ret, {}, 3, 0, "interleaved")
    assert out["tokens"] == [1, 2, 14]
    assert out["mask"] == [0, 0, 1]
    assert out["done"] is False and out["answer"] == -1

    # SEARCH on the last allowed turn: retrieve then stop, not done.
    search_p = _probs_with([0, 1, 10, 11, 14], 10)
    pol = _policy_seq([search_p])
    out = run_rollout(pol, [1, 2], ret, {}, 1, 0, "interleaved")
    assert out["tokens"] == [1, 2, 10, 12, 3, 13]
    assert out["mask"] == [0, 0, 1, 0, 0, 0]
    assert out["done"] is False and out["answer"] == -1


def test_run_rollout_interleaved_direct_answer_token():
    direct_p = _probs_with([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14], 4)
    pol = _policy_const(direct_p)
    ret, calls = _retriever_const(3)
    out = run_rollout(pol, [1, 2], ret, {}, 3, 0, "interleaved")
    assert out["tokens"] == [1, 2, 4]
    assert out["mask"] == [0, 0, 1]
    assert out["answer"] == 4 and out["done"] is True
    assert calls == []


def test_run_rollout_rag_retrieves_twice_on_original_prompt():
    digit_p = _probs_with(range(10), 6)
    pol = _policy_const(digit_p)
    ret, calls = _retriever_const(5)
    prompt = [17, 18, 15, 23, 16]
    out = run_rollout(pol, prompt, ret, {23: 4}, 3, 0, "rag")

    assert len(calls) == 2
    for ctx, _ in calls:
        assert ctx == prompt  # not a growing context
    assert out["tokens"] == prompt + [12, 5, 13, 12, 5, 13, 6]
    assert out["mask"] == [0] * 5 + [0] * 6 + [1]
    assert out["answer"] == 6 and out["done"] is True


def test_run_rollout_same_seed_reproducible():
    def probs():
        p1 = np.ones(40) / 13
        p1[13] = 0.0
        p1[12] = 0.0
        p2 = np.ones(40) / 10
        return [p1, p2]

    def run():
        seq = probs()
        pol = _policy_seq(seq)
        ret, _ = _retriever_const(1)
        return run_rollout(pol, [1, 2, 3], ret, {}, 4, 42, "interleaved")

    a = run()
    b = run()
    assert a == b


# ---------------- extract_answer ----------------


def test_extract_answer_cases():
    assert extract_answer([15, 23, 16, 10, 12, 8, 13, 11, 7]) == 7
    assert extract_answer([15, 23, 16, 11]) == -1
    assert extract_answer([15, 23, 16, 11, 13, 7]) == -1
    assert extract_answer([15, 23, 16, 10]) == -1


def test_extract_answer_uses_last_11():
    assert extract_answer([11, 3, 11, 8]) == 8
    assert extract_answer([]) == -1


# ---------------- masked_pg_loss ----------------


def test_masked_pg_loss_equal_logp():
    assert masked_pg_loss([-0.2], [-0.2], 1.0, [1], 0.2) == pytest.approx(1.0)
    assert masked_pg_loss([-0.2], [-0.2], 0.0, [1], 0.2) == pytest.approx(0.0)


def test_masked_pg_loss_ratio_and_clipping():
    # ratio = exp(0.1) ~ 1.10517
    r = math.exp(0.1)
    eps = 0.2
    # positive reward, ratio within clip: term = ratio*reward
    assert masked_pg_loss([-0.1], [-0.2], 1.0, [1], eps) == pytest.approx(r)
    # ratio clipped above 1+eps
    big = math.exp(0.5)  # ~1.6487 > 1.2
    assert masked_pg_loss([0.0], [-0.5], 1.0, [1], eps) == pytest.approx(1.2)
    # negative reward with ratio below 1-eps: min(ratio*r, clipped*r)
    # ratio ~ 0.6065 < 0.8; ratio*(-1) = -0.6065, clipped (-0.8)*(-1)=0.8 -> min is -0.6065
    assert masked_pg_loss([-0.5], [0.0], -1.0, [1], eps) == pytest.approx(-math.exp(-0.5))


def test_masked_pg_loss_mean_over_masked_only():
    # two masked positions, one ignored position
    r1 = math.exp(0.0)
    r2 = math.exp(0.2)
    eps = 0.2  # r2 clipped to 1.2
    got = masked_pg_loss([0.0, 0.2, 99.0], [0.0, 0.0, 0.0], 1.0, [1, 1, 0], eps)
    assert got == pytest.approx((1.0 + 1.2) / 2.0)
    assert masked_pg_loss([0.0, 0.0], [0.0, 0.0], 1.0, [0, 0], 0.2) == pytest.approx(0.0)


def test_masked_pg_loss_invalid_args():
    with pytest.raises(ValueError):
        masked_pg_loss([0.0], [0.0, 0.0], 1.0, [1], 0.2)
    with pytest.raises(ValueError):
        masked_pg_loss([0.0], [0.0], 1.0, [2], 0.2)
    with pytest.raises(ValueError):
        masked_pg_loss([0.0], [0.0], 1.0, [1], 1.0)
    with pytest.raises(ValueError):
        masked_pg_loss([0.0], [0.0], 1.0, [1], -0.1)
