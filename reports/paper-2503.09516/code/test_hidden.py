import math

import numpy as np
import pytest
import torch

from method import (
    exact_match,
    grpo_update,
    make_task,
    retriever,
    sample_episode,
    sequence_masked_logprob,
    run_arm,
)


# ---------- make_task ----------

def test_make_task_contract_example():
    t = make_task(0, n_pairs=4, n_facts=2)
    assert t["ANSWER_POOL"] == [4, 5, 6, 7]
    assert t["KEY_RANGE"] == [8, 9]
    assert t["keys"] == [8, 9, 8, 9]
    assert t["pairs"] == [4, 5, 6, 7]
    assert t["fact_map"] == {8: 4, 9: 5}
    assert t["VOCAB"] == 10
    assert t["SEARCH"] == 0 and t["ANSWER_TAG"] == 1
    assert t["EOS"] == 2 and t["NOISE"] == 3
    assert set(t.keys()) == {
        "SEARCH", "ANSWER_TAG", "EOS", "NOISE", "VOCAB",
        "ANSWER_POOL", "KEY_RANGE", "pairs", "keys", "fact_map",
    }


def test_make_task_seed_independent():
    a = make_task(1, n_pairs=6, n_facts=3)
    b = make_task(999, n_pairs=6, n_facts=3)
    assert a == b


def test_make_task_bad_counts_raise():
    with pytest.raises(ValueError):
        make_task(0, n_pairs=4, n_facts=0)
    with pytest.raises(ValueError):
        make_task(0, n_pairs=4, n_facts=5)


def test_make_task_fact_map_shared_keys():
    t = make_task(0, n_pairs=5, n_facts=2)
    # keys[i] = KEY_BASE + i % n_facts, KEY_BASE = 4 + 5 = 9
    assert t["keys"] == [9, 10, 9, 10, 9]
    assert t["KEY_RANGE"] == [9, 10]
    assert len(t["fact_map"]) == 2
    assert set(t["fact_map"].keys()) == {9, 10}
    assert t["VOCAB"] == 4 + 5 + 2


# ---------- retriever ----------

def test_retriever_hit_returns_fact_answer():
    # u = 0.5 < 0.8 -> hit
    rng = np.random.default_rng(0)
    out = retriever(8, {8: 4}, [4, 5, 6, 7], rng, hit_prob=0.8)
    r2 = np.random.default_rng(0)
    u = r2.random()
    if u < 0.8:
        assert out == 4
    else:
        assert out in [4, 5, 6, 7]


def test_retriever_consumes_exactly_two_calls():
    class CountingRNG:
        def __init__(self):
            self.calls = 0
        def random(self):
            self.calls += 1
            return 0.0
        def integers(self, a, b):
            self.calls += 1
            return 1

    rng = CountingRNG()
    out = retriever(8, {8: 4}, [4, 5, 6, 7], rng, hit_prob=0.8)
    assert rng.calls == 2
    assert out == 4


def test_retriever_unknown_key_from_pool():
    class FixedRNG:
        def random(self):
            return 0.0
        def integers(self, a, b):
            return 2

    out = retriever(999, {8: 4}, [4, 5, 6, 7], FixedRNG(), hit_prob=0.8)
    assert out == 6


def test_retriever_miss_uses_pool():
    class FixedRNG:
        def random(self):
            return 0.99
        def integers(self, a, b):
            return 3

    out = retriever(8, {8: 4}, [4, 5, 6, 7], FixedRNG(), hit_prob=0.8)
    assert out == 7


# ---------- exact_match ----------

def test_exact_match_basic():
    assert exact_match({"final_answer": 4}, {"answer_id": 4}) == 1.0
    assert exact_match({"final_answer": -1}, {"answer_id": 4}) == 0.0
    assert exact_match({}, {"answer_id": 4}) == 0.0
    assert exact_match({"final_answer": 4}, {}) == 0.0


# ---------- sequence_masked_logprob ----------

class UniformPolicy(torch.nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.vocab = vocab
        self.calls = 0
    def forward(self, x):
        self.calls += 1
        return torch.zeros(len(x), self.vocab)


def test_sequence_masked_logprob_uniform():
    pol = UniformPolicy(4)
    tokens = [0, 1, 2, 3]
    is_model = [0, 1, 1, 0]
    out = sequence_masked_logprob(pol, tokens, is_model, 4, start=1)
    assert out.ndim == 0
    assert math.isclose(out.item(), 2 * (-math.log(4)), rel_tol=1e-5)
    assert pol.calls == 1


def test_sequence_masked_logprob_length_mismatch_raises():
    pol = UniformPolicy(4)
    with pytest.raises(ValueError):
        sequence_masked_logprob(pol, [0, 1, 2], [0, 1], 4)


def test_sequence_masked_logprob_short_returns_zero():
    pol = UniformPolicy(4)
    out = sequence_masked_logprob(pol, [0], [0], 4)
    assert out.ndim == 0
    assert out.item() == 0.0
    assert pol.calls == 0


# ---------- sample_episode ----------

def _tiny_policy():
    g = torch.Generator().manual_seed(0)
    emb = torch.nn.Embedding(10, 4)
    lin = torch.nn.Linear(4, 10)
    with torch.no_grad():
        emb.weight.copy_(torch.randn(emb.weight.shape, generator=g))
        lin.weight.copy_(torch.randn(lin.weight.shape, generator=g))
        lin.bias.copy_(torch.randn(lin.bias.shape, generator=g))
    return torch.nn.Sequential(emb, lin)


def test_sample_episode_shapes_and_keys():
    torch.manual_seed(0)
    pol = _tiny_policy()
    vocab = {"SEARCH": 0, "ANSWER_TAG": 1, "EOS": 2, "NOISE": 3, "VOCAB": 10,
             "KEY_RANGE": [8, 9], "ANSWER_POOL": [4, 5, 6, 7]}
    prompt = {"prefix": [8], "question_key": 8, "answer_id": 4}
    ep = sample_episode(lambda toks: pol(torch.tensor(toks)).detach().numpy(),
                        prompt, {8: 4, 9: 5}, vocab, np.random.default_rng(0),
                        max_turns=3)
    assert set(ep.keys()) == {"tokens", "is_model", "actions", "final_answer", "n_searches"}
    assert len(ep["tokens"]) == len(ep["is_model"])
    assert ep["is_model"][0] == 0
    assert ep["n_searches"] <= 3


# ---------- grpo_update ----------

def test_grpo_update_single_group_matches_manual():
    torch.manual_seed(0)
    policy = torch.nn.Linear(4, 4)
    ref = torch.nn.Linear(4, 4)
    ref.load_state_dict(policy.state_dict())
    vocab = 4
    tokens = [0, 1, 2, 3]
    is_model = [0, 1, 1, 0]

    class Wrap(torch.nn.Module):
        def __init__(self, lin):
            super().__init__()
            self.lin = lin
        def forward(self, x):
            return self.lin(x)

    # Advantage for a single-episode group: mean == reward, so a = 0 -> loss ~ beta term.
    ep = {"tokens": tokens, "is_model": is_model, "final_answer": 3}
    groups = [{"episodes": [ep], "rewards": [1.0]}]
    loss = grpo_update(Wrap(policy), Wrap(ref), groups, vocab_size=vocab,
                       beta=0.0, epsilon=0.2, lr=0.05)
    # Single episode: mean == reward -> A = 0 -> loss = 0
    assert math.isclose(loss, 0.0, abs_tol=1e-6)


def test_grpo_update_empty_returns_zero_no_step():
    policy = torch.nn.Linear(4, 4)
    ref = torch.nn.Linear(4, 4)
    w_before = policy.weight.detach().clone()
    out = grpo_update(policy, ref, [], vocab_size=4)
    assert out == 0.0
    assert torch.equal(policy.weight.detach(), w_before)


# ---------- run_arm ----------

def test_run_arm_requires_valid_mode():
    with pytest.raises(ValueError):
        run_arm(0, "bogus", n_pairs=4, n_facts=2, n_train=2, n_eval=2, steps=1, group_size=1)


def test_run_arm_keys_and_deterministic():
    out1 = run_arm(0, "grpo", n_pairs=4, n_facts=2, n_train=2, n_eval=2,
                   steps=1, group_size=1)
    out2 = run_arm(0, "grpo", n_pairs=4, n_facts=2, n_train=2, n_eval=2,
                   steps=1, group_size=1)
    assert set(out1.keys()) == {"em", "train_reward"}
    assert math.isclose(out1["em"], out2["em"], abs_tol=1e-6)
    assert math.isclose(out1["train_reward"], out2["train_reward"], abs_tol=1e-6)
