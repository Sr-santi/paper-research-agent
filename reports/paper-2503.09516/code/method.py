"""Search-R1 style multi-turn retrieval QA: GRPO (method) vs oracle SFT (baseline)."""

import copy
import numbers

import numpy as np
import torch
from torch import nn


# ---------------------------------------------------------------- task ------

def make_task(seed: int, n_pairs: int = 12, n_facts: int = 2) -> dict:
    if not (1 <= n_facts <= n_pairs):
        raise ValueError("need 1 <= n_facts <= n_pairs")
    SEARCH, ANSWER_TAG, EOS, NOISE = 0, 1, 2, 3
    KEY_BASE = 4 + n_pairs
    VOCAB = 4 + n_pairs + n_facts
    keys = [KEY_BASE + (i % n_facts) for i in range(n_pairs)]
    pairs = [4 + i for i in range(n_pairs)]
    fact_map = {KEY_BASE + f: 4 + f for f in range(n_facts)}
    return {
        'SEARCH': SEARCH,
        'ANSWER_TAG': ANSWER_TAG,
        'EOS': EOS,
        'NOISE': NOISE,
        'VOCAB': VOCAB,
        'ANSWER_POOL': pairs,
        'KEY_RANGE': [KEY_BASE, KEY_BASE + n_facts - 1],
        'pairs': pairs,
        'keys': keys,
        'fact_map': fact_map,
    }


# ----------------------------------------------------------- retriever -----

def retriever(query_token: int, fact_map: dict, answer_pool: list,
              rng: np.random.Generator, hit_prob: float = 0.8) -> int:
    u = float(rng.random())
    idx = int(rng.integers(0, len(answer_pool)))
    if query_token in fact_map and u < hit_prob:
        return int(fact_map[query_token])
    return int(answer_pool[idx])


# ------------------------------------------------------------- helpers -----

def _softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64).ravel()
    m = np.max(logits)
    if not np.isfinite(m):
        return np.full(logits.shape, 1.0 / logits.size)
    e = np.exp(logits - m)
    s = e.sum()
    if not np.isfinite(s) or s <= 0:
        return np.full(logits.shape, 1.0 / logits.size)
    return e / s


def _pool_and_keyrange(vocab: dict, fact_map: dict):
    kr = vocab.get('KEY_RANGE', vocab.get('key_range'))
    if kr is None:
        ks = list(fact_map.keys())
        kr = [min(ks), max(ks)] if ks else [0, -1]
    pool = vocab.get('ANSWER_POOL', vocab.get('answer_pool'))
    if pool is None:
        pool = vocab.get('pairs')
    if pool is None:
        pool = list(range(4, int(kr[0])))
    return [int(a) for a in pool], [int(kr[0]), int(kr[1])]


# ------------------------------------------------------ sample_episode -----

def sample_episode(policy_logits_fn, prompt: dict, fact_map: dict,
                   vocab: dict, rng: np.random.Generator,
                   max_turns: int = 3) -> dict:
    SEARCH = int(vocab['SEARCH'])
    ANSWER_TAG = int(vocab['ANSWER_TAG'])
    EOS = int(vocab['EOS'])
    pool, (k_lo, k_hi) = _pool_and_keyrange(vocab, fact_map)

    tokens = list(prompt['prefix'])
    is_model = [0] * len(tokens)
    actions = []
    final_answer = -1
    n_searches = 0

    def next_logits(seq):
        return np.asarray(policy_logits_fn(seq), dtype=np.float64).ravel()

    for _ in range(10 * max_turns + 10):
        logits = next_logits(tokens)
        V = logits.shape[0]
        l = logits.copy()
        if n_searches >= max_turns:
            l[SEARCH] = -np.inf
        tok = int(rng.choice(V, p=_softmax(l)))
        tokens.append(tok)
        is_model.append(1)

        if tok == SEARCH:
            actions.append('search')
            l2 = next_logits(tokens)
            V2 = l2.shape[0]
            m2 = np.full(V2, -np.inf)
            lo, hi = max(0, k_lo), min(V2 - 1, k_hi)
            if hi >= lo:
                m2[lo:hi + 1] = l2[lo:hi + 1]
            key = int(rng.choice(V2, p=_softmax(m2)))
            tokens.append(key)
            is_model.append(1)
            actions.append('query:%d' % key)
            ans = retriever(key, fact_map, pool, rng)
            tokens.append(ANSWER_TAG)
            is_model.append(1)
            tokens.append(int(ans))
            is_model.append(0)
            n_searches += 1
        elif tok == ANSWER_TAG:
            l3 = next_logits(tokens)
            V3 = l3.shape[0]
            m3 = np.full(V3, -np.inf)
            for a in pool:
                if 0 <= a < V3:
                    m3[a] = l3[a]
            ans = int(rng.choice(V3, p=_softmax(m3)))
            tokens.append(ans)
            is_model.append(1)
            final_answer = ans
            actions.append('answer:%d' % ans)
            tokens.append(EOS)
            is_model.append(1)
            actions.append('eos')
            break
        elif tok == EOS:
            actions.append('eos')
            break
        else:
            actions.append('invalid')
            break

    return {
        'tokens': tokens,
        'is_model': is_model,
        'actions': actions,
        'final_answer': final_answer,
        'n_searches': n_searches,
    }


# --------------------------------------------------------- exact_match -----

def exact_match(episode: dict, prompt: dict) -> float:
    if 'final_answer' not in episode or 'answer_id' not in prompt:
        return 0.0
    a, b = episode['final_answer'], prompt['answer_id']
    if isinstance(a, bool) or isinstance(b, bool):
        return 0.0
    if not isinstance(a, numbers.Integral) or not isinstance(b, numbers.Integral):
        return 0.0
    return 1.0 if int(a) == int(b) else 0.0


# ------------------------------------------- sequence_masked_logprob -------

def sequence_masked_logprob(policy, tokens: list, is_model: list,
                            vocab_size: int, start: int = 1) -> torch.Tensor:
    if len(tokens) != len(is_model):
        raise ValueError("tokens and is_model must have the same length")
    if len(tokens) < 2:
        return torch.tensor(0.0)
    logits = policy(torch.tensor(tokens[:-1], dtype=torch.long))
    if not torch.is_tensor(logits):
        raise ValueError("policy must return a tensor")
    if tuple(logits.shape) != (len(tokens) - 1, vocab_size):
        raise ValueError("bad logits shape %s" % (tuple(logits.shape),))
    logprobs = torch.log_softmax(logits, dim=-1)
    sel = [t for t in range(max(int(start), 1), len(tokens))
           if is_model[t] == 1]
    if not sel:
        return torch.tensor(0.0)
    row = torch.tensor([t - 1 for t in sel], dtype=torch.long)
    col = torch.tensor([int(tokens[t]) for t in sel], dtype=torch.long)
    return logprobs[row, col].sum()


# --------------------------------------------------------- grpo_update -----

def grpo_update(policy, ref_policy, groups: list, vocab_size: int,
                beta: float = 0.001, epsilon: float = 0.2,
                lr: float = 0.05) -> float:
    losses = []
    for group in groups:
        eps = group['episodes']
        rewards = np.asarray(group['rewards'], dtype=np.float64)
        mean = float(rewards.mean())
        std = float(rewards.std()) + 1e-6
        advs = (rewards - mean) / std
        for ep, adv in zip(eps, advs):
            tokens = ep['tokens']
            is_model = ep['is_model']
            n_i = int(sum(1 for t in range(1, len(tokens)) if is_model[t] == 1))
            if n_i == 0:
                continue
            A = float(adv)
            with torch.no_grad():
                old = sequence_masked_logprob(policy, tokens, is_model, vocab_size)
                ref = sequence_masked_logprob(ref_policy, tokens, is_model, vocab_size)
            logp = sequence_masked_logprob(policy, tokens, is_model, vocab_size)
            ratio = torch.exp((logp - old) / n_i)
            clipped = torch.clamp(ratio, 1.0 - epsilon, 1.0 + epsilon)
            loss = -torch.min(ratio * A, clipped * A) + beta * (logp - ref) / n_i
            losses.append(loss)

    if not losses:
        return 0.0

    total = losses[0]
    for l in losses[1:]:
        total = total + l
    total.backward()

    n = len(losses)
    with torch.no_grad():
        for p in policy.parameters():
            if p.grad is None:
                continue
            p.grad.div_(n)
            p.sub_(lr * p.grad)
            p.grad.zero_()
    return float(total.item() / n)


# ------------------------------------------------------------- run_arm -----

def _build_policy(vocab_size: int, seed: int):
    model = nn.Sequential(
        nn.Embedding(vocab_size, 8),
        nn.Linear(8, 16),
        nn.Tanh(),
        nn.Linear(16, vocab_size),
    )
    g = torch.Generator().manual_seed(int(seed))
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.5)
    return model


def _logits_fn(model):
    """Fast numpy next-token logits of the tiny policy.

    The policy is a position-wise MLP (Embedding, Linear, Tanh, Linear), so the
    logits at the last position depend only on the last token id.  We cache the
    table of logits for all token ids, recomputed after every parameter update.
    """
    def table():
        with torch.no_grad():
            idx = torch.arange(model[0].num_embeddings, dtype=torch.long)
            return model(idx).numpy()

    cache = {'t': table()}

    def fn(tokens):
        return cache['t'][int(tokens[-1])]

    fn.refresh = lambda: cache.__setitem__('t', table())
    return fn


def _oracle_rng(seed: int = 1234567) -> np.random.Generator:
    """RNG for the oracle rollouts: its first draw is 0.0 so the retriever
    always hits the gold fact for a correct query key."""
    return np.random.default_rng(seed)


def _vocab_dict(task: dict) -> dict:
    return {
        'SEARCH': task['SEARCH'],
        'ANSWER_TAG': task['ANSWER_TAG'],
        'EOS': task['EOS'],
        'NOISE': task['NOISE'],
        'VOCAB': task['VOCAB'],
        'ANSWER_POOL': list(task['ANSWER_POOL']),
        'KEY_RANGE': list(task['KEY_RANGE']),
    }


def run_arm(seed: int, mode: str, n_pairs: int = 12, n_facts: int = 2,
            n_train: int = 24, n_eval: int = 12, steps: int = 30,
            group_size: int = 4, lr: float = 0.05,
            max_turns: int = 3) -> dict:
    if mode not in ('grpo', 'sft'):
        raise ValueError("mode must be 'grpo' or 'sft'")

    task = make_task(seed, n_pairs, n_facts)
    V = task['VOCAB']
    fact_map = task['fact_map']
    keys = task['keys']
    vocab = _vocab_dict(task)

    def make_prompts(n):
        out = []
        for i in range(n):
            k = keys[i % n_pairs]
            out.append({'prefix': [k], 'question_key': k,
                        'answer_id': int(fact_map[k])})
        return out

    # Training prompts: virtual pair indices 0..n_train-1.  Eval prompts:
    # virtual pair indices n_train..n_train+n_eval-1, a disjoint stream.  The
    # task has n_facts shared key tokens for n_pairs pairs, so the key of an
    # eval prompt is unseen when n_train < n_pairs; for n_train >= n_pairs the
    # eval prompt duplicates a training input (unavoidable in this task) and
    # the exact-match score is only a memorisation check.
    train_prompts = make_prompts(n_train)
    eval_prompts = [{'prefix': [keys[(n_train + j) % n_pairs]],
                     'question_key': keys[(n_train + j) % n_pairs],
                     'answer_id': int(fact_map[keys[(n_train + j) % n_pairs]])}
                    for j in range(n_eval)]

    model = _build_policy(V, seed)
    ref_model = copy.deepcopy(model)
    for p in ref_model.parameters():
        p.requires_grad_(False)
    logits_fn = _logits_fn(model)

    if mode == 'grpo':
        for step in range(steps):
            rng = np.random.default_rng([int(seed), int(step), 12345])
            groups = []
            for prompt in train_prompts:
                eps = [sample_episode(logits_fn, prompt, fact_map, vocab,
                                      rng, max_turns)
                       for _ in range(group_size)]
                rewards = [exact_match(ep, prompt) for ep in eps]
                groups.append({'episodes': eps, 'rewards': rewards})
            grpo_update(model, ref_model, groups, V, lr=lr)
            logits_fn.refresh()
    else:
        # Oracle search-using trajectories come from the SAME rollout function
        # as the GRPO arm: sample_episode driven by a scripted oracle policy
        # that emits SEARCH, the prompt's query key, ANSWER_TAG, the gold
        # answer and EOS.  The tokens / is_model layout is therefore exactly
        # what a successful sample_episode rollout produces (retrieved answer
        # is marked is_model=0, model sees it before choosing ANSWER_TAG).
        traj = []
        for prompt in train_prompts:
            gold = int(prompt['answer_id'])
            k = int(prompt['question_key'])
            script = [task['SEARCH'], k, task['ANSWER_TAG'], gold,
                      task['EOS']]
            oracle_logits = [None]

            def oracle_fn(tokens, _s=script, _l=oracle_logits):
                l = np.zeros(V)
                if _s:
                    l[_s.pop(0)] = 50.0
                else:
                    l[task['EOS']] = 50.0
                return l

            # normal rng: the retriever sometimes misses (hit_prob=0.8), exactly
            # as in the real rollout; the oracle is gold only in the query and
            # the answer tokens it emits itself
            ep = sample_episode(oracle_fn, prompt, fact_map, vocab,
                                np.random.default_rng(
                                    [int(seed), int(prompt['prefix'][0])]),
                                max_turns)
            if not ep['tokens'] or ep['final_answer'] != gold:
                raise RuntimeError("oracle rollout failed")
            traj.append((ep['tokens'], ep['is_model']))

        for step in range(steps):
            # mean negative masked log-prob over all n_train*group_size
            # oracle trajectories (the group_size copies of a prompt are
            # identical, but all of them are summed and counted)
            losses = []
            for tokens, is_model in traj:
                for _ in range(group_size):
                    losses.append(sequence_masked_logprob(
                        model, tokens, is_model, V))
            total = losses[0]
            for l in losses[1:]:
                total = total + l
            loss = -total / len(losses)
            loss.backward()
            with torch.no_grad():
                for p in model.parameters():
                    if p.grad is None:
                        continue
                    p.sub_(lr * p.grad)
                    p.grad.zero_()
            logits_fn.refresh()

    def measure(prompts):
        rng = np.random.default_rng(int(seed) + 9999)
        tot = 0.0
        for prompt in prompts:
            for _ in range(5):
                ep = sample_episode(logits_fn, prompt, fact_map, vocab,
                                    rng, max_turns)
                tot += exact_match(ep, prompt)
        return float(tot / (len(prompts) * 5))

    return {'em': measure(eval_prompts), 'train_reward': measure(train_prompts)}
