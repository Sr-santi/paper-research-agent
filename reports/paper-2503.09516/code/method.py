import numpy as np

RANGES = {'train': (20, 320), 'val': (1000, 1100), 'test': (2000, 2100)}
ACTION_TOKENS = list(range(12)) + [14]
EOS, SEARCH, ANSWER, INFO_CLOSE, INFO_OPEN = 14, 10, 11, 13, 12


def make_split(seed: int, n: int, split: str) -> dict:
    if split not in RANGES:
        raise ValueError(f"unknown split {split!r}")
    lo, hi = RANGES[split]
    if n <= 0:
        return {'examples': [], 'query_map': {}}
    if n > hi - lo:
        raise ValueError(f"n={n} exceeds split size {hi - lo}")
    rng = np.random.RandomState(seed)
    n_single = n // 2
    examples, qmap = [], {}
    for i in range(n):
        item = lo + i
        d = int(rng.randint(0, 10))
        hops = 1 if i < n_single else 2
        if hops == 1:
            qmap[item] = d
        else:
            p = (d + 1) % 10
            qmap[item] = p
            qmap[p] = d
        examples.append({
            'prompt': [17, 18, 15, item, 16],
            'item_token': item,
            'answer': d,
            'hops': hops,
        })
    return {'examples': examples, 'query_map': qmap}


STRUCT_TOKENS = (INFO_OPEN, INFO_CLOSE, 15, 16, 17, 18)


def _scan_map(context, query_map):
    for t in reversed(context):
        if t in query_map:
            return t
    return None


def retriever(context, query_map):
    """Deterministic search engine. Unknown keys are returned unchanged."""
    last_close = -1
    for i, t in enumerate(context):
        if t == INFO_CLOSE:
            last_close = i
    key = None
    if last_close >= 0:
        # an INFO_CLOSE decides the lookup: use the digit right before it
        if last_close > 0 and 0 <= context[last_close - 1] <= 9:
            key = context[last_close - 1]
        else:
            key = _scan_map(context, query_map)
    else:
        key = _scan_map(context, query_map)
        if key is None:
            # nothing lookup-able: fall back to the last query item token
            for t in reversed(context):
                if t not in STRUCT_TOKENS:
                    key = t
                    break
    if key is None:
        key = -1
    value = query_map.get(key, key)
    return [INFO_OPEN, value, INFO_CLOSE]


def _sample(probs, allowed, rng):
    p = np.asarray(probs, dtype=float).copy()
    kept = p[allowed]
    total = kept.sum()
    if total <= 0:
        kept = np.full(len(allowed), 1.0 / len(allowed))
    else:
        kept = kept / total
    cdf = np.cumsum(kept)
    r = rng.random() * cdf[-1]
    idx = int(np.searchsorted(cdf, r, side='right'))
    idx = min(idx, len(allowed) - 1)
    return allowed[idx]


def _probs(policy_fn, tokens):
    p = np.asarray(policy_fn(list(tokens)))
    if p.shape != (40,):
        raise ValueError(f"policy must return shape (40,), got {p.shape}")
    return p


def run_rollout(policy_fn, prompt, retriever_fn, query_map, max_turns, seed, mode):
    if mode not in ('interleaved', 'rag'):
        raise ValueError(f"unknown mode {mode!r}")
    rng = np.random.RandomState(seed)
    tokens = list(prompt)
    mask = [0] * len(tokens)
    if max_turns <= 0:
        return {'tokens': tokens, 'mask': mask, 'answer': -1, 'done': False}

    if mode == 'rag':
        for _ in range(2):
            # both retrievals are computed from the ORIGINAL prompt only
            block = retriever_fn(list(prompt), query_map)
            tokens += list(block)
            mask += [0] * len(block)
        probs = _probs(policy_fn, tokens)
        digit = _sample(probs, list(range(10)), rng)
        tokens.append(digit)
        mask.append(1)
        return {'tokens': tokens, 'mask': mask, 'answer': digit, 'done': True}

    for _ in range(max_turns):
        probs = _probs(policy_fn, tokens)
        a = _sample(probs, ACTION_TOKENS, rng)
        if a == EOS:
            tokens.append(EOS)
            mask.append(1)
            return {'tokens': tokens, 'mask': mask, 'answer': -1, 'done': False}
        if a == SEARCH:
            tokens.append(SEARCH)
            mask.append(1)
            block = retriever_fn(list(tokens), query_map)
            tokens += list(block)
            mask += [0] * len(block)
            continue
        if a == ANSWER:
            tokens.append(ANSWER)
            mask.append(1)
            probs = _probs(policy_fn, tokens)
            digit = _sample(probs, list(range(10)), rng)
            tokens.append(digit)
            mask.append(1)
            return {'tokens': tokens, 'mask': mask, 'answer': digit, 'done': True}
        tokens.append(a)
        mask.append(1)
        return {'tokens': tokens, 'mask': mask, 'answer': a, 'done': True}
    return {'tokens': tokens, 'mask': mask, 'answer': -1, 'done': False}


def extract_answer(tokens):
    last = -1
    for i, t in enumerate(tokens):
        if t == ANSWER:
            last = i
    if last < 0 or last + 1 >= len(tokens):
        return -1
    nxt = tokens[last + 1]
    return nxt if 0 <= nxt <= 9 else -1


def masked_pg_loss(logp_new, logp_old, reward, mask, eps):
    if not (len(logp_new) == len(logp_old) == len(mask)):
        raise ValueError("length mismatch")
    if any(m not in (0, 1) for m in mask):
        raise ValueError("mask entries must be 0 or 1")
    if not (0 <= eps < 1):
        raise ValueError("eps must be in [0,1)")
    idx = [i for i, m in enumerate(mask) if m == 1]
    if not idx:
        return 0.0
    terms = []
    for i in idx:
        ratio = float(np.exp(logp_new[i] - logp_old[i]))
        clipped = min(max(ratio, 1 - eps), 1 + eps)
        terms.append(min(ratio * reward, clipped * reward))
    return float(np.mean(terms))
