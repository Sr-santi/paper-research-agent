import numpy as np


def make_samples(count, seed, forbid=None):
    forbid_set = set() if forbid is None else set(forbid)
    P = [(a, b, c) for a in range(10) for b in range(10) for c in range(10)
         if (a, b, c) not in forbid_set]
    if count < 0:
        raise ValueError('count must be nonnegative')
    if count > len(P):
        raise ValueError('count exceeds remaining pool size')
    if count == 0:
        return []
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(P), size=count, replace=False)
    return [{'a': int(P[i][0]), 'b': int(P[i][1]), 'c': int(P[i][2]),
             'ans': int(P[i][0] * P[i][1] + P[i][2])} for i in chosen]


def agent_features(a, b, c):
    if not (type(a) is int and type(b) is int and type(c) is int):
        raise TypeError('a, b and c must be ints')
    if not (0 <= a <= 9 and 0 <= b <= 9 and 0 <= c <= 9):
        raise ValueError('a, b and c must be in 0..9')
    return [a / 9, b / 9, c / 9]


def answer_features(a, b, c, obs):
    if not (type(a) is int and type(b) is int and type(c) is int
            and type(obs) is int):
        raise TypeError('a, b, c and obs must be ints')
    if not (0 <= a <= 9 and 0 <= b <= 9 and 0 <= c <= 9):
        raise ValueError('a, b and c must be in 0..9')
    return [a / 9, b / 9, c / 9, obs / 81]


def execute_action(action, a, b, c):
    if type(action) is not int:
        raise TypeError('action must be an int')
    if not (type(a) is int and type(b) is int and type(c) is int):
        raise TypeError('a, b and c must be ints')
    if not (0 <= a <= 9 and 0 <= b <= 9 and 0 <= c <= 9):
        raise ValueError('a, b and c must be in 0..9')
    if action == 0:
        return int(a)
    if action == 1:
        return int(a * b)
    if action == 2:
        return int(a + b)
    raise ValueError('unknown action')


def accuracy(preds, gold):
    if type(preds) is not list or type(gold) is not list:
        raise TypeError('preds and gold must be lists of ints')
    for x in preds:
        if type(x) is not int:
            raise TypeError('preds and gold must be lists of ints')
    for x in gold:
        if type(x) is not int:
            raise TypeError('preds and gold must be lists of ints')
    if len(gold) == 0:
        raise ValueError('lists must be non-empty')
    if len(preds) != len(gold):
        raise ValueError('lengths must match')
    return sum(1 for p, g in zip(preds, gold) if p == g) / len(gold)
