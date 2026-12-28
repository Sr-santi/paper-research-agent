"""Core of the paper's test-time self-consistent action generation (SAG)."""

import ast
import math

import numpy as np

PARSE_ERROR = 'Error in code parsing'


def sample_action_candidates(probabilities, actions, n, temperature, top_p, rng):
    """Sample n action strings from a tempered / nucleus-filtered distribution."""
    if not isinstance(probabilities, list) or not isinstance(actions, list):
        raise TypeError('probabilities and actions must be lists')
    if len(probabilities) != len(actions):
        raise ValueError('probabilities and actions must have the same length')
    for p in probabilities:
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or p < 0:
            raise ValueError('probabilities must be finite and non-negative')
    if len(actions) == 0:
        return []
    if n <= 0:
        return []

    total = float(sum(probabilities))

    if temperature <= 0:
        probs = [float(p) for p in probabilities] if total > 0 else [1.0] * len(probabilities)
        idx = max(range(len(probs)), key=lambda i: (probs[i], -i))
        return [actions[idx]] * n

    if total == 0:
        weights = [1.0] * len(probabilities)
    else:
        weights = [float(p) ** (1.0 / temperature) if p > 0 else 0.0 for p in probabilities]
    s = sum(weights)
    weights = [w / s for w in weights]

    order = sorted(range(len(weights)), key=lambda i: (-weights[i], i))
    top_p = min(max(float(top_p), 0.0), 1.0)

    if top_p <= 0.0:
        keep = order[:1]
    elif top_p >= 1.0:
        keep = order
    else:
        keep = []
        cum = 0.0
        for i in order:
            keep.append(i)
            cum += weights[i]
            if cum >= top_p - 1e-12:
                break

    kept = np.array([weights[i] for i in keep], dtype=float)
    kept = kept / kept.sum()
    picks = rng.choice(len(keep), size=n, p=kept)
    return [actions[keep[j]] for j in picks]


def execute_action(action, env):
    """Execute a single lookup/add code action against a string-keyed environment."""
    if not isinstance(action, str):
        return (False, PARSE_ERROR)
    try:
        tree = ast.parse(action, mode='eval')
    except Exception:
        return (False, PARSE_ERROR)
    node = tree.body
    if not isinstance(node, ast.Call):
        return (False, PARSE_ERROR)
    if not isinstance(node.func, ast.Name) or node.func.id not in ('lookup', 'add'):
        return (False, PARSE_ERROR)
    if node.keywords:
        return (False, PARSE_ERROR)

    if node.func.id == 'lookup':
        if len(node.args) != 1:
            return (False, PARSE_ERROR)
        arg = node.args[0]
        if not isinstance(arg, ast.Constant) or not isinstance(arg.value, str):
            return (False, PARSE_ERROR)
        key = arg.value
        if key not in env:
            return (False, 'Code execution failed: key not found')
        if not isinstance(env[key], str):
            return (False, 'Code execution failed: value is not a string')
        return (True, env[key])

    # add
    if len(node.args) != 2:
        return (False, PARSE_ERROR)
    vals = []
    for arg in node.args:
        if not isinstance(arg, ast.Constant):
            return (False, PARSE_ERROR)
        v = arg.value
        if isinstance(v, bool) or not isinstance(v, int):
            return (False, PARSE_ERROR)
        vals.append(v)
    return (True, str(vals[0] + vals[1]))


def sag_select(candidates, env):
    """Majority vote over the observations of successfully executed candidates."""
    if not candidates:
        return {'action': '', 'observation': 'Error: no candidates', 'n_valid': 0, 'count': 0}

    results = [execute_action(c, env) for c in candidates]
    successes = [(c, obs) for c, (ok, obs) in zip(candidates, results) if ok]
    if not successes:
        return {'action': candidates[0], 'observation': results[0][1], 'n_valid': 0, 'count': 0}

    counts = {}
    first_seen = {}
    for i, (_, obs) in enumerate(successes):
        counts[obs] = counts.get(obs, 0) + 1
        if obs not in first_seen:
            first_seen[obs] = i

    best_obs = max(first_seen, key=lambda o: (counts[o], -first_seen[o]))
    return {
        'action': successes[first_seen[best_obs]][0],
        'observation': best_obs,
        'n_valid': len(successes),
        'count': counts[best_obs],
    }


def baseline_select(candidates, env):
    """First-candidate baseline: execute only candidates[0]."""
    if not candidates:
        return {'action': '', 'observation': 'Error: no candidates', 'n_valid': 0, 'count': 0}
    ok, obs = execute_action(candidates[0], env)
    return {
        'action': candidates[0],
        'observation': obs,
        'n_valid': 1 if ok else 0,
        'count': 1 if ok else 0,
    }
