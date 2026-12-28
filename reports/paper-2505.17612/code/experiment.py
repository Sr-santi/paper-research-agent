import argparse
import json
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor

import method

warnings.filterwarnings('ignore', category=ConvergenceWarning)

ALPHAS = [1e-4, 1e-3, 1e-2]

# The action head's teacher label is a constant 1 (the multiply action). With
# early_stopping=True sklearn's R^2 validation score never improves on a
# constant target, so training stops before the head learns and it predicts
# ~0.33 instead of 1. The constant-label action head is therefore declared with
# early_stopping=False; the answer head keeps the declared early_stopping=True,
# n_iter_no_change=20. Both head configs are part of every per-side setting.
ACTION_HEAD_KW = dict(hidden_layer_sizes=(128,), max_iter=2000,
                      early_stopping=False)
ANSWER_HEAD_KW = dict(hidden_layer_sizes=(128,), max_iter=2000,
                      early_stopping=True, n_iter_no_change=20)

# Both sides choose among the same three settings on validation.
SETTINGS = [{'name': f'alpha={a}', 'alpha': a,
             'action_head': ACTION_HEAD_KW, 'answer_head': ANSWER_HEAD_KW}
            for a in ALPHAS]


def _mlp(alpha, seed, kwargs):
    return MLPRegressor(alpha=alpha, random_state=seed, **kwargs)


def _text(s):
    return f"a={s['a']}, b={s['b']}, c={s['c']}"


def _gold(s):
    return s['a'] * s['b'] + s['c']


def _score_pred(pred):
    return int(np.clip(round(float(pred)), 0, 90))


def _train_heads(train, setting, seed, use_tool_obs):
    """Fit both identical-capacity heads (action head + answer head)."""
    alpha = setting['alpha']
    X_act = np.array([method.agent_features(s['a'], s['b'], s['c'])
                      for s in train])
    y_act = np.ones(len(train))  # teacher action label 1 (multiply)
    act_head = _mlp(alpha, seed, setting['action_head']).fit(X_act, y_act)

    def obs(s):
        return s['a'] * s['b'] if use_tool_obs else 0
    X_ans = np.array([method.answer_features(s['a'], s['b'], s['c'], obs(s))
                      for s in train])
    y_ans = np.array([float(_gold(s)) for s in train])
    ans_head = _mlp(alpha, seed, setting['answer_head']).fit(X_ans, y_ans)
    return act_head, ans_head


def _predict_method(data, act_head, ans_head):
    preds = []
    for s in data:
        a, b, c = s['a'], s['b'], s['c']
        ap = act_head.predict([method.agent_features(a, b, c)])[0]
        action = int(np.clip(round(float(ap)), 0, 2))
        obs = method.execute_action(action, a, b, c)
        p = ans_head.predict([method.answer_features(a, b, c, obs)])[0]
        preds.append(_score_pred(p))
    return preds


def _predict_baseline(data, ans_head):
    # Baseline ignores its action head output and gets obs=0 (no tool obs).
    preds = []
    for s in data:
        a, b, c = s['a'], s['b'], s['c']
        p = ans_head.predict([method.answer_features(a, b, c, 0)])[0]
        preds.append(_score_pred(p))
    return preds


def _tried_entry(setting, use_tool_obs):
    usage = ('action head predicts action -> execute_action -> obs=a*b feeds '
             'answer head') if use_tool_obs else \
            ('action head trained identically but its output is ignored; '
             'answer head gets obs=0 (no tool observation)')
    return (f"{setting['name']}; heads_trained=2 (action_head+answer_head); "
            f"action_head={setting['action_head']}; "
            f"answer_head={setting['answer_head']}; usage={usage}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    seed = args.seed

    train = method.make_samples(600, seed, None)
    train_keys = {(s['a'], s['b'], s['c']) for s in train}
    val = method.make_samples(200, seed, train_keys)
    val_keys = {(s['a'], s['b'], s['c']) for s in val}
    test = method.make_samples(200, seed, train_keys | val_keys)
    test_keys = {(s['a'], s['b'], s['c']) for s in test}

    disjoint = {
        'train_validation_overlap': len(train_keys & val_keys),
        'train_test_overlap': len(train_keys & test_keys),
        'validation_test_overlap': len(val_keys & test_keys),
    }
    assert all(v == 0 for v in disjoint.values())

    gold_val = [_gold(s) for s in val]
    gold_test = [_gold(s) for s in test]

    m_val, b_val, m_models, b_models = [], [], [], []
    for setting in SETTINGS:
        # Method: action head + answer head conditioned on executed obs.
        m_act, m_ans = _train_heads(train, setting, seed, use_tool_obs=True)
        m_val.append(method.accuracy(_predict_method(val, m_act, m_ans), gold_val))
        m_models.append((m_act, m_ans))

        # Baseline: same two heads trained identically (action head ignored),
        # answer head sees obs=0.
        b_act, b_ans = _train_heads(train, setting, seed, use_tool_obs=False)
        b_val.append(method.accuracy(_predict_baseline(val, b_ans), gold_val))
        b_models.append(b_ans)

    m_best = int(np.argmax(m_val))
    b_best = int(np.argmax(b_val))

    m_test = method.accuracy(_predict_method(test, *m_models[m_best]), gold_test)
    b_test = method.accuracy(_predict_baseline(test, b_models[b_best]), gold_test)

    results = {
        'method_test_accuracy': float(m_test),
        'baseline_test_accuracy': float(b_test),
        'method_validation_accuracy': float(m_val[m_best]),
        'baseline_validation_accuracy': float(b_val[b_best]),
    }
    with open('results.json', 'w') as f:
        json.dump(results, f, indent=2)

    fairness = {
        'train': [_text(s) for s in train],
        'validation': [_text(s) for s in val],
        'test': [_text(s) for s in test],
        'tried': {
            'method': [_tried_entry(s, True) for s in SETTINGS],
            'baseline': [_tried_entry(s, False) for s in SETTINGS],
        },
        'seed': seed,
        'split_construction': {
            'train': 'make_samples(600, seed, None)',
            'validation': 'make_samples(200, seed, forbid=train_keys)',
            'test': 'make_samples(200, seed, forbid=train_keys|val_keys)',
        },
        'forbid_sizes': {
            'train': 0,
            'validation': len(train_keys),
            'test': len(train_keys | val_keys),
        },
        'disjoint': disjoint,
    }
    with open('fairness.json', 'w') as f:
        json.dump(fairness, f, indent=2)

    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
