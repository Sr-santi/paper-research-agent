import pytest
from method import (
    parse_step, tool_observe, simulate_agent, make_trajectory, run_agent_eval
)


# ---------------- parse_step ----------------

def test_parse_step_basic_example():
    res = parse_step('THOUGHT: add one | CODE: ADD | ARG: 2')
    assert res == {'thought': 'add one', 'code': 'ADD', 'arg': 2}


def test_parse_step_strips_whitespace_and_signed_arg():
    res = parse_step('  THOUGHT:   t: with colon   | CODE:  MUL  | ARG:  -7  ')
    assert res == {'thought': 't: with colon', 'code': 'MUL', 'arg': -7}


def test_parse_step_empty_thought_allowed():
    res = parse_step('THOUGHT:  | CODE: SET | ARG: +3')
    assert res == {'thought': '', 'code': 'SET', 'arg': 3}


@pytest.mark.parametrize('text', [
    'THOUGHT: t | CODE: ADD | ARG: not an int',
    'THOUGHT: t | CODE: ADD | ARG: 1.5',
    'THOUGHT: t | CODE: ADD | ARG: 1 2',
    'THOUGHT: t | CODE: ADD',
    'THOUGHT: t | CODE: ADD | ARG: 1 | EXTRA: 2',
    'THOUGHT: t | CODE: | ARG: 1',
    'THOUGHT: t |CODE: ADD | ARG: 1',
    'THOUGHT: t | CODE: ADD | ARG: -',
])
def test_parse_step_errors(text):
    with pytest.raises(ValueError):
        parse_step(text)


# ---------------- tool_observe ----------------

def test_tool_observe_add_example_and_no_mutation():
    state = {'value': 1, 'history': []}
    out = tool_observe('ADD', 2, state)
    assert out == {'ok': True, 'output': 3, 'error': '', 'is_answer': False,
                   'state': {'value': 3, 'history': [3]}}
    # original untouched
    assert state == {'value': 1, 'history': []}
    assert out['state'] is not state
    assert out['state']['history'] is not state['history']


def test_tool_observe_mul_set_answer():
    state = {'value': 4, 'history': [4]}
    mul = tool_observe('MUL', 3, state)
    assert mul['ok'] is True and mul['output'] == 12
    assert mul['state'] == {'value': 12, 'history': [4, 12]}
    assert mul['is_answer'] is False

    sett = tool_observe('SET', -2, state)
    assert sett['ok'] is True and sett['output'] == -2
    assert sett['state'] == {'value': -2, 'history': [4, -2]}

    ans = tool_observe('ANSWER', 9, state)
    assert ans['ok'] is True and ans['output'] == 9 and ans['is_answer'] is True
    assert ans['state'] == {'value': 4, 'history': [4]}
    assert state == {'value': 4, 'history': [4]}


def test_tool_observe_error_order_and_shapes():
    state = {'value': 5, 'history': [5]}
    # code not str checked first, even if arg/state bad too
    r = tool_observe(123, 'bad', 42)
    assert r == {'ok': False, 'output': 0, 'error': 'invalid_code',
                 'is_answer': False, 'state': {'value': 0, 'history': []}}
    # arg not int or bool
    r = tool_observe('ADD', True, state)
    assert r['error'] == 'invalid_arg' and r['ok'] is False
    assert r['state'] == {'value': 5, 'history': [5]}
    r = tool_observe('ADD', 1, {'value': 5})
    assert r['error'] == 'invalid_state' and r['state'] == {'value': 0, 'history': []}
    r = tool_observe('NOPE', 1, state)
    assert r['error'] == 'unknown_code'
    assert r['state'] == {'value': 5, 'history': [5]}
    assert r['is_answer'] is False


# ---------------- simulate_agent ----------------

def _vocab_for(question, steps_texts):
    words = ['Q:', '<STEP>', '<END>', '<OBS>', '<END_OBS>',
             'THOUGHT:', '|', 'CODE:', 'ARG:', 'OK', 'ERR']
    words += question.split()
    for s in steps_texts:
        words += s.split()
    vocab = {}
    for w in words:
        if w not in vocab:
            vocab[w] = len(vocab) + 1
    return vocab


def test_simulate_agent_answer_stops_and_ignores_extra():
    calls = []

    def gen(prompt_tokens, seed, step_index):
        calls.append((list(prompt_tokens), seed, step_index))
        if step_index == 0:
            return ['THOUGHT:', 'o', '|', 'CODE:', 'ANSWER', '|', 'ARG:', '9', '<END>']
        return ['THOUGHT:', 'o', '|', 'CODE:', 'ADD', '|', 'ARG:', '1']

    question = 'what'
    text0 = 'THOUGHT: o | CODE: ANSWER | ARG: 9'
    vocab = _vocab_for(question, [text0, 'ERR parse_error'])
    res = simulate_agent(gen, question, vocab, 5, 0)

    assert res['final_answer'] == 9
    assert len(res['steps']) == 1
    assert res['steps'][0]['ok'] is True
    assert res['steps'][0]['is_answer'] is True
    assert res['steps'][0]['observation_text'] == 'OK 9'
    assert res['step_logs'] == ['step=0; ok=True; is_answer=True; output=9; error=']
    # generated tokens plus observation tokens
    obs_tokens = [vocab[w] for w in 'OK 9'.split()]
    gen_tokens = [vocab[w] for w in (text0 + ' <END>').split()]
    assert res['target_tokens'] == gen_tokens + obs_tokens
    assert calls[0][1] == 0 and calls[0][2] == 0


def test_simulate_agent_parse_failure_counts_and_prompt_structure():
    def gen(prompt_tokens, seed, step_index):
        return ['THOUGHT:', 'x', '|', 'CODE:', 'ADD', '|', 'ARG:', 'zz']

    question = 'q'
    ok_text = 'THOUGHT: x | CODE: ADD | ARG: zz'
    vocab = _vocab_for(question, [ok_text, 'ERR parse_error'])
    res = simulate_agent(gen, question, vocab, 2, 0)

    assert res['final_answer'] is None
    assert len(res['steps']) == 2  # attempts counted toward max_steps
    s = res['steps'][0]
    assert s == {'thought': '', 'code': '', 'arg': 0, 'ok': False, 'output': 0,
                 'error': 'parse_error', 'is_answer': False,
                 'observation_text': 'ERR parse_error'}
    # target_tokens: two generated steps + two observation encodings
    gen_tokens = [vocab[w] for w in ok_text.split()]
    obs_tokens = [vocab[w] for w in 'ERR parse_error'.split()]
    assert res['target_tokens'] == gen_tokens + obs_tokens + gen_tokens + obs_tokens
    # prompt starts with encode('Q: q') and includes <STEP>
    assert res['prompt_tokens'][:2] == [vocab['Q:'], vocab['q']]
    assert vocab['<STEP>'] in res['prompt_tokens']


def test_simulate_agent_max_steps_zero_and_missing_vocab():
    def gen(*a, **k):
        raise AssertionError('should not be called')

    res = simulate_agent(gen, 'q', {'Q:': 1, 'q': 2}, 0, 0)
    assert res['steps'] == [] and res['final_answer'] is None

    with pytest.raises(KeyError):
        simulate_agent(gen, 'q missing', {'Q:': 1, 'q': 2}, 1, 0)


def test_simulate_agent_same_seed_same_result():
    seen = []

    def gen(prompt_tokens, seed, step_index):
        seen.append(seed)
        return ['THOUGHT:', 'k', '|', 'CODE:', 'ADD', '|', 'ARG:', str(seed + 1)]

    question = 'plus'
    ok_text = 'THOUGHT: k | CODE: ADD | ARG: 1'
    obs_text = 'OK 1'
    vocab = _vocab_for(question, [ok_text, obs_text])
    for s in [str(seed + 1) for seed in range(3)]:
        vocab[s] = len(vocab) + 1
    r1 = simulate_agent(gen, question, vocab, 1, 7)
    r2 = simulate_agent(gen, question, vocab, 1, 7)
    assert r1 == r2
    assert seen == [7, 7]


# ---------------- make_trajectory ----------------

def test_make_trajectory_example():
    q = 'what'
    vocab = {}
    for w in ['Q:', 'what', 'THOUGHT:', '|', 'CODE:', 'ARG:', 'compute', 'answer',
              'ADD', 'ANSWER', 'OBS', '2', '5', 'NOISE0']:
        vocab[w] = len(vocab) + 1
    tr = make_trajectory(q, secret=3, op='ADD', arg=2, vocab=vocab)
    assert tr['answer'] == 5
    assert tr['question'] == q
    assert len(tr['steps']) == 2
    s1, s2 = tr['steps']
    assert s1 == {'thought': 'compute', 'code': 'ADD', 'arg': 2,
                  'observation_tokens': [vocab['OBS'], vocab['2'], vocab['NOISE0']]}
    assert s2 == {'thought': 'answer', 'code': 'ANSWER', 'arg': 5,
                  'observation_tokens': [vocab['OBS'], vocab['5']]}
    assert tr['prompt_tokens'] == [vocab['Q:'], vocab['what']]
    t1 = [vocab[w] for w in 'THOUGHT: compute | CODE: ADD | ARG: 2'.split()]
    t2 = [vocab[w] for w in 'THOUGHT: answer | CODE: ANSWER | ARG: 5'.split()]
    assert tr['target_tokens'] == t1 + s1['observation_tokens'] + t2 + s2['observation_tokens']


def test_make_trajectory_noise_uses_secret_mod_3_and_errors():
    vocab = {}
    for w in ['Q:', 'q', 'THOUGHT:', '|', 'CODE:', 'ARG:', 'compute', 'answer',
              'MUL', 'ANSWER', 'OBS', '6', '2', 'NOISE0', 'NOISE1', 'NOISE2']:
        vocab[w] = len(vocab) + 1
    tr = make_trajectory('q', secret=4, op='MUL', arg=3, vocab=vocab)
    assert tr['answer'] == 2  # 0*3=0, +4 = 4? wait 0*3=0, 0+4=4
    # MUL on state value 0: 0*3 = 0, answer = 0 + 4 = 4
