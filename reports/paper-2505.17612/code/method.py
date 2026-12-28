import re

PARTS = ('THOUGHT: ', 'CODE: ', 'ARG: ')
ARGS_RE = re.compile(r'^[+-]?[0-9]+$')
CODES = {'ADD', 'MUL', 'SET', 'ANSWER'}


def parse_step(text: str) -> dict:
    if not isinstance(text, str):
        raise ValueError('text must be str')
    s = text.strip()
    parts = s.split(' | ')
    if len(parts) != 3:
        raise ValueError('expected exactly 3 parts')
    for p, prefix in zip(parts, PARTS):
        if not p.startswith(prefix):
            raise ValueError('part must start with %r' % prefix)
    thought, code, arg_s = (p[len(prefix):].strip() for p, prefix in zip(parts, PARTS))
    if not code:
        raise ValueError('code must be non-empty')
    if not ARGS_RE.match(arg_s):
        raise ValueError('arg must be an integer')
    return {'thought': thought, 'code': code, 'arg': int(arg_s)}


def _valid_state(state):
    return (isinstance(state, dict) and set(state.keys()) == {'value', 'history'}
            and isinstance(state['value'], int) and not isinstance(state['value'], bool)
            and isinstance(state['history'], list)
            and all(isinstance(h, int) and not isinstance(h, bool) for h in state['history']))


def tool_observe(code, arg, state: dict) -> dict:
    copied = {'value': state['value'], 'history': list(state['history'])} if _valid_state(state) else {'value': 0, 'history': []}

    def err(name):
        return {'ok': False, 'output': 0, 'error': name, 'is_answer': False, 'state': copied}

    if not isinstance(code, str):
        return err('invalid_code')
    if not isinstance(arg, int) or isinstance(arg, bool):
        return err('invalid_arg')
    if not _valid_state(state):
        return err('invalid_state')
    if code not in CODES:
        return err('unknown_code')
    new = {'value': copied['value'], 'history': list(copied['history'])}
    if code == 'ADD':
        new['value'] = new['value'] + arg
        new['history'].append(new['value'])
        out = new['value']
    elif code == 'MUL':
        new['value'] = new['value'] * arg
        new['history'].append(new['value'])
        out = new['value']
    elif code == 'SET':
        new['value'] = arg
        new['history'].append(arg)
        out = arg
    else:  # ANSWER
        out = arg
    return {'ok': True, 'output': out, 'error': '', 'is_answer': code == 'ANSWER', 'state': new}


def encode(text: str, vocab: dict) -> list:
    return [vocab[t] for t in text.split()]


def simulate_agent(generate, question: str, vocab: dict, max_steps: int, seed: int) -> dict:
    inv = {v: k for k, v in vocab.items()}

    def encode_obs(text):
        # observation text may contain error names / digits the caller's vocab lacks
        return [vocab.get(t, vocab.get('<UNK>', 0)) for t in text.split()]

    prompt = encode('Q: ' + question, vocab)
    state = {'value': 0, 'history': []}
    steps, target, logs = [], [], []
    final_answer = None
    for i in range(max(0, max_steps)):
        prompt.extend(encode('<STEP>', vocab))
        ids = [vocab[t] if isinstance(t, str) else int(t) for t in generate(list(prompt), seed, i)]
        target.extend(ids)
        toks = [inv.get(t, '<UNK>') for t in ids]
        if '<END>' in toks:  # ignore anything after the end marker
            toks = toks[:toks.index('<END>')]
        toks = [t for t in toks if t != '<STEP>']
        if 'THOUGHT:' in toks:
            toks = toks[toks.index('THOUGHT:'):]
        text = ' '.join(toks)
        try:
            parsed = parse_step(text)
            res = tool_observe(parsed['code'], parsed['arg'], state)
            obs_text = ('OK ' + str(res['output'])) if res['ok'] else ('ERR ' + res['error'])
            step = {'thought': parsed['thought'], 'code': parsed['code'], 'arg': parsed['arg'],
                    'ok': res['ok'], 'output': res['output'], 'error': res['error'],
                    'is_answer': res['is_answer'], 'observation_text': obs_text}
            state = res['state']
            if res['ok'] and res['is_answer']:
                final_answer = res['output']
        except ValueError:
            obs_text = 'ERR parse_error'
            step = {'thought': '', 'code': '', 'arg': 0, 'ok': False, 'output': 0,
                    'error': 'parse_error', 'is_answer': False, 'observation_text': obs_text}
        steps.append(step)
        target.extend(encode_obs(obs_text))
        logs.append('step=%d; ok=%s; is_answer=%s; output=%d; error=%s' % (
            i, step['ok'], step['is_answer'], step['output'], step['error']))
        prompt.extend(encode_obs('THOUGHT: %s | CODE: %s | ARG: %d <OBS> %s <END_OBS>' % (
            step['thought'], step['code'], step['arg'], obs_text)))
        if step['ok'] and step['is_answer']:
            break
    return {'steps': steps, 'final_answer': final_answer, 'prompt_tokens': prompt,
            'target_tokens': target, 'step_logs': logs}


def make_trajectory(question: str, secret: int, op: str, arg: int, vocab: dict) -> dict:
    if op not in ('ADD', 'MUL', 'SET'):
        raise ValueError('bad op')
    if not isinstance(secret, int) or isinstance(secret, bool) or not isinstance(arg, int) or isinstance(arg, bool):
        raise ValueError('secret and arg must be ints')
    v1 = tool_observe(op, arg, {'value': 0, 'history': []})['output']
    answer = v1 + secret
    steps = [
        {'thought': 'compute', 'code': op, 'arg': arg,
         'observation_tokens': [vocab['OBS'], vocab[str(v1)], vocab['NOISE' + str(secret % 3)]]},
        {'thought': 'answer', 'code': 'ANSWER', 'arg': answer,
         'observation_tokens': [vocab['OBS'], vocab[str(answer)]]},
    ]
    prompt = [vocab['Q:']] + encode(question, vocab)
    target = []
    for st in steps:
        target.extend(encode('THOUGHT: %s | CODE: %s | ARG: %d' % (st['thought'], st['code'], st['arg']), vocab))
        target.extend(st['observation_tokens'])
    return {'question': question, 'steps': steps, 'answer': answer,
            'prompt_tokens': prompt, 'target_tokens': target}


def run_agent_eval(model_predict, examples: list, vocab: dict) -> dict:
    n = len(examples)
    correct = 0
    for i, ex in enumerate(examples):
        out = simulate_agent(model_predict, ex['question'], vocab, 3, i)
        if out['final_answer'] == ex['answer']:
            correct += 1
    return {'accuracy': correct / n if n > 0 else 0.0, 'n': n}
