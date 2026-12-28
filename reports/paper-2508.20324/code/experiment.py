"""Synthetic agentic-RAG QA comparing selective-KL RL against plain EM-reward RL."""
import argparse
import json

import numpy as np

from method import exact_match, retrieve, kd_loss, selective_kl_reward

V = 4                 # vocabulary size (query tokens and answer tokens)
STRENGTH = 4.0        # frozen teacher logit strength
BETA = 0.1            # enlarged KL penalty for the 4-token vocabulary
N_TRAIN, N_EVAL = 200, 120
KD_EPOCHS, KD_BATCH, KD_LR, LAMBDA_KL = 5, 64, 2e-4, 1.0
RL_STEPS, RL_BATCH, RL_LR = 50, 32, 3e-4

CORPUS = {f"doc{q}": f"answer {(q + 1) % V}" for q in range(V)}


def log_softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def onehot(labels, size=V):
    return np.eye(size)[np.asarray(labels)]


def sample(logp, rng):
    """Sample one token per row from log-probabilities."""
    u = rng.random((len(logp), 1))
    return (np.exp(logp).cumsum(axis=1) > u).argmax(axis=1)


def make_questions(n, rng):
    topics = rng.integers(0, V, size=n)
    feats = np.zeros((n, V + 2))
    feats[np.arange(n), topics] = 1.0
    feats[:, V:] = rng.normal(0.0, 0.5, size=(n, 2))
    return feats, topics


def retrieve_doc(queries):
    """Retrieve the document for each query; return its answer token and one-hot."""
    texts = [retrieve(str(int(q)), CORPUS, 1)[0] for q in queries]
    doc_ans = np.array([int(t.split()[-1]) for t in texts])
    return doc_ans, onehot(doc_ans)


def teacher_logp(topics, doc_ans):
    """Frozen teacher logits with strength STRENGTH, conditioned consistently.

    Row 0 is the query distribution given the question; row 1 is the answer
    distribution given the question *and the document actually retrieved*
    (whose answer token is `doc_ans`), so both rows match the student's inputs.
    """
    q = log_softmax(STRENGTH * onehot(topics))
    a = log_softmax(STRENGTH * onehot(doc_ans))
    return np.stack([q, a], axis=1)          # (N, 2, V)


class Student:
    """Two linear softmax heads: query head (6 -> 4) and answer head (10 -> 4)."""

    def __init__(self, rng):
        self.Wq = rng.normal(0.0, 0.01, size=(V + 2, V))
        self.bq = np.zeros(V)
        self.Wa = rng.normal(0.0, 0.01, size=(2 * V + 2, V))
        self.ba = np.zeros(V)

    def copy(self):
        s = Student(np.random.default_rng(0))
        s.Wq, s.bq, s.Wa, s.ba = self.Wq.copy(), self.bq.copy(), self.Wa.copy(), self.ba.copy()
        return s

    def params(self):
        return [self.Wq, self.bq, self.Wa, self.ba]

    def query_logp(self, feats):
        return log_softmax(feats @ self.Wq + self.bq)

    def answer_logp(self, feats, doc_oh):
        x = np.concatenate([feats, doc_oh], axis=1)
        return log_softmax(x @ self.Wa + self.ba)


class Adam:
    def __init__(self, params, lr):
        self.lr = lr
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            mh = self.m[i] / (1 - 0.9 ** self.t)
            vh = self.v[i] / (1 - 0.999 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + 1e-8)


def head_grads(feats, doc_oh, g):
    """Backprop dL/dlogits (N,2,V) into the two linear heads."""
    gq, ga = g[:, 0, :], g[:, 1, :]
    xa = np.concatenate([feats, doc_oh], axis=1)
    return [feats.T @ gq, gq.sum(0), xa.T @ ga, ga.sum(0)]


def kd_phase(student, feats, topics, rng):
    """Phase 1: KD on teacher trajectories whose final answer is correct."""
    teacher_query = log_softmax(STRENGTH * onehot(topics))
    q_s = sample(teacher_query, rng)
    doc_ans, docs = retrieve_doc(q_s)
    tl = teacher_logp(topics, doc_ans)
    a_s = sample(tl[:, 1, :], rng)
    keep = a_s == (topics + 1) % V          # keep correct final answers only
    feats, tl, docs = feats[keep], tl[keep], docs[keep]
    opt = Adam(student.params(), KD_LR)
    total, nb = 0.0, 0
    for _ in range(KD_EPOCHS):
        order = rng.permutation(len(feats))
        for start in range(0, len(feats), KD_BATCH):
            b = order[start:start + KD_BATCH]
            s_logp = np.stack([student.query_logp(feats[b]),
                               student.answer_logp(feats[b], docs[b])], axis=1)
            total += sum(kd_loss(s_logp[i], tl[b[i]], LAMBDA_KL) for i in range(len(b)))
            nb += len(b)
            g = (1 + LAMBDA_KL) * (np.exp(s_logp) - np.exp(tl[b])) / (2 * len(b))
            opt.step(student.params(), head_grads(feats[b], docs[b], g))
    return student, total / nb


def rl_phase(student, feats, topics, rng, use_selective_kl):
    """Phase 2: REINFORCE on student-generated trajectories.

    The two arms differ only in the reward function.  The reward is applied
    only to the decision that actually determined the outcome: on a wrong
    query the answer token is not penalised (it was sampled under the wrong
    document) and on a right query with a wrong answer the query token is
    not penalised.
    """
    opt = Adam(student.params(), RL_LR)
    gold = (topics + 1) % V
    for _ in range(RL_STEPS):
        b = rng.integers(0, len(feats), size=RL_BATCH)
        f, tp = feats[b], topics[b]
        qp = student.query_logp(f)
        q_s = sample(qp, rng)
        doc_ans, docs = retrieve_doc(q_s)
        ap = student.answer_logp(f, docs)
        a_s = sample(ap, rng)
        s_logp = np.stack([qp, ap], axis=1)
        tl = teacher_logp(tp, doc_ans)      # same conditioning as the student
        a_ok = a_s == gold[b]
        q_ok = q_s == tp
        rewards = np.array([
            selective_kl_reward(bool(c), s_logp[i], tl[i], BETA) if use_selective_kl
            else (1.0 if c else 0.0)
            for i, c in enumerate(a_ok)])
        # score-function surrogate L = -sum_t w_t log pi(a_t), dL/dlogits =
        # -w_t (onehot(a_t) - softmax); weight only the responsible token.
        w_q = np.where(q_ok == a_ok, rewards, 0.0)
        w_a = np.where(q_ok | a_ok, rewards, 0.0)
        target = np.zeros_like(s_logp)
        target[np.arange(len(f)), 0, q_s] = 1.0
        target[np.arange(len(f)), 1, a_s] = 1.0
        w = np.stack([w_q, w_a], axis=1)[:, :, None]
        g = -w * (target - np.exp(s_logp)) / (2 * len(f))
        opt.step(student.params(), head_grads(f, docs, g))
    return student


def evaluate(student, feats, topics):
    q = student.query_logp(feats).argmax(1)
    _, docs = retrieve_doc(q)
    a = student.answer_logp(feats, docs).argmax(1)
    gold = [(t + 1) % V for t in topics]
    return float(np.mean([exact_match(str(int(p)), str(g)) for p, g in zip(a, gold)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    feats_tr, top_tr = make_questions(N_TRAIN, rng)
    feats_ev, top_ev = make_questions(N_EVAL, rng)

    init = Student(np.random.default_rng(args.seed + 1))
    kd, kd_loss_value = kd_phase(init.copy(), feats_tr, top_tr, np.random.default_rng(args.seed + 2))
    shared_em = evaluate(kd, feats_ev, top_ev)

    method = rl_phase(kd.copy(), feats_tr, top_tr, np.random.default_rng(args.seed + 3), True)
    base = rl_phase(kd.copy(), feats_tr, top_tr, np.random.default_rng(args.seed + 3), False)

    res = {"shared_kd_eval_exact_match": shared_em,
           "method_eval_exact_match": evaluate(method, feats_ev, top_ev),
           "baseline_eval_exact_match": evaluate(base, feats_ev, top_ev)}
    print(f"phase-1 kd_loss={kd_loss_value:.4f}")
    with open("results.json", "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
