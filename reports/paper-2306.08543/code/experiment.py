"""Experiment: on-policy reverse-KL distillation vs sequence-level KD on a synthetic linear teacher."""
import argparse
import hashlib
import json
import numpy as np

from method import init_params, sample_sequence, kd_gradient

N_FEAT = 6
VOCAB = 4
MAXLEN = 4
NSYM = VOCAB + 1
EOS = VOCAB
N_TRAIN, N_VAL, N_TEST = 150, 60, 60
EPOCHS, BATCH, N_MB = 15, 15, 10
ALPHA = 0.2
LRS = [0.01, 0.03, 0.08, 0.15]
OBJECTIVE = {"method": ("rl", "on-policy reverse-KL"),
             "baseline": ("seqkd", "sequence-level KD")}


def candidate_seed(base_seed, side, lr):
    """Distinct, reproducible sampling stream for each (side, lr) candidate."""
    h = hashlib.sha256(f"{base_seed}|{side}|{lr:.17g}".encode()).digest()
    return int.from_bytes(h[:8], "little") % (2 ** 32)


def make_data(seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(N_TRAIN + N_VAL + N_TEST, N_FEAT))
    return X[:N_TRAIN], X[N_TRAIN:N_TRAIN + N_VAL], X[N_TRAIN + N_VAL:]


def enumerate_sequences():
    out = []

    def rec(pre):
        if pre and pre[-1] == EOS:
            out.append(tuple(pre))
            return
        if len(pre) == MAXLEN:
            out.append(tuple(pre))
            return
        for k in range(NSYM):
            rec(pre + [k])

    rec([])
    return out


SEQS = enumerate_sequences()
LENS = np.array([len(s) for s in SEQS], dtype=np.float64)
TOK = np.zeros((len(SEQS), MAXLEN), dtype=np.int64)
MASK = np.zeros((len(SEQS), MAXLEN), dtype=np.float64)
for _i, _s in enumerate(SEQS):
    TOK[_i, :len(_s)] = _s
    MASK[_i, :len(_s)] = 1.0


def log_probs(params, X):
    W = params["W"]
    b = params["b"]
    z = np.einsum("nf,tsf->nts", X, W) + b[None, :, :]
    m = z.max(axis=2, keepdims=True)
    lse = m + np.log(np.exp(z - m).sum(axis=2, keepdims=True))
    return z - lse


def seq_logprob_matrix(lp):
    out = np.zeros((lp.shape[0], len(SEQS)), dtype=np.float64)
    for t in range(MAXLEN):
        out += lp[:, t, TOK[:, t]] * MASK[None, :, t]
    return out


def exact_stats(params, teacher, X):
    lq = seq_logprob_matrix(log_probs(params, X))
    lp = seq_logprob_matrix(log_probs(teacher, X))
    q = np.exp(lq)
    exp_logp = float(np.mean(np.sum(q * lp, axis=1)))
    mean_len = float(np.mean(np.sum(q * LENS[None, :], axis=1)))
    return exp_logp, mean_len


def run_candidate(init, teacher, Xtr, Xval, lr, side, rng_seed):
    params = {"W": init["W"].copy(), "b": init["b"].copy()}
    rng = np.random.default_rng(rng_seed)
    grad_method = OBJECTIVE[side][0]
    best_val, best_params, best_ep = -np.inf, None, -1
    for ep in range(EPOCHS):
        perm = rng.permutation(N_TRAIN)
        for mb in range(N_MB):
            idx = perm[mb * BATCH:(mb + 1) * BATCH]
            gW = np.zeros_like(params["W"])
            gb = np.zeros_like(params["b"])
            for i in idx:
                x = Xtr[i]
                if side == "method":
                    toks = sample_sequence(params, teacher, x, ALPHA, rng)
                else:
                    toks = sample_sequence(teacher, teacher, x, 1.0, rng)
                g = kd_gradient(params, teacher, x, toks, ALPHA, grad_method)
                gW += g["W"]
                gb += g["b"]
            params["W"] = params["W"] - lr * (gW / BATCH)
            params["b"] = params["b"] - lr * (gb / BATCH)
        val, _ = exact_stats(params, teacher, Xval)
        if np.isfinite(val) and val > best_val:
            best_val = val
            best_params = {"W": params["W"].copy(), "b": params["b"].copy()}
            best_ep = ep
    return best_val, best_params, best_ep


def fmt(x):
    return "x=[" + ", ".join(f"{v:.4f}" for v in x) + "]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    Xtr, Xval, Xtest = make_data(args.seed)
    teacher = init_params(N_FEAT, MAXLEN, VOCAB, 0.7, [-1.2, -0.4, 0.4, 1.2], 123)
    init = init_params(N_FEAT, MAXLEN, VOCAB, 0.1, [0.0] * MAXLEN, 7)

    chosen = {}
    records = {}
    for side in ("method", "baseline"):
        best = None
        recs = []
        for lr in LRS:
            val, params, ep = run_candidate(init, teacher, Xtr, Xval, lr, side,
                                            candidate_seed(args.seed, side, lr))
            recs.append({"lr": lr, "val_logp": float(val), "best_epoch": int(ep)})
            if params is not None and (best is None or val > best[0]):
                best = (val, lr, params, ep)
        for r in recs:
            r["chosen"] = (r["lr"] == best[1])
        chosen[side] = best
        records[side] = recs
        print(side, "candidates(lr,val,ep):",
              [(r["lr"], round(r["val_logp"], 4), r["best_epoch"]) for r in recs],
              "chosen lr=", best[1], "val=", round(best[0], 4), "ep=", best[3])

    results = {}
    for side in ("method", "baseline"):
        _, _, params, _ = chosen[side]
        elp, mlen = exact_stats(params, teacher, Xtest)
        results[f"{side}_test_expected_logp"] = elp
        results[f"{side}_test_mean_length"] = mlen

    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)

    fairness = {
        "train": [fmt(x) for x in Xtr],
        "validation": [fmt(x) for x in Xval],
        "test": [fmt(x) for x in Xtest],
        "tried": {
            side: [
                "lr={lr:.2f}, objective={obj}, alpha={a}, val_expected_logp={v:.4f}, "
                "best_epoch={e}, chosen={c}".format(
                    lr=r["lr"], obj=OBJECTIVE[side][1], a=ALPHA,
                    v=r["val_logp"], e=r["best_epoch"], c=r["chosen"])
                for r in records[side]
            ]
            for side in ("method", "baseline")
        },
    }
    with open("fairness.json", "w") as f:
        json.dump(fairness, f, indent=2)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
