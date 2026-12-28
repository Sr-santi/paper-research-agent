import argparse
import json

import numpy as np

from method import (teacher_distribution, sample_action, distill_step,
                    selective_reward, binary_reward, _softmax)

TEACHER_SEED = 0
N_TRAIN, N_VAL, N_TEST = 2000, 300, 300
N_KD = 15
N_RL = 300
LRS = [0.05, 0.1, 0.2]
BETA = 0.1
KD_PASSES = 5  # paper: 5 cold-start KD epochs


def make_data(seed):
    data_rng = np.random.default_rng(seed)
    train = data_rng.standard_normal((N_TRAIN, 4))
    val = data_rng.standard_normal((N_VAL, 4))
    test = data_rng.standard_normal((N_TEST, 4))

    # gold action = argmax of teacher_distribution(state, TEACHER_SEED)
    teacher_w = np.random.default_rng(TEACHER_SEED).standard_normal((4, 4))
    gold_train = np.argmax(train @ teacher_w.T, axis=1)
    gold_val = np.argmax(val @ teacher_w.T, axis=1)
    gold_test = np.argmax(test @ teacher_w.T, axis=1)

    # 15 correct teacher trajectories, as the contract prescribes: the first
    # 15 training states where the sampled teacher action equals the gold
    # (argmax) action.  This selection conditions on the gold action (it is
    # an oracle-correct subset), but the exact same 15 trajectories are given
    # to BOTH sides, so the KD start is identical for method and baseline.
    traj_rng = np.random.default_rng(seed + 1000)
    kd_steps = []
    for i in range(N_TRAIN):
        if len(kd_steps) == N_KD:
            break
        tl = teacher_w @ train[i]
        aseed = int(traj_rng.integers(0, 2 ** 31 - 1))
        a = sample_action(tl, aseed)
        if a == int(gold_train[i]):
            kd_steps.append({"state": train[i].copy(),
                             "action": a,
                             "teacher_logits": tl.copy()})
    return teacher_w, train, val, test, gold_train, gold_val, gold_test, kd_steps


def success(W, states, golds):
    return float(np.mean(np.argmax(states @ W.T, axis=1) == golds))


def run_kd(kd_steps, lr):
    W = np.zeros((4, 4), dtype=np.float64)
    for _ in range(KD_PASSES):
        W = distill_step(W, kd_steps, lr=lr)
    return W


REWARD_CONFIG = {
    "method": "selective_reward(action, gold, student_logits, teacher_logits, beta=0.1)",
    "baseline": "binary_reward(action, gold)",
    "beta": BETA,
    "base_signal": "both sides return 1.0 on a correct action (selective_reward "
                   "and binary_reward agree there); on a wrong action the "
                   "baseline returns 0.0 and the method returns -beta*KL",
}


def step_reward(side, action, gold, student_logits, teacher_logits):
    """Reward used by each side, exactly as the contract specifies it.

    method  -> selective_reward(..., beta=BETA) directly (1.0 if correct,
               else -beta*KL(p_teacher || p_student)).
    baseline-> binary_reward(...) directly (1.0 if correct else 0.0).
    No rescaling or clipping is applied to either side: the only difference
    between the two sides is the reward function itself.
    """
    if side == "method":
        return selective_reward(action, gold, student_logits, teacher_logits, beta=BETA)
    return binary_reward(action, gold)


def run_rl(W0, lr, side, train, gold_train, teacher_w, rl_seed):
    rng = np.random.default_rng(rl_seed)
    W = W0.copy()
    n = len(train)
    for _ in range(N_RL):
        idx = int(rng.integers(0, n))
        aseed = int(rng.integers(0, 2 ** 31 - 1))
        s = train[idx]
        z = W @ s
        a = sample_action(z, aseed)
        r = step_reward(side, a, int(gold_train[idx]), z, teacher_w @ s)
        p = _softmax(z)
        e = np.zeros(4)
        e[a] = 1.0
        W = W + lr * r * np.outer(e - p, s)
    return W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    seed = args.seed

    (teacher_w, train, val, test,
     gold_train, gold_val, gold_test, kd_steps) = make_data(seed)

    rl_seed = seed + 2000
    results = {}
    tried = {}
    chosen = {}

    # KD is deterministic given (kd_steps, lr): one distilled policy per lr,
    # computed once and reused by both sides, so the distillation start is
    # identical for method and baseline.  The candidate grid is a joint
    # (KD lr, RL lr) grid restricted to kd_lr == rl_lr, as the contract's
    # settings list ("lr=0.05, beta=0.1", ...) prescribes.
    kd_policies = {lr: run_kd(kd_steps, lr) for lr in LRS}

    for side in ("method", "baseline"):
        val_scores = {}
        policies = {}
        settings = []
        for lr in LRS:
            W_kd = kd_policies[lr]
            W_rl = run_rl(W_kd, lr, side, train, gold_train, teacher_w, rl_seed)
            val_scores[lr] = success(W_rl, val, gold_val)
            policies[lr] = (W_kd, W_rl)
            settings.append("lr=%g, beta=%g" % (lr, BETA))
        best_lr = max(LRS, key=lambda lr: val_scores[lr])
        W_kd, W_rl = policies[best_lr]
        results["%s_val_success" % side] = val_scores[best_lr]
        results["%s_test_success" % side] = success(W_rl, test, gold_test)
        tried[side] = settings
        chosen[side] = best_lr
        if side == "method":
            results["kd_only_test_success"] = success(W_kd, test, gold_test)

    print(json.dumps(results, indent=2))
    print("chosen lrs:", chosen)
    print("kd trajectories:", len(kd_steps))

    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)

    fairness = {
        "train": [str(s.tolist()) for s in train],
        "validation": [str(s.tolist()) for s in val],
        "test": [str(s.tolist()) for s in test],
        "tried": {"method": tried["method"], "baseline": tried["baseline"]},
        "config": {
            "seed": seed,
            "rl_seed": rl_seed,
            "teacher_seed": TEACHER_SEED,
            "beta": BETA,
            "reward": REWARD_CONFIG,
            "reward_rescaled": False,
            "kd_passes": KD_PASSES,
            "kd_steps_shared_by_both_sides": len(kd_steps),
            "kd_selection": "first 15 training states whose sampled teacher "
                            "action equals the teacher argmax (oracle-correct "
                            "subset, identical for both sides)",
            "candidate_grid": "joint (kd_lr, rl_lr) with kd_lr == rl_lr in "
                              "[0.05, 0.1, 0.2], one lr chosen per side on "
                              "validation",
            "chosen_lr": {"method": chosen["method"], "baseline": chosen["baseline"]},
            "n_rl_steps": N_RL,
        },
    }
    with open("fairness.json", "w") as f:
        json.dump(fairness, f, indent=2)


if __name__ == "__main__":
    main()
