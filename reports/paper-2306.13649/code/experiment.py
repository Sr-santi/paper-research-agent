"""On-policy vs off-policy (frozen-source) GKD on a tabular Markov task."""
import argparse
import json
import time

import numpy as np

from method import sample_sequence, sequence_discrepancy, sgd_update

NUM_CONTEXTS = 6
VOCAB = 5
SEQ_LEN = 10
BETA = 0.5
STEPS = 300
BATCH = 32
N_TRAIN_CONTEXTS = 60
N_VAL = 30
N_TEST = 30
LEARNING_RATES = [0.05, 0.10, 0.20]
INIT_STD = 0.1


def make_teacher(seed):
    return np.random.default_rng(seed + 1000).normal(0.0, 2.0,
                                                     size=(NUM_CONTEXTS, VOCAB + 1, VOCAB))


def make_split(teacher_logits, rng, n, seen):
    """n teacher-sampled (context, sequence) pairs, duplicates rejected."""
    pairs = []
    while len(pairs) < n:
        ctx = int(rng.integers(0, NUM_CONTEXTS))
        seq = sample_sequence(ctx, teacher_logits, SEQ_LEN, rng, temperature=1.0)
        key = (ctx, tuple(int(t) for t in seq))
        if key in seen:
            continue
        seen.add(key)
        pairs.append((ctx, seq))
    return pairs


def evaluate(pairs, teacher_logits, student_logits):
    values = [sequence_discrepancy(ctx, seq, teacher_logits, student_logits, BETA)
              for ctx, seq in pairs]
    return float(np.mean(values))


def train(student_init, teacher_logits, train_contexts, learning_rate, sampling_source,
          rng_seed):
    rng = np.random.default_rng(rng_seed)
    student = student_init.copy()
    frozen = student_init.copy()
    for _ in range(STEPS):
        ctx = rng.choice(train_contexts, size=BATCH, replace=True)
        source = student if sampling_source == "current_student" else frozen
        tokens = np.stack([sample_sequence(int(c), source, SEQ_LEN, rng, temperature=1.0)
                           for c in ctx])
        student = sgd_update(student, ctx, tokens, teacher_logits, BETA, learning_rate)
    return student


def setting_text(lr, source):
    return (f"learning_rate={lr:.2f}, beta={BETA}, steps={STEPS}, batch_size={BATCH}, "
            f"sequence_length={SEQ_LEN}, sampling_source={source}")


def pair_text(ctx, seq):
    return "context=" + str(ctx) + " tokens=" + ",".join(str(int(t)) for t in seq)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    seed = args.seed
    t0 = time.time()

    teacher_logits = make_teacher(seed)
    train_contexts = np.random.default_rng(seed + 4000).integers(0, NUM_CONTEXTS,
                                                                 N_TRAIN_CONTEXTS)
    seen = set()
    val_pairs = make_split(teacher_logits, np.random.default_rng(seed + 2000), N_VAL, seen)
    test_pairs = make_split(teacher_logits, np.random.default_rng(seed + 3000), N_TEST, seen)

    student_init = np.random.default_rng(seed + 5000).normal(
        0.0, INIT_STD, size=(NUM_CONTEXTS, VOCAB + 1, VOCAB))

    sides = {"method": ("current_student", 9000), "baseline": ("frozen_initial_student", 10000)}
    tried = {"method": [], "baseline": []}
    val_scores = {"method": [], "baseline": []}
    best = {}

    for side, (source, rng_offset) in sides.items():
        for lr in LEARNING_RATES:
            tried[side].append(setting_text(lr, source))
            student = train(student_init, teacher_logits, train_contexts, lr, source,
                            rng_seed=seed + rng_offset)
            score = evaluate(val_pairs, teacher_logits, student)
            val_scores[side].append(score)
            if side not in best or score < best[side][0]:
                best[side] = (score, lr, student)

    method_val, method_lr, method_student = best["method"]
    baseline_val, baseline_lr, baseline_student = best["baseline"]
    method_test = evaluate(test_pairs, teacher_logits, method_student)
    baseline_test = evaluate(test_pairs, teacher_logits, baseline_student)

    results = {
        "method_test_jsd": method_test,
        "baseline_test_jsd": baseline_test,
        "method_val_jsd": method_val,
        "baseline_val_jsd": baseline_val,
    }
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)

    fairness = {
        "train": ["context=" + str(int(c)) for c in train_contexts],
        "validation": [pair_text(c, s) for c, s in val_pairs],
        "test": [pair_text(c, s) for c, s in test_pairs],
        "tried": tried,
    }
    with open("fairness.json", "w") as f:
        json.dump(fairness, f, indent=2)

    print(json.dumps(results, indent=2))
    print("val all:", val_scores)
    print("chosen lr: method", method_lr, "baseline", baseline_lr)
    print("elapsed %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
