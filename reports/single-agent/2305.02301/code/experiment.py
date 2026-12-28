"""Experiment: does multi-task training with rationales (Distilling step-by-step)
beat label-only finetuning on the same small set of training examples?

Task (synthetic, made in code): input = 4 digits a b c d.
    s = (a + b) mod 5,  t = (c + d) mod 5,  label = (s * t) mod 5
A teacher solves every training input and also emits the intermediate values
[s, t] as a rationale. The "method" trains the tiny model with the paper's
multi-task loss   alpha * L_label + (1 - alpha) * L_rationale   using task
prefixes (<label> / <expl>) and then predicts only the label at test time.
The "baseline" is standard finetuning on the same inputs with only the labels.
Both sides see the same training examples, the same model, the same number of
training steps, and tune their learning rate on the validation split (2
candidates each: lr in LR_GRID). The test split is only scored once, at the
end. At test time the method predicts only the label, exactly like the
baseline (no teacher and no rationale are available to either side).
"""

import argparse
import itertools
import json

import numpy as np

import method

MOD = 5
N_TRAIN, N_VAL, N_TEST = 800, 200, 300
EPOCHS = 45
BATCH_SIZE = 64
D_MODEL = 24
ALPHA = 0.5  # paper default loss weight for the label loss
LR_GRID = [1e-3, 3e-3]


def solve_task(digits):
    a, b, c, d = (int(x) for x in digits)
    s = (a + b) % MOD
    t = (c + d) % MOD
    return str((s * t) % MOD), [str(s), str(t)]


def make_data(seed):
    rng = np.random.default_rng(seed)
    combos = [list(c) for c in itertools.product([str(d) for d in range(10)], repeat=4)]
    idx = rng.permutation(len(combos))

    def build(sl):
        out = []
        for i in sl:
            digits = combos[i]
            label, rationale = solve_task(digits)
            out.append({"digits": digits, "label": label, "rationale": rationale})
        return out

    train = build(idx[:N_TRAIN])
    val = build(idx[N_TRAIN:N_TRAIN + N_VAL])
    test = build(idx[N_TRAIN + N_VAL:N_TRAIN + N_VAL + N_TEST])
    return train, val, test


def label_accuracy(model, examples):
    hits = [method.predict_label(model, e["digits"]) == e["label"] for e in examples]
    return float(np.mean(hits))


def rationale_accuracy(model, examples):
    hits = [method.predict_rationale(model, e["digits"]) == e["rationale"] for e in examples]
    return float(np.mean(hits))


def model_input_text(example):
    # exactly the token sequence the model gets when it is asked for the label
    return " ".join(method.label_input(example["digits"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    seed = args.seed

    train, val, test = make_data(seed)

    sides = [("baseline", False), ("method", True)]  # (name, use_rationale)
    tried = {"method": [], "baseline": []}
    chosen = {}

    for name, use_rat in sides:
        best = None
        for lr in LR_GRID:
            model = method.train_model(
                train, use_rationale=use_rat, alpha=ALPHA, lr=lr,
                epochs=EPOCHS, seed=seed, batch_size=BATCH_SIZE, d_model=D_MODEL,
            )
            val_acc = label_accuracy(model, val)
            tried[name].append(f"lr={lr:g}")
            print(f"[val] {name:8s} lr={lr:g}  {val_acc:.3f}", flush=True)
            if best is None or val_acc > best["val_acc"]:
                best = {"lr": lr, "val_acc": val_acc, "model": model,
                        "use_rationale": use_rat}
        chosen[name] = best

    # single evaluation on the untouched test split
    results = {
        "method_test_accuracy": label_accuracy(chosen["method"]["model"], test),
        "baseline_test_accuracy": label_accuracy(chosen["baseline"]["model"], test),
        "method_val_accuracy": chosen["method"]["val_acc"],
        "baseline_val_accuracy": chosen["baseline"]["val_acc"],
        "method_best_lr": chosen["method"]["lr"],
        "baseline_best_lr": chosen["baseline"]["lr"],
        "method_rationale_test_accuracy": rationale_accuracy(chosen["method"]["model"], test),
        "n_train": len(train),
        "n_val": len(val),
        "n_test": len(test),
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "alpha": ALPHA,
        "chance_accuracy": 1.0 / MOD,
    }
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)

    fairness = {
        "train": [model_input_text(e) for e in train],
        "validation": [model_input_text(e) for e in val],
        "test": [model_input_text(e) for e in test],
        "tried": tried,
    }
    with open("fairness.json", "w") as f:
        json.dump(fairness, f, indent=2)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
