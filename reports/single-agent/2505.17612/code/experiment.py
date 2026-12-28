"""Agent distillation (tools) vs chain-of-thought distillation (no tools).

Both sides train the same tiny student language model on the same training
questions, from the same teacher trajectories, with the same training budget
(epochs, batch size, number of optimiser steps) and the same candidate
hyper-parameters.  They only differ in *what* is distilled: reason-act-observe
trajectories, where the student may call the retrieval tool at test time
(method), or static question -> answer traces (baseline).

Each side picks its own learning rate on the validation examples; the test
examples are used once, at the very end.
"""

import argparse
import json

import torch

import method

torch.set_num_threads(1)

EPOCHS = 8
CANDIDATES = [{"learning_rate": 1e-3}, {"learning_rate": 3e-3}]   # same for both


def score(model, examples, kb, mode, need_tool):
    sub = [ex for ex in examples if ex["needs_tool"] == need_tool]
    return method.evaluate(model, sub, kb, mode)


def main(seed):
    task = method.make_task(seed=seed)
    kb = task["kb"]

    builders = {
        "method": lambda ex: method.agent_sequence(ex, kb),
        "baseline": lambda ex: method.cot_sequence(ex, kb),
    }
    modes = {"method": "agent", "baseline": "cot"}

    results = {}
    tried = {}
    for side in ["method", "baseline"]:
        train_sequences = [builders[side](ex) for ex in task["train"]]
        best = None
        for cfg in CANDIDATES:
            model = method.train_student(train_sequences, epochs=EPOCHS,
                                         lr=cfg["learning_rate"], seed=seed)
            val_acc = method.evaluate(model, task["validation"], kb, modes[side])
            print(f"[{side}] lr={cfg['learning_rate']}: val_acc={val_acc:.3f}")
            if best is None or val_acc > best[0]:
                best = (val_acc, cfg, model)
        val_acc, cfg, model = best
        test_acc = method.evaluate(model, task["test"], kb, modes[side])
        print(f"[{side}] chosen lr={cfg['learning_rate']}: test_acc={test_acc:.3f}")
        results[f"{side}_test_acc"] = test_acc
        results[f"{side}_val_acc"] = val_acc
        results[f"{side}_best_setting"] = cfg
        results[f"{side}_test_acc_tool"] = score(model, task["test"], kb,
                                                 modes[side], True)
        results[f"{side}_test_acc_no_tool"] = score(model, task["test"], kb,
                                                    modes[side], False)
        tried[side] = CANDIDATES

    results["chance_test_acc"] = 1.0 / method.NUM
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)

    fairness = {
        "train": [method.render(ex) for ex in task["train"]],
        "validation": [method.render(ex) for ex in task["validation"]],
        "test": [method.render(ex) for ex in task["test"]],
        "tried": tried,
    }
    with open("fairness.json", "w") as f:
        json.dump(fairness, f, indent=2)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    main(args.seed)
