"""Small synthetic experiment for MiniLLM's main idea.

Task: given a prompt x, generate a continuous response y from a teacher mixture
p(y|x) = 0.5 N(x, 0.5^2) + 0.5 N(x + 3, 0.5^2).  The student is a single
Gaussian q_theta(y|x), so it cannot cover both teacher modes.

We compare:
  * method:   MiniLLM reverse-KL on-policy distillation (minillm_loss)
  * baseline: standard forward-KL KD on teacher samples (forward_kl_loss)

Both use the same student architecture, prompts, batch size, training steps and
number of candidate learning rates.  Each side selects its learning rate on the
validation prompts only.  The test prompts are evaluated once at the end.
"""

import argparse
import json

import torch

from method import (
    GaussianMixtureTeacher,
    GaussianStudent,
    evaluate_mode_accuracy,
    evaluate_teacher_logprob,
    forward_kl_loss,
    minillm_loss,
)


# Settings.  All numbers here are experimental settings, not results.
N_TRAIN = 400
N_VAL = 100
N_TEST = 100
HIDDEN = 32
STEPS = 500
BATCH_SIZE = 64
N_SAMPLES_TRAIN = 4
N_SAMPLES_EVAL = 32
LR_CANDIDATES = [0.005, 0.02, 0.05]
TEACHER_SEPARATION = 3.0
TEACHER_SIGMA = 0.5
MODE_TOLERANCE = 0.75


def make_prompts(n, seed):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(n, 1, generator=g) * 2.0 - 1.0).float()


def format_prompt_input(x_value):
    """The short text representation of the actual model input, no answer."""
    return f"x=[{float(x_value):.17g}]"


def train_student(kind, lr, candidate_index, seed, x_train, teacher):
    # Same initialization and minibatch order for both methods at a given
    # candidate index.  The objective and sampling distribution differ.
    torch.manual_seed(seed * 1000 + candidate_index)
    student = GaussianStudent(hidden=HIDDEN)
    optimizer = torch.optim.Adam(student.parameters(), lr=lr)
    # Separate generators so both sides see exactly the same prompt batches.
    batch_gen = torch.Generator().manual_seed(seed * 1000 + candidate_index + 500)
    sample_gen = torch.Generator().manual_seed(seed * 1000 + candidate_index + 800)

    for _ in range(STEPS):
        idx = torch.randint(
            0, x_train.shape[0], (BATCH_SIZE,), generator=batch_gen
        )
        xb = x_train[idx]
        if kind == "method":
            loss = minillm_loss(
                student, teacher, xb, n_samples=N_SAMPLES_TRAIN, generator=sample_gen
            )
        elif kind == "baseline":
            loss = forward_kl_loss(
                student, teacher, xb, n_samples=N_SAMPLES_TRAIN, generator=sample_gen
            )
        else:
            raise ValueError(kind)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return student


def evaluate(student, teacher, x, eval_seed):
    gen = torch.Generator().manual_seed(eval_seed)
    teacher_logprob = evaluate_teacher_logprob(
        student, teacher, x, n_samples=N_SAMPLES_EVAL, generator=gen
    )
    gen = torch.Generator().manual_seed(eval_seed)
    mode_accuracy = evaluate_mode_accuracy(
        student,
        teacher,
        x,
        n_samples=N_SAMPLES_EVAL,
        tolerance=MODE_TOLERANCE,
        generator=gen,
    )
    return teacher_logprob, mode_accuracy


def run_side(kind, teacher, x_train, x_val, seed):
    trials = []
    tried = []
    for candidate_index, lr in enumerate(LR_CANDIDATES):
        setting = f"lr={lr}"
        tried.append(setting)
        student = train_student(
            kind, lr, candidate_index, seed, x_train, teacher
        )
        val_logprob, val_accuracy = evaluate(
            student, teacher, x_val, eval_seed=seed * 1000 + 900 + candidate_index
        )
        trials.append(
            {
                "setting": setting,
                "lr": lr,
                "val_teacher_logprob": float(val_logprob),
                "val_mode_accuracy": float(val_accuracy),
                "student": student,
            }
        )

    # Select only by validation teacher log-density.
    best = max(trials, key=lambda t: t["val_teacher_logprob"])
    return best, trials, tried


def guess_reference(teacher, x_test, seed):
    """A fixed prior N(0, 2^2), independent of x: a no-learning reference."""
    gen = torch.Generator().manual_seed(seed + 12345)
    y = 2.0 * torch.randn(x_test.shape[0], N_SAMPLES_EVAL, generator=gen)
    with torch.no_grad():
        teacher_logprob = teacher.log_prob(x_test, y).mean().item()
        centers = teacher.centers(x_test)
        distance = (y[:, :, None] - centers[:, None, :]).abs().min(dim=-1).values
        mode_accuracy = (distance < MODE_TOLERANCE).float().mean().item()
    return float(teacher_logprob), float(mode_accuracy)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    seed = args.seed

    teacher = GaussianMixtureTeacher(
        separation=TEACHER_SEPARATION, sigma=TEACHER_SIGMA
    )

    x_train = make_prompts(N_TRAIN, seed + 1)
    x_val = make_prompts(N_VAL, seed + 2)
    x_test = make_prompts(N_TEST, seed + 3)

    method_best, method_trials, method_tried = run_side(
        "method", teacher, x_train, x_val, seed
    )
    baseline_best, baseline_trials, baseline_tried = run_side(
        "baseline", teacher, x_train, x_val, seed
    )

    # Test is used only now, once, for the already-selected checkpoints.
    method_test_logprob, method_test_acc = evaluate(
        method_best["student"], teacher, x_test, eval_seed=seed * 1000 + 7001
    )
    baseline_test_logprob, baseline_test_acc = evaluate(
        baseline_best["student"], teacher, x_test, eval_seed=seed * 1000 + 7001
    )
    guess_logprob, guess_acc = guess_reference(teacher, x_test, seed)

    results = {
        "method_name": "MiniLLM reverse-KL on-policy distillation",
        "baseline_name": "Forward-KL KD on teacher samples",
        "method_best_setting": method_best["setting"],
        "baseline_best_setting": baseline_best["setting"],
        "method_val_teacher_logprob": float(method_best["val_teacher_logprob"]),
        "baseline_val_teacher_logprob": float(baseline_best["val_teacher_logprob"]),
        "method_test_teacher_logprob": float(method_test_logprob),
        "baseline_test_teacher_logprob": float(baseline_test_logprob),
        "method_test_mode_accuracy": float(method_test_acc),
        "baseline_test_mode_accuracy": float(baseline_test_acc),
        "guess_test_teacher_logprob": float(guess_logprob),
        "guess_test_mode_accuracy": float(guess_acc),
        "method_val_trials": [
            {
                "setting": t["setting"],
                "val_teacher_logprob": float(t["val_teacher_logprob"]),
                "val_mode_accuracy": float(t["val_mode_accuracy"]),
            }
            for t in method_trials
        ],
        "baseline_val_trials": [
            {
                "setting": t["setting"],
                "val_teacher_logprob": float(t["val_teacher_logprob"]),
                "val_mode_accuracy": float(t["val_mode_accuracy"]),
            }
            for t in baseline_trials
        ],
        "n_train": int(x_train.shape[0]),
        "n_validation": int(x_val.shape[0]),
        "n_test": int(x_test.shape[0]),
        "teacher_separation": float(TEACHER_SEPARATION),
        "teacher_sigma": float(TEACHER_SIGMA),
        "mode_tolerance": float(MODE_TOLERANCE),
        "steps": int(STEPS),
        "batch_size": int(BATCH_SIZE),
        "n_samples_train": int(N_SAMPLES_TRAIN),
        "n_samples_eval": int(N_SAMPLES_EVAL),
        "hidden": int(HIDDEN),
    }

    fairness = {
        "train": [format_prompt_input(v) for v in x_train.flatten().tolist()],
        "validation": [format_prompt_input(v) for v in x_val.flatten().tolist()],
        "test": [format_prompt_input(v) for v in x_test.flatten().tolist()],
        "tried": {
            "method": method_tried,
            "baseline": baseline_tried,
        },
    }

    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
    with open("fairness.json", "w") as f:
        json.dump(fairness, f, indent=2)

    print(
        "method   test teacher_logprob=%.4f mode_acc=%.4f (best %s)"
        % (
            method_test_logprob,
            method_test_acc,
            method_best["setting"],
        )
    )
    print(
        "baseline test teacher_logprob=%.4f mode_acc=%.4f (best %s)"
        % (
            baseline_test_logprob,
            baseline_test_acc,
            baseline_best["setting"],
        )
    )
    print(
        "guess    test teacher_logprob=%.4f mode_acc=%.4f"
        % (guess_logprob, guess_acc)
    )


if __name__ == "__main__":
    main()
