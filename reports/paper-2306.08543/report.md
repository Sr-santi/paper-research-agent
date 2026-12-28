# MiniLLM: On-Policy Distillation of Large Language Models

[Paper](https://arxiv.org/abs/2306.08543) (2023-06-14) · No public code found · [Our code](code/)

**On a tiny synthetic task, on-policy reverse-KL distillation with single-step decomposition and teacher-mixed sampling beats sequence-level KD on expected teacher log-likelihood by a small margin, but this does not confirm or reject the paper's claims about real large language models.**

> **Note by the authors of this repository, after reading the report.** For two blind readers this comparison is only partly fair. The method also sees more information from the teacher. [Experiment 27](../../experiments/agent.md#experiment-27-new-papers-and-one-agent-against-the-team).

## Key points of the paper

- Standard KD objectives essentially minimize forward KLD, which forces the student to cover all teacher modes ("essentially minimize the approximated forward Kullback-Leibler divergence (KLD) between the teacher and the student distribution")
- Reverse KLD is proposed as the distillation objective ("We consider minimizing the reverse KLD between the student and teacher model distributions as the learning objective")
- Single-step decomposition reduces variance ("This decomposition gives a more precise and efficient estimation of the single-step generation quality, which reduces the variance during training")
- Teacher-mixed sampling mitigates reward hacking ("suppresses low-quality generation with the teacher's help and alleviates reward hacking")
- MiniLLM lowers exposure bias relative to baselines ("MiniLLM has much lower ExAccErr, and the error stops accumulating in long-text generation")
- MiniLLM improves calibration ("MiniLLM focuses on accurately learning the major parts of the target distribution and narrows the ECE scores gap")

## The public code


The paper's linked repositories do not contain the method: microsoft/LMOps has no MiniLLM distillation code (only data_selection and dpkd, which are different methods), and databrickslabs/dolly is a dataset; no authors' implementation was found and no third-party reimplementation of the algorithm was retrieved. The similarly named repositories kuleshov/minillm and Tongjilibo/build_MiniLLM_from_scratch are unrelated projects (an LLM inference engine and a from-scratch LLM training project), so the lists are left empty.





## What the agent learned

- With a low-capacity student, reverse KL (mode-seeking) can beat forward KL because it concentrates probability on the teacher's main modes instead of covering empty regions.
- Splitting the policy-gradient objective into an exact single-step term plus a long-term term reduces variance in sequence-level distillation.
- Mixing the teacher distribution into the student's sampling distribution with importance correction is a simple remedy for reward hacking in on-policy language-model training.
- Length normalisation of the return term is needed so the model cannot game the objective with short or empty outputs.
- Adding a pre-training language-model loss next to policy optimisation keeps general ability without hurting instruction following.

## What it implemented

- A linear factorised teacher and student over a small vocabulary with an EOS symbol and a fixed maximum length.
- Exact logits, sequence log-probability and teacher-mixed sequence sampling.
- Two gradient routines: sequence-level KD and the reverse-KL policy gradient with single-step decomposition and teacher-mixed importance weights.
- Selection of one learning rate per side by exact expected teacher log-prob on validation prompts, followed by a single test measurement.

## How

- Both sides used the same prompts, the same initial student, the same number of updates and the same validation rule; only the distillation objective differed.
- Each (side, learning rate) candidate got its own sampling stream derived by hashing the seed with the side and the learning rate, so candidates are reproducible but do not share rolls.
- Test was measured once per side by exact expected teacher log-prob on unseen prompts.

## Results

- Test expected teacher log-prob, higher is better: method -3.63, baseline -3.89.
- Mean sequence length was 3.29 for the method and 3.32 for the baseline.
- The method beat the baseline on this one run, but only by a small margin.

| Result | Mean | Seeds 0, 1, 2 | What it means |
|:--|--:|:--|:--|
| method_test_expected_logp | -3.63 | -3.61, -3.64, -3.65 | Exact E_{y~q_method}[log p_teacher(y\|x)] averaged over 60 test prompts; higher is better. |
| method_test_mean_length | 3.29 | 3.34, 3.3, 3.24 | Expected generated sequence length under the method student on test prompts; diagnostic only. |
| baseline_test_expected_logp | -3.89 | -3.88, -3.92, -3.88 | Exact E_{y~q_baseline}[log p_teacher(y\|x)] averaged over 60 test prompts; higher is better. |
| baseline_test_mean_length | 3.32 | 3.33, 3.36, 3.26 | Expected generated sequence length under the baseline student on test prompts; diagnostic only. |

## What this does not say

- This is tiny and synthetic: linear models over a handful of symbols and length four, not GPT-2 or LLaMA, so it does not confirm or reject the numbers of the paper.
- Validation peaked at the last epoch for every candidate on both sides, so the budget may be too short and the largest learning rate may win by validation noise; do not conclude that this learning rate is best for the method.
- We dropped the paper's length normalisation, PPO-style clipping and language-model pre-training term, so only the core objective was tested.
- The gap is small and seed-dependent, so it can arise from the changes between seeds; do not read it as a decisive advantage.
- No confidence interval or multi-seed statistics were computed; do not conclude that the method is generally better or that reverse KL is better on real language models.
- Simplified: Teacher and student are tiny linear factorized models over 5 symbols and length 4, not GPT-2/LLaMA.
- Simplified: No SFT phase, no pre-training language-model loss, no PPO-style ratio clipping, and no length normalization.
- Simplified: Only the central reverse-KL on-policy policy-gradient distillation objective is tested; teacher-mixed sampling alpha=0.2 is kept for the method and sequence-level KD is the baseline.
- Simplified: Sequence-level KD samples teacher sequences and minimizes their negative log-likelihood, matching the paper's main comparison.

## Checks

- 15 of 16 hidden tests pass. A judge that did not see the code decided that 1 of the tests did not follow the contract.
- Fairness of the plan, checked before the code: it passes the 7 questions.
- Review of the comparison: 0 serious problems left, 3 found earlier and sent back.
- 6 claims about the paper and 0 about its code have an exact quote, checked by code.
- The numbers come from running the final files again in a new container, not from the model.

## Setup and cost

- task: paper, model: deepseek, search: parallel, coder: loop, thinking: code, context: summary, checker: hidden_tests, send_back: 2, language: English, budget_usd: 0.25
- US$0.030, 48 calls to the model, 412 seconds

| Stage | US$ | Seconds |
|:--|--:|--:|
| read | 0.0036 | 39 |
| look at the code | 0.0010 | 30 |
| plan | 0.0127 | 200 |
| write hidden tests | 0.0012 | 16 |
| implement | 0.0094 | 87 |
| check | 0.0010 | 22 |
| report | 0.0008 | 7 |
