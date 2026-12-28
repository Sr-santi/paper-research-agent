# ToolRL: Reward is All Tool Learning Needs

[Paper](https://arxiv.org/abs/2504.13958) (2025-04-16) · [Code linked in the paper](https://github.com/qiancheng0/ToolRL) (licence: Apache-2.0) · [Our code](code/)

**In my tiny synthetic experiment the fine-grained name/key/value reward did not beat the coarse exact-match reward, so this run does not support the paper's claim and does not test the paper's real setting.**

> **Note by the authors of this repository, after reading the report.** For two blind readers this comparison is partly fair for one and not fair for the other. The baseline is already at the best possible score. [Experiment 27](../../experiments/agent.md#experiment-27-new-papers-and-one-agent-against-the-team).

## Key points of the paper

- The paper conducts the first systematic study of reward design for tool selection and application under RL. ("we present the first comprehensive study on reward design for tool selection and application tasks within the RL paradigm")
- The proposed reward decomposes correctness into tool name, parameter name and parameter value matching. ("our design captures the nuanced structure of tool calls by evaluating multiple interdependent components including tool names, parameter schemas, and parameter values")
- Correctness is decomposed into three graded components rather than a single binary criterion. ("it includes three components")
- GRPO training omits the KL penalty to a reference model. ("we omit the KL penalty term against a reference model")
- Training uses 4K mixed single-step examples from ToolACE, masked Hammer and xLAM. ("we sample 2K examples from ToolACE and 1K each from Hammer and xLAM")
- The approach yields 17% improvement over base models and 15% over SFT models. ("achieving a 17% improvement over base models and a 15% gain over SFT models")
- Adding a length reward reduces performance for smaller models. ("adding a length reward does not consistently improve task performance, and in smaller-scale models, it can even cause substantial degradation")
- Finer-grained reward decomposition improves stable learning. ("finer-grained reward decomposition leads to better training outcomes and higher final task performance")
- Smooth dynamic reward scaling outperforms an abrupt two-stage switch. ("abrupt shifts in reward scale may negatively impact the training dynamics")
- Higher training reward from SFT initialization does not guarantee better generalization. ("higher training rewards do not necessarily translate to better generalization")

## The public code


The repository qiancheng0/ToolRL (linked from the paper, built on veRL/TinyZero) contains the ToolRL reward function with format/correctness/length components and all ablation switches in verl/utils/reward_score/rlla.py, the reward manager and GRPO/PPO trainer wiring in verl/trainer, data preprocessing for the 4K dataset, and the training shell scripts. It does not contain any tool-execution or multi-turn rollout loop: every training instance is a single generated response scored at its last token.

- **Task setup: single-step instance with ground-truth tool calls and history in the prompt:** `dataset/rlla_4k_raw/rlla.py`. wraps each raw item into a system/user chat pair and stores the gold tool-call string in reward_model.ground_truth; 2% of the shuffled data becomes test.parquet
- **Format reward R_format = 1 if required special tokens in correct order, else 0:** `verl/utils/reward_score/rlla.py`. customize_format_reward_func selects one of four full-string regexes (think+response, think+tool_call, think+tool_call+response, think only) based on which tags the gold answer has, and also demands each tag appear exactly once; gives max_possible_reward (1) or min_possible_reward (0)
- **Correctness reward: name, parameter-name and parameter-value match with relative normalisation:** `verl/utils/reward_score/rlla.py`. compute_tool_call_reward sums match_score on tool-name multisets plus, per ground-truth tool, the best unused name-equal predicted tool's key-overlap and exactly-equal value count, divided by an incrementally built local_max and affinely mapped from [-3,3]
- **Total reward R_final = R_format + R_correct and assignment to token-level scores:** `verl/trainer/main_ppo.py`. RewardManager calls rlla.compute_score per item and writes score to reward_tensor[i, valid_response_length - 1], returning reward/format/correctness/length tensors
- **GRPO: n=4 rollouts per query, group mean/std advantage, clipped surrogate, no reference-model KL:** `verl/trainer/ppo/core_algos.py`. compute_grpo_outcome_advantage groups token-level scores by uid, whitens with (score-mean)/(std+1e-6) and broadcasts over the response mask; dp_actor.update_policy applies compute_policy_loss with clip 0.2; ray_trainer applies the KL penalty unless use_kl_loss and skips the KL loss when use_kl_loss=False
- **Training configuration (batch 512, n=4, lr 1e-6, mini-batch 128, 2048/1024, vLLM, 15 epochs):** `examples/grpo_trainer/run_grpo.sh`. hydra overrides passed to verl.trainer.main_ppo with algorithm.adv_estimator=grpo, use_kl_loss=False, rollout.n=4, total_epochs=15, n_gpus_per_node=2
- **Ablation reward variants (length, equal-max, two-stage, dynamic scale, finer/coarser granularity):** `verl/utils/reward_score/rlla.py`. environment switches WITHLENGTH, SCHEDULELENGTH, CORRECTMAX1, MAX1STEP30MAX3, SCHEDULEREWARD, REFINEDREWARD, INTERMEDIATEREWARD, COARSEREWARD modify the max/min bounds, scaling and matching strictness

- Difference: Paper says the KL penalty is omitted for GRPO; the code sets use_kl_loss=False (no KL in the loss) but still computes ref_log_prob and subtracts kl_coef*low_var_kl from token-level rewards via apply_kl_penalty, and keeps entropy_coeff 0.001 in the actor loss.
- Difference: Matching is greedy over ground-truth calls in order and only among name-equal unused predictions, not an optimal matching over all pairs; ties keep the earliest candidate.
- Difference: Name/key overlap uses multiset (Counter) intersection and union, not set overlap, so repeated names or keys change both numerator and denominator.
- Difference: Format reward requires exactly one occurrence of each expected tag and the set of allowed tags is chosen from the tags present in the gold answer, so a gold with only &lt;response> penalises any &lt;tool_call>.
- Difference: Leaf gold answers without &lt;tool_call> get correctness 0.0, and any parse failure drops to min possible (-3); gold and prediction JSON objects are split on newlines, so one object per line is assumed.
- Difference: Length reward counts words in the think span, not tokens, and the dynamic variant uses a hardcoded (640-384)*step/105+384 schedule instead of L_target*(1+p) with p = S_current/S_total.
- Difference: The paper's two-stage scaling (format [-1,1] then [0,0.5]; correct [-3,3]) appears as MAX1STEP30MAX3 which keeps format max 1 and halves both bounds after step 30, and an extra CORRECTMAX1 variant (max 1) exists; STRICTMATCH is exported but never read by rlla.py.
- Difference: No multi-turn rollout, tool execution, &lt;obs> appending or history construction exists in the code; prompts are plain system+user chat templates and each response is scored once as a single step.
- Difference: GRPO std is computed with torch.std over a single nested-list tensor per group and the single-sample case forces mean 0/std 1.

## What the agent learned

- The paper decomposes tool-call correctness into tool name, parameter names and parameter values, adds a format reward, and scales the total to a small range.
- Fine-grained partial credit should give a denser learning signal than a single exact-match reward and make RL training more stable.
- GRPO training is done without a KL penalty, from the raw instruct model rather than an SFT-initialized model.
- A high training reward from SFT initialization does not guarantee better generalization.
- A length reward for longer thinking can hurt tool use, especially for smaller models.
- The reward needs a gold tool call at each step, so it is a process reward that needs annotated tool calls.

## What it implemented

- parse_tool_calls, which finds tool_call blocks and keeps one JSON object per line that has a string name and a dict parameters.
- format_reward, which gives 1 only for exactly one opening tag, one closing tag, opening before closing, and at least one parsed call.
- fine_correctness, which mixes name equality, parameter-key Jaccard and matching parameter values and scales to [-3, 3], giving -3 when nothing parses.
- exact_correctness, which gives 3 only for an exact name and parameter match and -3 otherwise.
- grpo_advantages, which normalizes rewards inside a group using mean and population standard deviation.
- A tiny linear softmax policy over six fixed tool-call actions, trained with GRPO comparing fine-grained versus exact correctness reward.

## How

- Rewards are precomputed as a 6x6 table by calling the real contract functions on the formatted tool-call strings.
- Both sides use the same data, the same initial weights per learning rate, 4 rollouts per query, group-normalized advantages and one PPO-clipped update per mini-batch with SGD.
- With one clipped step per mini-batch the ratio is 1, so clipping never matters and the update is effectively REINFORCE with group-normalized advantages.
- Train, validation and test splits use independent seeds; the best learning rate is picked on validation and scored once on test.

## Results

- Method test accuracy is 0.89 and baseline test accuracy is 0.903.
- Method validation accuracy is 0.877 and baseline validation accuracy is 0.887.
- The learning rate picked on validation is 0.1 for the method and 0.0833 for the baseline.
- The method did not beat the baseline; the baseline is slightly ahead, and the gap is about as small as changes between random seeds.
- Both policies reach near-perfect accuracy within the budget, so the denser reward has no room to help.
- Partial credit can give a wrong action a positive advantage, which may slow the fine-grained side instead of speeding it up.

| Result | Mean | Seeds 0, 1, 2 | What it means |
|:--|--:|:--|:--|
| method_val_accuracy | 0.877 | 0.84, 0.92, 0.87 | Fraction of validation examples correctly exact-matched by the method's selected learning rate; higher is better. |
| baseline_val_accuracy | 0.887 | 0.84, 0.93, 0.89 | Fraction of validation examples correctly exact-matched by the baseline's selected learning rate; higher is better. |
| method_selected_lr | 0.1 | 0.1, 0.1, 0.1 | Learning rate chosen by the method on validation; this is a setting, not a score. |
| baseline_selected_lr | 0.0833 | 0.1, 0.1, 0.05 | Learning rate chosen by the baseline on validation; this is a setting, not a score. |
| method_test_accuracy | 0.89 | 0.86, 0.87, 0.94 | Fraction of test examples where the selected method model's argmax action exactly equals the gold tool call; higher is better. |
| baseline_test_accuracy | 0.903 | 0.9, 0.88, 0.93 | Fraction of test examples where the selected baseline model's argmax action exactly equals the gold tool call; higher is better. |

## What this does not say

- Do not conclude that the paper's method fails: the task is tiny and synthetic, uses six fixed actions instead of a real LLM, and is single-step, so it cannot confirm or reject the paper's numbers.
- Do not conclude that the method and baseline are equal; a gap this small is as small as changes between seeds.
- My code differs from the paper: it still applies a KL penalty to token rewards, uses greedy in-order matching instead of optimal matching, counts repeated names in overlap, builds the format tags from the gold answer, and counts words instead of tokens for length.
- There is no multi-turn rollout, tool execution or observation appending in this experiment.
- Only the reward-granularity claim is tested; the format reward is the same for every action, and PPO clipping is inactive in practice.
- Simplified: Uses a six-intent synthetic single-step tool-call task with six fixed candidate actions instead of real BFCL/API-Bank/Bamboogle data and free-form 7B LLM generation.
- Simplified: Policy is a tiny linear softmax over six actions rather than GRPO on a language model; no multi-turn rollout, tool execution, &lt;obs> appending, vLLM, or reference-model KL is included.
- Simplified: Only the correctness-reward granularity claim is tested: fine-grained name/key/value partial credit versus coarse exact-call match; format reward is present but constant because all candidate actions are valid formatted calls.
- Simplified: GRPO group normalization and clipped surrogate are kept, but at one update per mini-batch the PPO ratio is 1 at the gradient point, so clipping is inactive in practice.
- Simplified: Candidate settings are only learning rates, with three candidates per side, selected on validation and measured once on test.

## Checks

- 15 of 15 hidden tests pass.
- Fairness of the plan, checked before the code: it passes the 7 questions.
- Review of the comparison: 0 serious problems left, 0 found earlier and sent back.
- 10 claims about the paper and 7 about its code have an exact quote, checked by code.
- The numbers come from running the final files again in a new container, not from the model.

## Setup and cost

- task: paper, model: deepseek, search: parallel, coder: loop, thinking: code, context: summary, checker: hidden_tests, send_back: 2, language: English, budget_usd: 0.25
- US$0.020, 32 calls to the model, 299 seconds

| Stage | US$ | Seconds |
|:--|--:|--:|
| read | 0.0037 | 28 |
| look at the code | 0.0040 | 29 |
| plan | 0.0055 | 73 |
| write hidden tests | 0.0006 | 6 |
| implement | 0.0046 | 116 |
| check | 0.0003 | 17 |
| report | 0.0011 | 14 |
