# Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning

[Paper](https://arxiv.org/abs/2503.09516) (2025-03-12) · [Code linked in the paper](https://github.com/PeterGriffinJin/Search-R1) (licence: Apache-2.0) · [Our code](code/)

**Outcome-reward RL over interleaved search and answer was trainable with retrieved tokens masked, but in our tiny synthetic test it did not beat the equal-budget fixed-RAG baseline by more than seed noise, so the paper's advantage is not reproduced here and the comparison is inconclusive.**

> **Note by the authors of this repository, after reading the report.** We first called this comparison fair, and two blind readers did not. Nothing in the question says if it needs one or two searches, so both sides stay near 50% by design. The result says nothing about the paper. [Experiment 27](../../experiments/agent.md#experiment-27-new-papers-and-one-agent-against-the-team).

## Key points of the paper

- Search-R1 lets the LLM learn to generate search queries autonomously during step-by-step reasoning with real-time retrieval. ("where the LLM learns to autonomously generate (multiple) search queries during step-by-step reasoning with real-time retrieval")
- Search-R1 improves over RAG baselines by 24% for Qwen2.5-7B and 20% for Qwen2.5-3B. ("Search-R1 improves performance by 24% (Qwen2.5-7B) and 20% (Qwen2.5-3B) over various RAG baselines under the same setting")
- Retrieved token masking is applied to keep RL training stable. ("leveraging retrieved token masking for stable RL training and a simple outcome-based reward function")
- The search engine is modeled as part of the environment, allowing trajectories that interleave generation and retrieval. ("We model the search engine as part of the environment, enabling sampled trajectory sequences that interleave LLM token generation")
- Special tokens structure the interaction: search queries, retrieved information, reasoning, and answers each have their own delimiters. ("invoking search calls when explicitly triggered by &lt;search> and &lt;/search> tokens")
- The reward function uses only final-outcome correctness, e.g. exact string matching. ("we adopt a rule-based reward system that consists solely of final outcome rewards, which assess the correctness")
- Masking retrieved tokens yields consistently better performance than training without masking. ("The LLM trained with retrieved token loss masking achieves consistently better performance")
- GRPO converges faster than PPO but PPO is more stable, with similar final rewards. ("GRPO converges faster than PPO across all cases")
- PPO remains stable where GRPO shows reward collapse after many steps. ("GRPO leads to reward collapse after training for many steps, whereas PPO remains stable")
- Instruction-tuned models converge faster but reach similar final performance to base models. ("instruction-tuned models converge faster and start from a higher initial performance compared to base models")

## The public code


The authors' repository PeterGriffinJin/Search-R1 is a fork of verl containing the Search-R1 rollout loop (search_r1/llm_agent/generation.py), retrieval servers (search_r1/search), and verl trainer/actor modifications for retrieved-token masking (info_mask / loss_mask), PPO/GRPO losses and EM-only rewards. It implements Algorithm 1 in LLMGenerationManager.run_llm_loop with a post-loop generation where search is disabled, and it differs from the paper in the invalid-action text, observation formatting, truncation behaviour and the specific KL variant. 

- **Prompt template with &lt;search>/&lt;information>/&lt;answer> tags:** `scripts/data_process/qa_search_train_merge.py`. Templates are baked into the training parquet prompt strings at data preparation time; rl_dataset.py only applies the tokenizer chat template and left-pads/truncates to max_prompt_length.
- **Rollout loop (Algorithm 1): generate until &lt;/search> or &lt;/answer>, parse query, retrieve, append &lt;information>:** `search_r1/llm_agent/generation.py`. run_llm_loop iterates max_turns; _postprocess_responses cuts each generation at the first '&lt;/search>' plus tag or '&lt;/answer>' plus tag; postprocess_predictions regex-matches <(search|answer)>(.*?)&lt;/...>; execute_predictions calls batch_search (HTTP POST to retriever with topk, return_scores) and appends '\n\n&lt;information>…&lt;/information>\n\n' or marks done.
- **Interleaving retrieved tokens with policy tokens:** `search_r1/llm_agent/generation.py`. _info_masked_concatenate_with_padding and _update_right_side build two parallel response tensors: the real tokens and one where the information block is replaced by pad ids; _compose_final_output exports info_mask from the masked copy alongside attention_mask.
- **Retrieved-token loss masking in policy loss and KL:** `verl/trainer/ppo/ray_trainer.py`. _create_loss_mask sets loss_mask = info_mask[:, -response_length:]; apply_kl_penalty masks kld with info_mask; dp_actor.update_policy replaces response_mask with loss_mask when state_masking is on and passes it as eos_mask to compute_policy_loss and to masked_mean(kld).
- **PPO objective with GAE advantages and a value function:** `verl/trainer/ppo/core_algos.py`. compute_gae_advantage_return (gamma, lam, masked_whiten) and compute_policy_loss compute min of ratio*A and clipped ratio*A, averaged over the mask via verl_F.masked_mean; compute_value_loss trains the clipped value head.
- **GRPO group-relative advantages:** `verl/trainer/ppo/core_algos.py`. compute_grpo_outcome_advantage sums token rewards per sequence, groups by the 'uid'/index, normalises by group mean and std, and tiles the scalar over the response; the prompt batch is repeated n_agent times before the rollout in fit().
- **KL regularisation to reference policy:** `verl/trainer/ppo/ray_trainer.py`. If use_kl_loss is false, apply_kl_penalty subtracts beta*kld (masked) from token_level_scores with an adaptive/fixed controller; otherwise dp_actor adds kl_loss_coef * masked_mean(kld, loss_mask) using kl_loss_type (low_var_kl, kl, abs, mse).
- **Rule-based EM reward on &lt;answer>:** `verl/utils/reward_score/qa_em.py`. extract_solution regexes &lt;answer>(.*?)&lt;/answer>, em_check normalises (lowercase, strip articles/punctuation) and compares to ground_truth['target'] returning 1 or format_score; RewardManager in main_ppo.py writes the score at the last response token.

- Difference: Invalid action handling: the paper says the model gets 'My action is not correct. Let me rethink.'; the code appends a long corrective instruction naming both tag pairs and says the penalty-based instruction is deliberately not shown to the LLM.
- Difference: Observation format is unspecified in the paper: passages are rendered as 'Doc {i}(Title: {title}) {text}' separated by newlines and wrapped in newline-padded &lt;information> tags.
- Difference: A final extra generation is always made after max_turns with do_search=False, so a search emitted at the last turn yields an empty observation rather than a retrieval or a penalty.
- Difference: Truncation: observations are hard-cut to max_obs_length tokens and the rolling context to max_prompt_length from the left, silently dropping earlier turns; the paper does not describe this.
- Difference: Answer extraction requires at least one match and takes the last of several; with zero matches the score is 0, whereas the paper only says the answer is taken from between the tags.
- Difference: KL is implemented in two interchangeable ways (reward-side kl controller or actor-side kl_loss with selectable low_var_kl/kl/abs/mse), a detail absent from the paper.
- Difference: Multi-GPU padding: active sub-batches are padded with a duplicated first sequence to a multiple of num_gpus and trimmed after generation.
- Difference: GRPO group identity is the dataset 'index' (the uuid assignment is commented out) and group size is realised by batch.repeat(n_agent) before rollout.
- Difference: Entropy loss is normalised by the same masked mean as the policy loss, so it is also masked by loss_mask and not by total response tokens.

## What the agent learned

- Masking retrieved tokens from the policy loss is what makes RL over interleaved external-context trajectories trainable.
- A purely outcome-based exact-match reward can in principle train multi-turn search behaviour without process rewards.
- Modeling the retriever as part of the environment lets standard PPO/GRPO apply to tool-using LLMs.
- Retrieval top-k and GRPO group size act as RL hyperparameters that trade recall, noise, speed and stability.

## What it implemented

- make_split, retriever, run_rollout, extract_answer and masked_pg_loss following the contract.
- An interleaved-search arm and a fixed-RAG arm with identical budget, retriever, reward, optimiser and seeds.
- A tiny GRU policy trained with masked PPO and group-relative advantages, with three learning rates per arm chosen on validation.

## How

- Rollouts are at most four action turns in interleaved mode and two fixed upfront retrievals in rag mode.
- Reward is rule-based exact match on the final digit.
- Each arm selects its learning rate by validation exact-match and is then evaluated once on test.

## Results

- Method test exact-match was 0.45, baseline test exact-match was 0.507.
- Validation exact-match was 0.463 for the method and 0.493 for the baseline.
- The method did not beat the baseline and the gap is within seed variation.

| Result | Mean | Seeds 0, 1, 2 | What it means |
|:--|--:|:--|:--|
| method_val_em | 0.463 | 0.43, 0.43, 0.53 | Validation exact-match that selected the method's learning rate; higher is better. |
| method_test_em | 0.45 | 0.45, 0.47, 0.43 | Test exact-match accuracy of the interleaved-search arm using its best-on-validation learning rate; higher is better. |
| baseline_val_em | 0.493 | 0.48, 0.51, 0.49 | Validation exact-match that selected the baseline's learning rate; higher is better. |
| baseline_test_em | 0.507 | 0.48, 0.55, 0.49 | Test exact-match accuracy of the RAG arm using its best-on-validation learning rate; higher is better. |

## What this does not say

- Do not conclude that the paper's claim is false: the experiment is tiny and synthetic and can neither confirm nor reject the published numbers.
- The synthetic task has a ceiling near half for any lookup-blind policy, so both arms sit near the same ceiling and the comparison is inconclusive.
- Most accuracy came from the shared warm start; the RL phase adds few points and the ranking is noise.
- The warm start taught the SEARCH token, which the baseline cannot use, so the two arms were not fully fair.
- Scoring used the rollout answer when no ANSWER token existed, which differs from the stated exact-match rule.
- The fairness record does not exactly match the runtime batch and retrieval settings.
- Simplified: No real LLM: a tiny GRU policy over a 40-token output vocabulary with larger item-ID input tokens replaces Qwen2.5-3B/7B.
- Simplified: No Wikipedia or E5: a deterministic dictionary retriever over two-level synthetic chains replaces the 2018 Wikipedia dump and top-k passages.
- Simplified: Queries are a single learned SEARCH action token; the retriever keys on the current context instead of free-text query generation.
- Simplified: Rollouts are at most 4 action turns and about 15 tokens, and training is 300 examples instead of 500 PPO steps on 512-batch QA data.
- Simplified: The metric is exact-match on a digit over synthetic chains, not EM over seven QA datasets.

## Checks

- 29 of 30 hidden tests pass. A judge that did not see the code decided that 1 of the tests did not follow the contract.
- Fairness of the plan, checked before the code: it passes the 6 questions.
- Review of the comparison: 4 serious problems left, 7 found earlier and sent back.
- 10 claims about the paper and 6 about its code have an exact quote, checked by code.
- The numbers come from running the final files again in a new container, not from the model.

## Setup and cost

- task: paper, model: deepseek, search: parallel, coder: loop, thinking: code, context: summary, checker: hidden_tests, send_back: 2, language: English, budget_usd: 0.25
- US$0.050, 100 calls to the model, 1340 seconds

| Stage | US$ | Seconds |
|:--|--:|--:|
| read | 0.0019 | 0 |
| look at the code | 0.0037 | 0 |
| plan | 0.0114 | 0 |
| write hidden tests | 0.0012 | 11 |
| implement | 0.0297 | 804 |
| check | 0.0017 | 304 |
| report | 0.0006 | 6 |
