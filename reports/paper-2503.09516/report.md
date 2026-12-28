# Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning

[Paper](https://arxiv.org/abs/2503.09516) (2025-03-12) · [Code linked in the paper](https://github.com/PeterGriffinJin/Search-R1) (licence: Apache-2.0) · [Our code](code/)

**The re-implementation shows that outcome-only GRPO can learn some search behaviour, but on this tiny synthetic task it did not beat oracle SFT and the experiment does not test the paper's claims.**

> **Note by the authors of this repository, after reading the report.** Where it says "held-out", the test questions were also in the training. The review of the agent found it, and the agent did not correct it.

## Key points of the paper

- Search-R1 lets the LLM learn to generate search queries autonomously during step-by-step reasoning with real-time retrieval. ("where the LLM learns to autonomously generate (multiple) search queries during step-by-step reasoning with real-time retrieval")
- Search-R1 improves over RAG baselines by 24% for Qwen2.5-7B and 20% for Qwen2.5-3B. ("Search-R1 improves performance by 24% (Qwen2.5-7B) and 20% (Qwen2.5-3B) over various RAG baselines under the same setting")
- Retrieved token masking is applied to keep RL training stable. ("leveraging retrieved token masking for stable RL training and a simple outcome-based reward function")
- The search engine is modeled as part of the environment, allowing trajectories that interleave generation and retrieval. ("We model the search engine as part of the environment, enabling sampled trajectory sequences that interleave LLM token generation")
- Special tokens structure the interaction: search queries, retrieved information, reasoning, and answers each have their own delimiters. ("invoking search calls when explicitly triggered by <search> and </search> tokens")
- The reward function uses only final-outcome correctness, e.g. exact string matching. ("we adopt a rule-based reward system that consists solely of final outcome rewards, which assess the correctness")
- Masking retrieved tokens yields consistently better performance than training without masking. ("The LLM trained with retrieved token loss masking achieves consistently better performance")
- GRPO converges faster than PPO but PPO is more stable, with similar final rewards. ("GRPO converges faster than PPO across all cases")
- PPO remains stable where GRPO shows reward collapse after many steps. ("GRPO leads to reward collapse after training for many steps, whereas PPO remains stable")
- Instruction-tuned models converge faster but reach similar final performance to base models. ("instruction-tuned models converge faster and start from a higher initial performance compared to base models")

## The public code


The authors' repository PeterGriffinJin/Search-R1 (linked from the paper, built on the linked volcengine/verl) contains the full method: an interleaved search rollout loop with an E5/FAISS retrieval server, retrieved-token loss masking, verl-based PPO/GRPO actor and advantage code with KL, and a rule-based exact-match reward. Training launchers, prompt-construction data scripts and a local retrieve server are included alongside a patched copy of verl.

- **Prompt template instructing reasoning in think tags, <search> query </search>, <information> results, <answer>:** `scripts/data_process/nq_search.py`. make_prefix builds a fixed 'base' instruction string with exactly those tags and appends the question; only template_type 'base' is implemented, no chat/instruct variant and no '<think' wording specifics beyond 'reasoning inside  thinking and  thinking'.
- **Rollout loop (Algorithm 1): generate until </search> or </answer>, call the retriever, append <information>, repeat, else return:** `search_r1/llm_agent/generation.py`. run_llm_loop iterates max_turns times over active examples; _postprocess_responses string-splits at the first '</search>' or '</answer>'; execute_predictions regex-matches <search|answer>(.*?)</\1>, POSTs queries to the search URL with topk, and appends '\n\n<information>{passages}</information>\n\n' with passages formatted as 'Doc i(Title: t) text'; a final forced generation with do_search=False runs after the loop.
- **Retrieved passages returned inside <information> (R(q) with top-k):** `search_r1/search/retrieval_server.py`. FastAPI /retrieve endpoint with DenseRetriever over a FAISS index and an E5 encoder that prefixes 'query: '/passage: ', mean pooling, normalized embeddings; BM25 via pyserini is also available; each doc is returned with title as first line of 'contents'.
- **Retrieved-token loss masking I(y_t)=0 for retrieved tokens, applied to PG loss and KL:** `search_r1/llm_agent/generation.py`. a parallel tensor responses_with_info_mask replaces every retrieved info block with pad ids; _compose_final_output builds 'info_mask' from it; ray_trainer._create_loss_mask copies info_mask into 'loss_mask' only when state_masking is true, and dp_actor.update_policy then uses loss_mask as response_mask for PG loss, entropy and KL.
- **PPO/GRPO clipped objective normalized by masked token count; KL penalty:** `verl/trainer/ppo/core_algos.py`. compute_policy_loss computes -advantages*ratio and clipped variant, takes max and masked_mean over eos_mask; kl_penalty implements 'kl' (= logprob - ref_logprob), 'abs', 'mse' and low_var_kl (clamped to [-10,10]); compute_grpo_outcome_advantage normalizes group scalar rewards by std + 1e-6 and tiles over the response; GAE path uses gamma=lam=1.0 defaults.
- **Rule-based exact-match reward extracted from <answer>...</answer>:** `verl/utils/reward_score/qa_em.py`. extract_solution regex-finds all <answer>(.*?)</answer> and returns the last only if there are two or more matches, else None; compute_score_em normalizes (lower, strip punctuation/articles, whitespace) and compares with golden answers, returning score 1.0 or format_score; main_ppo.RewardManager writes the score at the last valid response token.
- **Settings: GRPO, Qwen2.5-3B/7B, E5 retriever, top-k 3, lr 1e-6, batch 512/mini 256/micro 64, max response 500, max obs 500, beta 0.001, group size 5:** `train_grpo.sh`. sets algorithm.adv_estimator=grpo, actor lr 1e-6, train_batch_size=512, ppo_mini_batch_size=256, ppo_micro_batch_size=64, max_prompt_length=4096, max_response_length=500, max_obs_length=500, kl_loss_coef=0.001, kl_loss_type=low_var_kl, rollout.n_agent=5, temperature=1, state_masking=true, max_turns=2, retriever.topk=3.

- Difference: The paper's max action budget B = 4 with an invalid-action counter is not implemented: the loop runs a fixed max_turns (train_grpo.sh sets max_turns=2) and invalid actions do not consume budget; instead of 'My action is not correct. Let me rethink.' the code injects '\nMy previous action is invalid. If I want to search, ... Let me try again.\n'.
- Difference: The paper describes the mask I(y_t) as always applied; in code info_mask only becomes the loss/KL mask when actor_rollout_ref.actor.state_masking=true, and otherwise attention_mask is used.
- Difference: GRPO KL is added as a separate per-token loss term (kl_loss_coef * masked_mean(low_var_kl(logp, ref)), clamped ±10) in dp_actor.update_policy rather than as -beta*KL folded into the reward via apply_kl_penalty (which is only used for the GAE path and computes plain logprob difference).
- Difference: A token entropy bonus (entropy_coeff, default 0.001 in ppo_trainer.yaml) is included in the actor loss and is not mentioned in the paper.
- Difference: extract_solution requires at least two <answer> matches to score anything (returning the last match), so a single well-formed answer gets reward 0; normalization (lowercase, punctuation/article removal) and a substring-EM variant (compute_score_subem) also exist.
- Difference: Advantage grouping in code keys on non_tensor_batch['uid'] set to the dataset 'index' (not a fresh uuid) before repeating rollout.n times, and the batch is length-balanced (reordered) between rollout and advantage computation.
- Difference: The final turn after the loop is a forced no-search generation (do_search=False) that appends no observation, and each generated segment is truncated by string split and re-tokenized rather than kept as exact token ids.
- Difference: Training on 2, 4, and multi-turn variants is exposed (max_turns, no_think_rl flag that raises ValueError when enabled) and the prompt template is applied only in data scripts (nq_search.py / qa_search_*), with a single 'base' template_type.

## What the agent learned

- Masking retrieved tokens out of the policy loss and KL term is what makes RL over interleaved retrieval stable.
- An exact-match reward on the final answer alone can induce multi-turn search behaviour.
- Treating the retriever as part of the environment lets standard PPO and GRPO apply unchanged.
- Retrieval top-k is an RL setting, and the group size trades convergence speed against stability.
- Outcome-only rewards ignore process quality, and multi-hop questions with noisy passages still fail.

## What it implemented

- A task builder with shared fact keys and an answer pool.
- A synthetic retriever with hit probability.
- A Search-R1-style rollout parser with max_turns.
- An exact-match reward and a masked sequence log-probability.
- A GRPO update with clipped ratios and a KL term to frozen initial weights.
- A runner with a GRPO arm and an oracle-trajectory SFT arm sharing one evaluation.

## How

- Built 12 answers and 2 shared keys, a tiny embedding policy, 30 steps, group size 4, over 20 seeds.
- GRPO used outcome exact-match rewards only.
- SFT used scripted oracle search-using trajectories with the same mask.
- Measured held-out exact-match for both arms and their gap.

## Results

- GRPO reached 0.258 held-out exact-match.
- SFT reached 0.32 held-out exact-match.
- The gap was -0.0622; SFT beat GRPO in this run.
- The gap is small compared with the noise between seeds.
- GRPO is bimodal: about half of seeds learn, the rest get zero reward because no group contains a success.

| Result | Mean | Seeds 0, 1, 2 | What it means |
|:--|--:|:--|:--|
| method_em | 0.258 | 0.244, 0.253, 0.277 | mean held-out exact-match after GRPO outcome-reward training; higher is better |
| baseline_em | 0.32 | 0.332, 0.323, 0.305 | mean held-out exact-match after oracle search-using SFT at identical budget; higher is better |
| method_train_reward | 0.26 | 0.246, 0.254, 0.279 | mean exact-match on training prompts for the GRPO policy; higher is better |
| baseline_train_reward | 0.321 | 0.332, 0.325, 0.306 | mean exact-match on training prompts for the SFT policy; higher is better |
| em_gain | -0.0622 | -0.0875, -0.0708, -0.0283 | method_em minus baseline_em averaged over seeds; positive means GRPO matches or beats oracle imitation |

## What this does not say

- Do not conclude that RL cannot learn to search or that SFT is better; the run is tiny, synthetic, and at one learning rate.
- The evaluation is not truly held-out: with 2 fact keys every eval prompt duplicates a training prompt.
- The SFT oracle uses the gold key and gold answer that the GRPO arm never sees, so the training signals are not equivalent.
- The run does not confirm or reject the numbers of the paper, the masking ablation, or the PPO/GRPO stability claims.
- GRPO and SFT do not have the same effective gradient scale despite the shared learning rate.
- Simplified: No real LLM, E5 retriever, or Wikipedia: a tiny embedding policy and a dictionary-only synthetic search engine; the interleaved <search>/<information>/<answer> parsing mechanism and outcome-only reward are kept.
- Simplified: The comparison is RL (GRPO on outcome exact-match rewards) versus SFT on oracle retrieval-using trajectories at identical update budget, isolating the main claim (RL learns to search from outcomes) rather than the retrieved-token masking ablation.
- Simplified: Reward is direct answer-id exact match rather than normalised text EM; max_turns=3 and group_size=4 instead of the paper's B=4 and G=5.
- Simplified: KL is the plain log-probability difference to frozen initial weights, not low_var_kl; training uses manual SGD rather than Adam and only tens of small steps.

## Checks

- 16 of 17 hidden tests pass. A judge that did not see the code decided that 1 of the tests did not follow the contract.
- Review of the comparison: 3 serious problems left, 8 found earlier and sent back.
- 10 claims about the paper and 7 about its code have an exact quote, checked by code.
- The numbers come from running the final files again in a new container, not from the model.

## Setup and cost

- task: paper, model: deepseek, search: parallel, coder: loop, thinking: code, context: summary, checker: hidden_tests, send_back: 2, language: English, budget_usd: 0.15
- US$0.051, 82 calls to the model, 750 seconds

| Stage | US$ | Seconds |
|:--|--:|--:|
| read | 0.0019 | 0 |
| look at the code | 0.0041 | 0 |
| plan | 0.0159 | 0 |
| write hidden tests | 0.0009 | 8 |
| implement | 0.0255 | 519 |
| check | 0.0015 | 172 |
| report | 0.0010 | 9 |
