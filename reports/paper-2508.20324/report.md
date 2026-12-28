# Can Compact Language Models Search Like Agents? Distillation-Guided Policy Optimization for Preserving Agentic RAG Capabilities

[Paper](https://arxiv.org/abs/2508.20324) (2025-08-27) · [Code that the paper does not link](https://github.com/sohmxdd/DGPO) (licence: unknown) · [Our code](code/)

**The selective teacher-KL reward keeps the policy closer to the teacher and preserves search, but in this tiny synthetic test it did not clearly beat the plain binary-reward baseline on exact match.**

## Key points of the paper

- Compact model agents can reach teacher-level agentic RAG performance when started from KD and guided selectively during RL. ("DGPO enables compact models to achieve sophisticated agentic search behaviors, even outperforming the larger teacher model in some cases.")
- RL on compact models fails due to sparse rewards from weak student outputs. ("The compact models exhibit poor initial performance, resulting in sparse rewards and unstable training.")

## The public code

The paper does not link this repository, so other people may have written it.


The only repository mentioning arXiv:2508.20324 is sohmxdd/DGPO, which contains a README plus two Jupyter notebooks (dgpo.ipynb and a hardened dgpo_practicefinal.ipynb) implementing HotpotQA retrieval, an agentic Think/Search/Answer rollout loop, masked cross-entropy+KL cold-start distillation and a TRL GRPO trainer with a selective KL-to-teacher reward. Because the paper provides no links, the authors are not confirmed; the code is a third-party reimplementation and deviates from the paper by using GRPO instead of PPO with GAE, no value function, no ARCap/7-benchmark evaluation and far smaller data and batch sizes.

- **Formalize agentic RAG as sequential decision making with Think/Search/Answer and <information> observations:** `dgpo.ipynb`. SYSTEM_PROMPT + INSTRUCTION_TEMPLATE with  thinking/<search>/<information>/<answer> delimiters; run_agentic_rollout loops up to MAX_TURNS=4 greedy turns, stops on </search> or </answer> via StopOnStrings, regex-extracts the search query, calls retrieve(query, k=3) and appends an <information> block
- **Retriever R over a corpus, top-k documents:** `dgpo.ipynb`. Flattens HotpotQA 'context' passages into corpus_docs, encodes with all-MiniLM-L6-v2 (normalized), builds faiss.IndexFlatIP, retrieve() returns top-3 docs formatted as 'Doc N: ...'
- **Stage 1: filter teacher trajectories to correct ones (TGOs):** `dgpo.ipynb`. Runs the teacher (Qwen2.5-3B-Instruct, 4-bit) with do_sample=False over 250 training questions and keeps only traces where exact_match(pred, gold) is true, storing text plus gen_spans character offsets
- **Stage 1: L_distill = masked CE + lambda * KL(teacher||student):** `dgpo.ipynb`. build_loss_mask marks tokens whose offsets lie inside gen_spans; loss = masked CE normalized by shift_mask.sum() + LAMBDA_KL(1.0) * masked F.kl_div(s_logp, t_logp, log_target=True), AdamW lr 1e-4 on a LoRA adapter
- **Token masking: gradient ignores retrieved <information> tokens:** `dgpo.ipynb`. Mask is derived purely from recorded generation spans, so prompt tokens, injected <information> blocks and separators stay False and drop out of both CE and KL via shift_mask.sum() normalization
- **Stage 2: PPO/RL optimization starting from the distilled student:** `dgpo_practicefinal.ipynb`. Sequentially instantiates TRL GRPOTrainer(model=student, args=GRPOConfig(lr=1e-6, num_generations=4, max_completion_length=256, num_train_epochs=1), reward_funcs=dgpo_reward) on prompts built from train_questions; no threshold check gates the switch
- **Selective KL reward: +1 for exact match, else -beta * KL(student||teacher):** `dgpo.ipynb`. dgpo_reward regexes <answer> from the completion; on EM appends 1.0, otherwise recomputes student and teacher logits over prompt+completion under no_grad and appends -BETA(0.001) * token-level batchmean KL; hardened notebook adds per-sample try/except with a -0.1 fallback and accumulates _reward_stats
- **Ablation: plain RL without distillation/teacher KL:** `dgpo.ipynb`. plain_em_reward returns binary 1.0/0.0 and a fresh LoRA student is trained with the same GRPOConfig to demonstrate collapse
- **Evaluation with exact match:** `dgpo_practicefinal.ipynb`. evaluate() loops held-out questions through run_agentic_rollout and averages normalized EM; the hardened EM drops articles, collapses whitespace and accepts substring containment

- Difference: Phase 2 is GRPO (group-relative, no critic) in the code; the paper specifies PPO with clipped surrogate, GAE and a learned value function.
- Difference: RL hyperparameters do not match: code uses per_device_train_batch_size 4 (2 in toy mode), num_generations 4/2, max_completion_length 256, 1 epoch; paper states batch 512, 1000 steps, max response 500, critic lr 1e-5.
- Difference: No critic model or critic learning rate exists anywhere in the code; no token-level advantage or value loss.
- Difference: The KL penalty is computed as a token-level batchmean KL over the completion span of the student's own output with detached student logits, not the paper's sequence-level D_KL[pi_theta(y|x;R) || pi_g(y|x;R)].
- Difference: RL phase applies no loss masking to <information> tokens; the masking of indicator(y_t)=0 only appears in the distillation loss.
- Difference: There is no detection of a performance threshold that triggers the switch from KD to RL; the RL cell simply runs after the distillation cell.
- Difference: Distillation uses 3 epochs (1 in toy mode) and per-example updates with no batch size 64, whereas the paper states 5 epochs and batch size 64.
- Difference: Retrieval is all-MiniLM-L6-v2 + FAISS over a few hundred HotpotQA distractor passages owned by 40-300 questions, not E5 over 2018 Wikipedia.
- Difference: The prompt is augmented beyond the paper's Table 7: a rewritten system prompt with mandatory-tag wording, an inline one-shot FORMAT_EXAMPLE, FORMAT_NUDGE reminders (up to 2), and truncation of earlier turns.
- Difference: Only HotpotQA is used; no NQ training, no 7-benchmark evaluation, and none of the ARCap diagnostics (source referencing, query rewriting hit ratio, thinking/multi-step search metrics) are implemented.
- Difference: Student/teacher pair and LoRA (r=16, alpha=32 on q,k,v,o) plus 4-bit teacher quantization are implementation choices not in the paper.
- Difference: Exact match definition differs across the two notebooks (alphanumeric-only equality vs. article-stripped exact-or-containment).

## What the agent learned

- Selective teacher-KL guidance only on incorrect rollouts keeps exploration on good attempts and stops collapse on bad ones.
- Distillation on the soft teacher distribution is stronger than hard-label SFT for tiny models.
- Masking gradients on retrieved content tokens stops the model from wasting capacity on generating documents.
- Per-capability evaluation shows trade-offs that final accuracy hides.

## What it implemented

- The five DGPO primitives: clipped-q KL, teacher probabilities, teacher demo tokens and masks, KD loss, selective reward.
- A tiny GRU policy on synthetic two-step agentic QA, with shared distillation cold start for both runs.
- Simplified PPO with a linear value head and two generated tokens per rollout.
- Method reward is the selective KL reward (beta 0.05); baseline reward is binary exact match.
- Held-out exact match, search rate, and teacher KL measured on 128 questions.

## How

- Both runs start with the same masked KD cold start, so only the PPO reward differs.
- Method: correct gives 1.0, incorrect gives minus beta times KL(student||teacher).
- Baseline: 1.0 for exact match, else 0.0.
- PPO uses clipped surrogate, GAE over two steps, and masks the retrieved info token.
- Five independent PPO runs per mode with shared question streams and different sampling seeds.

## Results

- Exact match of the method is 0.599 and of the baseline is 0.583; the method does not clearly beat the baseline.
- The gap is as small as the changes between seeds, and one seed favours the baseline.
- Search rate is higher for the method: 0.618 vs 0.523.
- Teacher KL is lower for the method: 0.792 vs 0.876.

| Result | Mean | Seeds 0, 1, 2 | What it means |
|:--|--:|:--|:--|
| em_method | 0.599 | 0.589, 0.589, 0.62 | held-out exact-match accuracy of the selective-KL (DGPO) run, higher is better |
| search_rate_method | 0.618 | 0.772, 0.445, 0.636 | fraction of held-out rollouts emitting SEARCH under the selective-KL run, higher means search behavior is preserved |
| kl_teacher_method | 0.792 | 0.604, 0.987, 0.784 | mean KL(student\|\|teacher) at generated decision and answer tokens under the final selective-KL policy, lower means closer to teacher |
| em_baseline | 0.583 | 0.561, 0.569, 0.619 | held-out exact-match accuracy of the plain binary-EM run, higher is better |
| search_rate_baseline | 0.523 | 0.544, 0.445, 0.581 | fraction of held-out rollouts emitting SEARCH under the plain binary-EM run, higher means search behavior is preserved |
| kl_teacher_baseline | 0.876 | 0.796, 1, 0.832 | mean KL(student\|\|teacher) at generated decision and answer tokens under the final plain binary-EM policy, lower means closer to teacher |

## What this does not say

- The experiment is tiny and synthetic, so it does not confirm or reject the paper's numbers.
- The retriever was made deliberately noisy, a deviation from the project sketch.
- Stage-1 demos use teacher_demo's layout, but the teacher target follows the retrieved class rather than info_answer.
- At beta 0.05 the selective term changes an incorrect reward only slightly, so the two reward schemes are close.
- The code differs from the paper: GRPO instead of PPO, no critic, different hyperparameters, and no ARCap diagnostics.
- A reader should not conclude that DGPO is proven, or that it is useless; only that this test is inconclusive on accuracy.
- Simplified: Language-model backbone and tokenizer replaced by a tiny GRU over 14 discrete tokens with a fixed two-step action grammar (decision token, optional retrieved info, forced ANSWER marker, answer token).
- Simplified: Retriever/E5/2018 Wikipedia replaced by a deterministic environment: SEARCH injects an info token whose id encodes the gold answer.
- Simplified: Teacher is the fixed hand-specified distribution in teacher_probs and teacher_demo, not a trained LLM teacher; teacher demos are always correct search-then-answer trajectories.
- Simplified: Both method and baseline share the same teacher-distillation cold start (Stage 1), so the experiment isolates the selective teacher-KL reward during PPO (the KD->PPO vs DGPO ablation), not the necessity of cold start itself.
- Simplified: PPO has only two generated tokens per rollout and uses gamma=1, lambda=1 terminal-reward GAE with a linear value head, instead of long multi-turn LLM trajectories and a learned critic over hundreds of tokens.
- Simplified: beta=0.05 instead of 0.001; KL is token-level over the masked generated positions (decision and answer) rather than sequence-level.
- Simplified: No 7-benchmark evaluation and no full ARCap diagnostics; search rate and teacher KL are used as small proxies for the claimed preservation of agentic search behavior.
- Simplified: ANSWER marker is forced scaffolding with mask 0; mask=1 is only on the generated decision and answer tokens, which still preserves the key masking of retrieved INFO tokens (mask 0).

## Checks

- 17 of 19 hidden tests pass. A judge that did not see the code decided that 2 of the tests did not follow the contract.
- Review of the comparison: 0 serious problems left, 3 found earlier and sent back.
- 2 claims about the paper and 6 about its code have an exact quote, checked by code.
- The numbers come from running the final files again in a new container, not from the model.

## Setup and cost

- task: paper, model: deepseek, search: parallel, coder: loop, thinking: code, context: summary, checker: hidden_tests, send_back: 2, language: English, budget_usd: 0.15
- US$0.047, 62 calls to the model, 557 seconds

| Stage | US$ | Seconds |
|:--|--:|--:|
| read | 0.0025 | 0 |
| look at the code | 0.0058 | 0 |
| plan | 0.0084 | 0 |
| write hidden tests | 0.0007 | 6 |
| implement | 0.0279 | 488 |
| check | 0.0012 | 43 |
| report | 0.0006 | 6 |
