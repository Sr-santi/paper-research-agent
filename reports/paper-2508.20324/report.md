# Can Compact Language Models Search Like Agents? Distillation-Guided Policy Optimization for Preserving Agentic RAG Capabilities

[Paper](https://arxiv.org/abs/2508.20324) (2025-08-27) · [Code that the paper does not link](https://github.com/sohmxdd/DGPO) (licence: unknown) · [Our code](code/)

**In this tiny synthetic comparison, RL with the selective teacher-KL reward did not beat plain binary-reward RL from the same distilled start, with a gap smaller than seed-to-seed noise.**

## Key points of the paper

- Compact model agents can reach teacher-level agentic RAG performance when started from KD and guided selectively during RL. ("DGPO enables compact models to achieve sophisticated agentic search behaviors, even outperforming the larger teacher model in some cases.")
- RL on compact models fails due to sparse rewards from weak student outputs. ("The compact models exhibit poor initial performance, resulting in sparse rewards and unstable training.")

## The public code

The paper does not link this repository, so other people may have written it.


The only implementation is the independent repository sohmxdd/DGPO, which the paper does not link, so the authors are not confirmed; it contains a README, two Jupyter notebooks (a clean reference and a hardened executed version), packaging files and no LICENSE file. The notebooks implement retrieval, the agentic rollout loop, masked cold-start distillation and a GRPOTrainer selective teacher-KL reward, but not the PPO/critic/GAE objective, RL-stage token masking, the threshold-triggered stage switch, or the ARCap evaluations.

- **Formalise agentic RAG as sequential decision making with Think/Search/Answer and &lt;information> insertion:** `dgpo.ipynb`. SYSTEM_PROMPT and INSTRUCTION_TEMPLATE define the XML tags; run_agentic_rollout iterates up to MAX_TURNS=4, generating with a StoppingCriteriaList built from StopOnStrings over '&lt;/search>' and '&lt;/answer>', and appends an '&lt;information>{info}&lt;/information>' block after each parsed search query
- **Retriever R with top-k = 3 documents:** `dgpo.ipynb`. SentenceTransformer all-MiniLM-L6-v2 embeddings (normalised) indexed with faiss.IndexFlatIP; retrieve(query, k=3) returns newline-joined 'Doc j: text' lines, called as retrieve(search_query, k=3)
- **Stage 1: keep only correct teacher trajectories (TGOs):** `dgpo.ipynb`. Loops over 250 HotpotQA training questions, runs the teacher rollout, and appends the trace to teacher_traces only when exact_match(pred, gold) is true; prints how many of 250 were kept
- **Stage 1 loss: hard-label CE plus lambda times forward KL against the frozen teacher, with masking:** `dgpo.ipynb`. build_loss_mask marks token positions whose offset_mapping lies inside a recorded generation char-span; then ce and kl are each summed over shift_mask and divided by shift_mask.sum(); loss = ce + LAMBDA_KL * kl with LAMBDA_KL=1.0, AdamW lr=1e-4, kl via F.kl_div(s_logp, t_logp, log_target=True)
- **Stage 2: selective reward 1.0 on exact match else -beta * KL(student || teacher):** `dgpo.ipynb`. dgpo_reward regex-parses &lt;answer>...&lt;/answer>; on match appends 1.0, otherwise recomputes student/teacher logits on the completion slice logits[0, prompt_len-1:-1] and appends float(-BETA * kl.item()) with BETA=0.001 and reduction='batchmean'
- **RL optimisation of the distilled student instead of PPO:** `dgpo.ipynb`. trl GRPOTrainer(model=student, args=GRPOConfig(per_device_train_batch_size=4, num_generations=4, max_completion_length=256, num_train_epochs=1, learning_rate=1e-6), train_dataset=rl_dataset, reward_funcs=dgpo_reward).train()
- **Ablation: plain binary reward without teacher guidance to show collapse:** `dgpo.ipynb`. plain_em_reward returns 1.0/0.0 only, and a freshly loaded undistilled student wrapped in the same LORA_CONFIG is trained with the same GRPOConfig before evaluating EM
- **Hardened end-to-end variant with toy mode, fault isolation, format nudges and reward diagnostics:** `dgpo_practicefinal.ipynb`. Adds TOY_MODE/N_EXAMPLES/N_TRAIN/N_EVAL/KD_EPOCHS/RL_BATCH_SIZE switches, safe_generate with OOM retry at halved max_new_tokens, try/except per example, NaN/Inf loss skipping, grad-norm clipping of 1.0, a FORMAT_NUDGE reminder when no tag is emitted, a one-shot FORMAT_EXAMPLE inside the instruction, and _reward_stats composition printing

- Difference: Paper specifies PPO with a clipped surrogate, GAE and a learned value function (critic lr 1e-5); the code uses TRL GRPOTrainer group-relative optimisation with no critic, no value head and no GAE.
- Difference: The token mask indicator(y_t)=0 for retrieved &lt;information> tokens is not applied in the RL stage: dgpo_reward takes KL over all completion logits (logits[0, prompt_len-1:-1]) with reduction='batchmean'; only Phase-1 KD masks anything, and it does so from generation character spans rather than by parsing &lt;information> tags.
- Difference: The staged switch after a detected performance threshold is absent; the notebooks run KD then RL back-to-back with no threshold check or curriculum.
- Difference: KL direction differs: F.kl_div(student_logprobs, teacher_logprobs, log_target=True) computes D_KL(student||teacher) in both phases, whereas the paper's distillation term writes D_KL[pi_g || pi_theta]; averaging also differs (mean over masked tokens vs batchmean).
- Difference: Hyperparameters differ: KD epochs 3 instead of 5, one example per step instead of batch 64, LoRA r=16/alpha=32 on q,k,v,o instead of full finetuning, RL max_completion_length=256 instead of max response 500, per_device_train_batch_size=4 with num_generations=4 instead of batch 512, 1 epoch instead of 1000 steps.
- Difference: No tool environment in the RL stage: GRPOTrainer generates completions from the chat prompt with no search loop, so '&lt;information>' never appears in RL rollouts and the search engine R is absent from the RL objective.
- Difference: Retriever is all-MiniLM-L6-v2 over a HotpotQA-derived FAISS index of a few hundred passages, not E5 over 2018 Wikipedia; training uses HotpotQA only (no NQ) and only about 20 HotpotQA items are evaluated.
- Difference: None of the ARCap diagnostics (forcing an immediate &lt;answer> from ground-truth contexts, first-query Hit ratio, extra think block, multi-step hit ratio and average search steps) are implemented; the only metric is a normalised containment-style exact_match.
- Difference: The paper's max prompt length 4096 appears only as tokenizer truncation guardrails (max_length=4096, MAX_CONTEXT_CHARS=6000), not as a training hyperparameter.
- Difference: The code adds behaviours the paper does not describe: a one-shot worked example in the instruction, up to two FORMAT_NUDGE reminders on non-compliant turns, truncation of older &lt;information> blocks, OOM retry at half the token budget, and -0.1 fallback rewards with _reward_stats diagnostics.

## What the agent learned

- A passive KL regularizer can become an active corrective signal if KL is applied only to failed attempts, keeping exploration on correct rollouts while preventing collapse on incorrect ones.
- Cold-start distillation from the full soft teacher distribution is much stronger than hard-label SFT and is what makes later RL stable for tiny models.
- Masking gradients on environment-inserted tokens stops the model from learning to generate retrieved content.
- Per-capability evaluation (source referencing, query rewriting, thinking) exposes trade-offs that final-answer accuracy hides.

## What it implemented

- teacher_distribution and sample_action: a fixed synthetic softmax teacher and a softmax sampler over 4 actions.
- distill_step: KD update combining CE on the hard action and KL from teacher to student in logit space.
- selective_reward: 1.0 on the gold action, else -beta * KL(teacher || student).
- binary_reward: 1.0 on the gold action, else 0.0.
- A single-step synthetic 4-action experiment with a 4x4 numpy linear policy, shared KD start, shared state pools, and a shared 3-point learning-rate grid.

## How

- All five functions follow the contract exactly, with ValueError checks on shapes and finiteness.
- The teacher is fixed by seed 0 and defines gold actions as its argmax.
- The 15 KD trajectories are the first training states where the sampled teacher action equals the gold action.
- KD is computed once per learning rate and reused by both sides, so the warm start is shared by construction.
- RL runs REINFORCE-style, one state per step, for a fixed number of steps; each side picks its best learning rate on validation and is scored once on test.
- The metric is the fraction of states where the greedy policy action equals the gold action.

## Results

- Method test success is 0.871 and validation success is 0.884.
- Baseline test success is 0.872 and validation success is 0.883.
- Stopping after distillation alone gives test success 0.738.
- Both sides improve over the distilled start, but the method does not beat the baseline; the gap is within seed-to-seed variation.

| Result | Mean | Seeds 0, 1, 2 | What it means |
|:--|--:|:--|:--|
| method_val_success | 0.884 | 0.877, 0.887, 0.89 | method's success fraction on validation states; higher is better |
| method_test_success | 0.871 | 0.853, 0.893, 0.867 | fraction of test states where the method's greedy action equals the gold action; higher is better |
| kd_only_test_success | 0.738 | 0.687, 0.8, 0.727 | shared distilled policy before RL, test success fraction; diagnostic, higher is better |
| baseline_val_success | 0.883 | 0.877, 0.88, 0.893 | baseline's success fraction on validation states; higher is better |
| baseline_test_success | 0.872 | 0.85, 0.893, 0.873 | same for the baseline; higher is better |

## What this does not say

- Do not conclude the method fails: the experiment is tiny, synthetic and far from the paper, so it neither confirms nor rejects the paper's numbers.
- Do not conclude the method helps: the difference is as small as changes between seeds and may be random.
- With the contract's beta the teacher term is almost negligible next to the 1.0 reward, so this was barely a test of selective guidance.
- The KD subset was filtered to teacher-correct trajectories, which inflates the shared start; 0.738 is not a typical distillation result.
- The two sides share the KD trajectories and states, but the fairness check flags that teacher-correct trajectories enter only through KD; the comparison is not clean evidence on selective guidance.
- The learning rate grid is joint for KD and RL, so the KD rate was never validated separately.
- The contract's illustrative example for teacher_distribution disagrees with its own formula; the formula was followed.
- Full PPO/GRPO, token masking, real retrieval, ARCap diagnostics, and LLM students or teachers are not represented here.
- Simplified: Prompt/instruction template with think/search/answer XML tags is omitted because the toy task is numeric (no text prompt)
- Simplified: Toy 4-dim single-step decision instead of multi-turn text QA with a real search engine
- Simplified: Tiny numpy linear policy instead of an LLM with LoRA
- Simplified: REINFORCE with selective reward instead of full PPO/GRPO with clipping and GAE
- Simplified: Teacher is a fixed synthetic softmax policy, not an LLM
- Simplified: No token masking of retrieved content
- Simplified: Same LR grid is used for KD and RL updates; small model and 40s budget

## Checks

- 21 of 21 hidden tests pass.
- Fairness of the plan, checked before the code: 1 of 6 questions still fail.
- Review of the comparison: 0 serious problems left, 5 found earlier and sent back.
- 2 claims about the paper and 6 about its code have an exact quote, checked by code.
- The numbers come from running the final files again in a new container, not from the model.

## Setup and cost

- task: paper, model: deepseek, search: parallel, coder: loop, thinking: code, context: summary, checker: hidden_tests, send_back: 2, language: English, budget_usd: 0.25
- US$0.030, 51 calls to the model, 137 seconds

| Stage | US$ | Seconds |
|:--|--:|--:|
| read | 0.0025 | 0 |
| look at the code | 0.0083 | 0 |
| plan | 0.0080 | 0 |
| write hidden tests | 0.0008 | 8 |
| implement | 0.0083 | 96 |
| check | 0.0009 | 18 |
| report | 0.0010 | 10 |
