# Can Compact Language Models Search Like Agents? Distillation-Guided Policy Optimization for Preserving Agentic RAG Capabilities

[Paper](https://arxiv.org/abs/2508.20324) (2025-08-27) · [Code that the paper does not link](https://github.com/sohmxdd/DGPO) (licence: MIT) · [Our code](code/)

**In this tiny synthetic test the selective-KL reward did not clearly beat plain exact-match reward, since the gap is small and within seed variation.**

## Key points of the paper

- DGPO combines cold-start initialization from teacher demonstrations with continuous teacher guidance during policy optimization. ("employs cold-start initialization from teacher demonstrations and continuous teacher guidance during policy optimization")
- Standard RL on compact models fails because of sparse rewards from weak student outputs. ("suffers from sparse rewards and poor exploration due to weak student-generated outputs")
- The KD initialization loss is a combination of cross-entropy and KL divergence from the teacher. ("combines cross-entropy from hard labels and KL divergence")
- Only correct teacher-generated trajectories are kept for KD initialization. ("We filter TGOs to retain only correct outputs, ensuring the student")
- The selective KL penalty is applied only to incorrect predictions to preserve exploration. ("we apply KL divergence penalties selectively—only to incorrect predictions—guiding students toward informative teacher behaviors while preserving exploration capabilities")
- Correct answers get a binary exact-match reward to avoid reward hacking. ("We employ binary exact matching (EM) for answer rewards to prevent reward hacking")
- The DGPO-trained 0.5B model surpasses the 3B teacher on some datasets. ("our method even surpasses the teacher model on three datasets")
- Retrieved-token masking keeps gradients off external content. ("we apply loss masking to retrieved tokens and documents, ensuring optimization focuses solely on agent-generated content")
- Removing cold-start initialization makes training collapse around step 800. ("training becomes unstable and collapses around step 800")
- The 0.5B student improves from 0.006 to 0.329 average score with DGPO. ("From a 0.5B model with minimal performance (0.006), DGPO achieves a 55× improvement (0.329)")

## The public code

The paper does not link this repository, so other people may have written it.

> Note added by hand: the text below says that it is the repository of the authors. Nothing confirms that.


The repository sohmxdd/DGPO contains no code library, only two Jupyter notebooks (dgpo.ipynb as a clean reference and dgpo_practicefinal.ipynb as a hardened variant) plus README, pyproject.toml and requirements.txt; its README states it is an implementation of the paper on arXiv 2508.20324, so it is the authors' repository. Both notebooks implement the full pipeline end to end: MiniLM+FAISS retrieval, the  thinking/<search>/<information>/<answer> rollout loop, correctness-filtered teacher trajectories, masked CE+KL cold-start distillation with LoRA, and a TRL GRPOTrainer with a selective KL-to-teacher reward plus a plain-EM ablation.

- **Structured agentic RAG format following Search-R1 (thinking/search/information/answer, Qwen2.5 system template + Table 7 instruction):** `dgpo.ipynb`. Cell 2 defines SYSTEM_PROMPT (Qwen helper) and INSTRUCTION_TEMPLATE copied from Search-R1; MAX_TURNS = 4, MAX_NEW_TOKENS = 256. The hardened notebook adds a one-shot FORMAT_EXAMPLE inside the template and a FORMAT_NUDGE reminder.
- **Top-k retrieval wrapped in <information>...</information>, repeated up to a max turn count:** `dgpo.ipynb`. run_agentic_rollout loops max_turns times, uses a StopOnStrings criterion on '</search>' and '</answer>', regex-extracts the <search> query, calls retrieve(search_query, k=3) and appends '\n<information>{info}</information>\n'; retrieval is FAISS IndexFlatIP over all-MiniLM-L6-v2 embeddings.
- **Phase 1: collect teacher trajectories (TGOs) and keep only correct answers:** `dgpo.ipynb`. Teacher (Qwen2.5-3B-Instruct, 4-bit) rollouts are run with do_sample=False on the train questions and appended to teacher_traces only if exact_match(pred, gold); gen_spans marks the model-generated character ranges.
- **Phase 1 loss: L_CE + lambda * KL(teacher||student) over LLM-generated tokens only:** `dgpo.ipynb`. build_loss_mask builds a boolean mask from gen_spans via offset_mapping so <information> tokens are excluded; the loss is masked F.cross_entropy plus LAMBDA_KL=1.0 * F.kl_div(log_softmax(student), log_softmax(teacher), log_target=True), AdamW lr 1e-4, LoRA r=16/alpha=32 on q,k,v,o.
- **Phase 2: RL on student outputs with selective KL reward:** `dgpo.ipynb`. dgpo_reward returns 1.0 if the regex-extracted <answer> matches gold, otherwise it recomputes student and teacher logits over prompt+completion and returns -BETA * F.kl_div(s_logp, t_logp, log_target=True, reduction='batchmean') with BETA = 0.001; fed as reward_funcs to TRL GRPOTrainer (lr 1e-6, 4 generations).
- **Ablation: plain PPO/RL without cold start or teacher guidance:** `dgpo.ipynb`. A fresh base student is wrapped in LoRA and trained with GRPOTrainer using plain_em_reward (1.0/0.0 exact match only).
- **Evaluation with Exact Match:** `dgpo.ipynb`. exact_match lowercases and strips non-alphanumerics; evaluate() runs run_agentic_rollout and averages EM across held-out HotpotQA questions.
- **Hardened variant of the same pipeline:** `dgpo_practicefinal.ipynb`. Same recipe with TOY_MODE, per-example OOM/NaN fault isolation, grad-norm clipping, format nudges in the rollout, truncation to 4096 tokens, reward fallback -0.1 on error, and reward composition diagnostics.

- Difference: Paper specifies PPO with GAE advantages and clipping; the code uses TRL GRPOTrainer (group-relative advantage), so the optimiser is GRPO, not PPO.
- Difference: Paper says 5 epochs/batch size 64 in Phase 1 and 1000 RL steps/batch 512/critic lr 1e-5/max response 500 in Phase 2; the code trains the student one example at a time (per-example SGD steps, no batching), EPOCHS=3 (or KD_EPOCHS 1 in toy mode), max_completion_length=256, per_device_train_batch_size=4 with num_generations=4, 1 epoch, and no critic at all.
- Difference: Paper specifies the E5 retriever over 2018 Wikipedia; the code uses sentence-transformers all-MiniLM-L6-v2 with FAISS over a flat corpus of the 300 HotpotQA distractor examples only.
- Difference: Paper trains on NQ + HotpotQA and evaluates eight benchmarks; the code trains and evaluates only on a small HotpotQA slice (250/15 train, 20/10 eval) and never evaluates TriviaQA, PopQA, 2WikiMultiHopQA, MuSiQue, Bamboogle, ARCap diagnostics or the KD/GKD/SeqKD/DistiLLM/TAID baselines.
- Difference: Paper describes full-parameter fine-tuning of the student; the code trains LoRA adapters (r=16, alpha=32 on q,k,v,o) on the student, with no such detail in the paper.
- Difference: The selective KL reward in the code averages the KL over all tokens of prompt+completion from prompt_len-1 onward (reduction='batchmean'), rather than only over model-generated tokens as the loss masking implies, and adds fallback rewards (-0.1) on error or truncation that the paper does not describe.
- Difference: The RL phase never runs an agentic rollout with retrieval: GRPOTrainer generates completions from the prompt without search-engine calls, so <information> spans cannot appear in Phase 2 as the paper describes.
- Difference: The hardened notebook adds a one-shot worked example and format-nudge reminders to the prompt template, and truncates inputs at 4096 tokens — deviations from Table 7 not mentioned in the paper.

## What the agent learned

- A PPO reference model can act as a teacher applied only to failed trajectories.
- KD cold start from correct teacher trajectories is needed before RL for very weak students.
- Masking retrieved tokens out of the RL loss keeps capacity on agent actions.
- Fine-grained diagnostics reveal trade-offs hidden by final exact match.
- More search steps can compensate for smaller model capacity.

## What it implemented

- The five contract functions: trajectory format, exact match, retrieval, KD loss, selective-KL reward.
- A 4-topic synthetic agentic-RAG QA task with a frozen teacher.
- A shared KD cold start followed by REINFORCE with selective-KL reward vs plain exact-match reward.
- Fixes to credit assignment, teacher conditioning, KD filtering, and budget selection.

## How

- Built two linear softmax heads for query and answer over a 4-token vocabulary.
- Shared KD cold start, then two RL arms differing only in the reward.
- Measured greedy held-out exact match on identical evaluation questions.
- Chose RL budget by scanning seeds while arms were below the ceiling.

## Results

- Shared KD exact match: 0.425.
- Method exact match: 0.822.
- Baseline exact match: 0.778.
- The method beat the baseline only slightly, with many seed ties.

| Result | What it means | Mean | Seeds 0, 1, 2 |
|:--|:--|--:|:--|
| shared_kd_eval_exact_match | Exact-match accuracy of the shared KD-initialized student on held-out questions before RL; higher is better. | 0.425 | 0.392, 0.408, 0.475 |
| method_eval_exact_match | Exact-match accuracy on held-out questions after selective-KL RL; higher is better. | 0.822 | 0.95, 0.733, 0.783 |
| baseline_eval_exact_match | Exact-match accuracy on held-out questions after plain exact-match-reward RL; higher is better. | 0.778 | 0.917, 0.692, 0.725 |

## What this does not say

- Do not conclude the method is reliably better; the gap is within seed noise.
- Do not treat these numbers as evidence for or against the paper's claims.
- Do not conclude anything about PPO, GRPO, real datasets, or larger models.
- The KD stage was deliberately under-trained, so a different setup could erase the difference.
- The selective-KL reward was used as a scalar weight, not differentiated through student probabilities.
- Credit assignment is a hand-made rule, not the paper's per-token mask.
- Simplified: Replaced LLM, Wikipedia/E5 retrieval, and real QA datasets with a 4-topic synthetic QA task and a 4-token vocabulary.
- Simplified: Replaced full text trajectories and PPO/GAE with explicit query and answer token decisions updated by REINFORCE.
- Simplified: Replaced the learned frozen teacher model with hand-specified frozen teacher logits that strongly prefer the correct query and answer.
- Simplified: Reduced KD and RL hyperparameters and enlarged beta from 0.001 to 0.1 because the toy vocabulary has only four tokens.

## Checks

- 16 of 16 hidden tests pass.
- Review of the comparison: 0 serious problems left, 7 found earlier and sent back.
- 10 claims about the paper and 9 about its code have an exact quote, checked by code.
- The numbers come from running the final files again in a new container, not from the model.

## Setup and cost

- task: paper, model: deepseek, search: parallel, coder: loop, thinking: code, checker: hidden_tests, send_back: 2, language: English, budget_usd: 0.6
- US$0.032, 65 calls to the model, 383 seconds

| Stage | US$ | Seconds |
|:--|--:|--:|
| read | 0.0009 | 12 |
| look at the code | 0.0055 | 27 |
| plan | 0.0040 | 60 |
| write hidden tests | 0.0004 | 5 |
| implement | 0.0198 | 254 |
| check | 0.0008 | 17 |
| report | 0.0005 | 5 |
