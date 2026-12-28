# Distilling LLM Agent into Small Models with Retrieval and Code Tools

[Paper](https://arxiv.org/abs/2505.17612) (2025-05-23) · [Code linked in the paper](https://github.com/Nardien/agent-distillation) (licence: Apache-2.0) · [Our code](code/)

**A tiny single-step version of self-consistent action generation beats a first-candidate baseline on synthetic lookup tasks, but the experiment is too small and simplified to confirm or reject the paper's results.**

## Key points of the paper

- Agent distillation transfers agentic behavior and tool use from LLMs to small language models. ("transferring agentic behavior and tool use from LLMs to small language models")
- Small models distilled as agents can match models 2-4x larger trained with CoT distillation. ("the 0.5B agent matches the performance of a 1.5B CoT-distilled model")
- Agent distillation improves generalization to out-of-domain tasks over CoT distillation. ("our distilled agents outperform CoT-distilled counterparts, particularly on out-of-domain tasks")
- First-thought prefix uses the first CoT step as a prefix to the teacher's first agent thought. ("integrates the initial reasoning step from a CoT prompting as a prefix to the agent's first thought")
- Student training excludes observations from the loss. ("fine-tune the student model on generated trajectories, excluding observations from the loss")
- Self-consistent action generation samples multiple actions and selects the one with consistent outcomes. ("The agent generates multiple candidate actions and selects the one with consistent outcomes")
- Self-consistent action generation reduces parse and execution errors, especially for 0.5B and AIME. ("SAG consistently reduces code parse (dark) and code execution (light) errors, especially for smaller models")
- Larger agents make more retrieval calls while first-thought prefix reduces them. ("We analyze how frequently agents use the retrieval tool across different model sizes and factual reasoning benchmarks")
- Distillation enhances behavior but does not directly improve core reasoning ability. ("while agent distillation enhances the sLMs through agentic behavior, it does not directly improve their core reasoning abilities")

## The public code


Nardien/agent-distillation is the authors' repository (it is the link given in the paper and its about-field states it is the official code for the paper). It contains a modified vendored copy of smolagents (CodeAgent with self-consistent action generation and first-thought-prefix injection), trajectory-collection and filtering scripts, an SFT (LoRA) training pipeline with an observation-masked multi-turn collator, a retrieval server and inference/evaluation scripts for the eight benchmarks.

- **Collect teacher trajectories: CodeAct cycle Thought/Code(<end_code>)/Observation with retrieval + Python tools, one trajectory per question:** `exps_research/unified_framework/processors/agent.py`. Builds a smolagents CodeAgent with WikipediaRetrieverTool (or DuckDuckGo) and additional_authorized_imports numpy/sympy, appends an 'IMPORTANT: Always provide a Thought ... Code ... <end_code>' instruction (plus \boxed{} for math) to the question, runs agent.run with max_steps (default 5) and set_timeout, returns the result with the full log_data and cost.
- **Filter to keep only correct trajectories:** `exps_research/unified_framework/filter_agent_training_data.py`. filter_agent_trajectories keeps an entry only if score == 1 and no tool-response contains 'Error in code parsing' or 'Reached max steps'; execution-failed ('Code execution failed') trajectories are counted but deliberately kept for reflection.
- **Optional first-thought prefix (FTP) for trajectory generation:** `exps_research/build_prefix_memory.py`. Reads CoT logs, takes the first paragraph of the CoT response (split on '\n\n') and stores 'Thought: ' + that paragraph per question in a prefix_memory JSON; agent.py then registers it via agent.register_prefix so it is fed as a generation prefix only in the first step.
- **Student distillation objective: LoRA (rank 64, all linear layers), lr 2e-4, 2 epochs, batch 8, loss only on assistant tokens (excluding observations):** `exps_research/finetune_sft.py`. TRL SFTTrainer with LoraConfig(r=64, lora_alpha=128, target_modules='all-linear', lora_dropout=0.05, bias='none'), bf16, lr/batch/epochs from CLI; for agent data it uses DataCollatorForCompletionOnlyLMMultiTurn with the model's assistant/user chat templates.
- **Mask observation tokens out of the loss:** `exps_research/train_utils/utils.py`. DataCollatorForCompletionOnlyLMMultiTurn first sets all labels to -100, finds every assistant response-template span and every user/tool instruction-template span, and unmasks only the tokens between each response start and the next instruction start (i.e. Thought+Code, not observations/tool responses).
- **Trajectory logs -> SFT messages with the CodeAct system prompt and tool/observation flattened as user turns:** `exps_research/train_utils/preprocess.py`. preprocess_logs takes log_data['messages'], converts roles, removes tool_call entries, maps tool-response->user and tool-call->assistant with flatten_messages_as_text=True, strips <reference> tags and the trailing user message, replaces the system prompt with the rendered code_agent.yaml 'system_prompt_short', and also emits planning-step sub-trajectories as extra samples.
- **Self-consistent action generation (SAG): sample N thought-action sequences, execute each candidate, discard parse/execution errors, majority-vote observations:** `src/smolagents/agents.py`. CodeAgent.step receives a list of n completions from the model, runs check_code_integrity (parse + execute in the local Python interpreter) on each, drops failures, and get_most_common_output_code groups candidates by execution output and returns the first code of the most frequent output (all-different => first candidate).
- **Inference settings: greedy/eval config, max 5 steps, web_search retriever tool, final_answer tool:** `scripts/inference/run_agent_student.sh`. Starts a retriever server (search/retriever_server.py), 4 vLLM servers with --lora-modules finetune=..., and runs run_experiment with n=8, temperature 0.4, top_p 0.8, max_tokens 1024 for each of the 8 benchmark JSONs (max_steps defaults to 5); final_answer tool is added automatically by _setup_tools.

- Difference: The paper says greedy decoding at inference, but the default student evaluation script samples N=8 with temperature 0.4 and top_p 0.8 (SAG is on by default), so greedy is not the default configuration.
- Difference: SAG's majority vote is computed on the raw execution output string, not on a normalized observation, and ties are broken deterministically by taking the first candidate that has the maximal count; only parse/execution failures are discarded, no explicit 'random failed action' is chosen — when all fail the first candidate is kept so its error message is fed back.
- Difference: The paper says to exclude observation tokens from the loss; the code does so by masking everything except spans between an assistant response template and the next user/instruction template, which also masks tool-call markers and the chat-template special tokens; samples whose templates are not found are dropped entirely (labels all -100).
- Difference: Trajectory filtering is stricter/different: besides correctness it removes trajectories containing parse errors or 'Reached max steps', yet deliberately keeps execution-error trajectories (comment: 'Keep the code error for reflection and further revise'), which the paper does not mention.
- Difference: FTP is implemented as a literal text prefix forced during the first generation step ('Thought: ' + first CoT paragraph) instead of a separate initial conditioning prompt, and the same CoT text can also be injected via a '<reference>' block (cot_memory) that contains a castigation not to mention it.
- Difference: An extra instruction suffix is appended to every question (Thought:/Code:<end_code> requirement and LaTeX \boxed{} exact-value formatting), and 'set_timeout' is always enabled for code execution in the eval processor.
- Difference: LoRA settings include lora_alpha=128 and dropout 0.05 which are not stated in the paper; batch size and epochs come from CLI defaults (4 and 5) so the paper's batch 8 / 2 epochs must be passed explicitly by the training scripts.

## What the agent learned

- Distilling interactive reason-act-observe trajectories teaches a small model to use tools for facts and math, which helps out-of-domain more than in-domain.
- The first-thought prefix conditions the agent's first thought on the teacher's first chain-of-thought step, with no fine-tuning.
- Majority voting over tool observations, with code execution as a validity filter, is a cheap test-time robustness method.
- Filtering to correct teacher trajectories and masking observation tokens from the loss is a clean imitation recipe.
- The paper reports LoRA beating full fine-tuning for agent distillation at the 1.5B size.

## What it implemented

- Candidate sampling with temperature and nucleus (top_p) controls, plus greedy and uniform fallbacks.
- A safe AST-based action interpreter that only allows single lookup or add calls.
- SAG selection: execute all candidates, discard failures, vote on successful observation strings, break ties by first appearance.
- A first-candidate baseline that executes only the first candidate.
- A synthetic 8-key lookup experiment with a logistic-regression policy, 400 training tasks and 300 test tasks, feeding identical candidates to both methods.

## How

- Each test task has one correct key with observation '42' and wrong keys with unique wrong values; some wrong keys are missing from the environment and cause lookup errors.
- Eight candidates are sampled once per task at temperature 0.4 and top_p 1.0, then passed to both sag_select and baseline_select.
- Accuracy is the fraction of tasks where the selected observation equals '42'.
- A logistic regression policy is trained on 400 noisy examples so its first-choice accuracy sits well above chance but leaves room for voting to help.

## Results

- SAG accuracy: 0.527.
- First-candidate baseline accuracy: 0.439.
- Gain: 0.0878.
- Mean valid candidates out of 8: 6.68.
- Number of test tasks: 300.

| Result | What it means | Mean | Seeds 0, 1, 2 |
|:--|:--|--:|:--|
| method_accuracy | Fraction of test tasks where SAG selects observation '42'; higher is better. | 0.527 | 0.58, 0.447, 0.553 |
| baseline_accuracy | Fraction of test tasks where the first-candidate baseline selects observation '42'; higher is better. | 0.439 | 0.487, 0.357, 0.473 |
| accuracy_gain | method_accuracy minus baseline_accuracy; higher is better. | 0.0878 | 0.0933, 0.09, 0.08 |
| mean_valid_candidates | Mean number of the 8 candidates that execute without parse or lookup error; diagnostic, not a quality score. | 6.68 | 6.66, 6.56, 6.83 |
| n_test | Number of test tasks evaluated; constant. | 300 | 300, 300, 300 |

## What this does not say

- Do not conclude the paper's numbers are confirmed or rejected: the experiment is tiny and synthetic.
- Do not conclude SAG helps on real multi-step agents; here it only wins because wrong values are unique and rarely repeat.
- Do not conclude anything about LLM-scale behavior, LoRA, or multi-turn loss masking; none of these are tested.
- Do not trust the size of the gain: it is small and within the range of seed-to-seed variation on 300 fake tasks.
- Nucleus sampling is implemented but not tested, since top_p was set to 1.0.
- The paper's code differs from its text in several places (decode settings, vote normalization, loss masking, kept error trajectories), so the written recipe is not exactly what runs.
- Simplified: Single-step lookup tasks instead of multi-step CodeAct trajectories with Wikipedia retrieval and a Python interpreter.
- Simplified: Tiny logistic-regression policy instead of an LLM trained by LoRA distillation from teacher trajectories.
- Simplified: No first-thought prefix, no teacher filtering, no LoRA, no multi-turn loss masking, and no LLM-as-a-judge evaluation.
- Simplified: Nucleus sampling is implemented but the experiment uses top_p=1.0, so only temperature sampling and majority voting are tested.
- Simplified: Only one decision point per task is evaluated rather than up to five agent steps.

## Checks

- 29 of 30 hidden tests pass. A judge that did not see the code decided that 1 of the tests did not follow the contract.
- Review of the comparison: 0 serious problems left, 0 found earlier and sent back.
- 9 claims about the paper and 7 about its code have an exact quote, checked by code.
- The numbers come from running the final files again in a new container, not from the model.

## Setup and cost

- task: paper, model: deepseek, search: parallel, coder: loop, thinking: code, checker: hidden_tests, send_back: 2, language: English, budget_usd: 0.6
- US$0.014, 26 calls to the model, 176 seconds

| Stage | US$ | Seconds |
|:--|--:|--:|
| read | 0.0014 | 19 |
| look at the code | 0.0037 | 22 |
| plan | 0.0042 | 68 |
| write hidden tests | 0.0008 | 7 |
| implement | 0.0030 | 38 |
| check | 0.0005 | 8 |
| report | 0.0007 | 8 |
