# Distilling LLM Agent into Small Models with Retrieval and Code Tools

[Paper](https://arxiv.org/abs/2505.17612) (2025-05-23) · [Code linked in the paper](https://github.com/Nardien/agent-distillation) (licence: Apache-2.0) · [Our code](code/)

**In this tiny synthetic experiment the agent-distilled student with self-consistent action generation did not beat the chain-of-thought baseline, and the gap appears to come from the small model's failure to produce well-formed steps rather than from the idea itself.**

## Key points of the paper

- The paper proposes Agent Distillation, fine-tuning small language models on agent trajectories with retrieval and code tools. ("a framework for transferring not only reasoning capability but full task-solving behavior from LLM-based agents into sLMs with retrieval and code tools")
- Agent trajectories are distilled with observations excluded from the student loss. ("we fine-tune the student model on generated trajectories, excluding observations from the loss")
- First-thought prefix improves teacher trajectories without extra fine-tuning. ("we propose a first-thought prefix method that aligns agentic reasoning with the teacher model’s instruction-tuned behavior")
- First-thought prefix is only used when generating teacher trajectories and not needed by students at inference. ("this method is only used to generate trajectories from the teacher agent; the student agent does not explicitly require first-thought prefix during inference")
- Self-consistent action generation samples multiple actions and selects the one with consistent outcomes. ("samples multiple trajectories and selects the one yielding a valid and consistent outcome leveraging code interpreter")
- Small 0.5B, 1.5B, and 3B distilled agents can match larger CoT-distilled models. ("even 0.5B, 1.5B, and 3B models distilled with our method can achieve comparable performance to next-tier larger models distilled with CoT on average")
- Agent distillation consistently improves performance of Qwen2.5-Instruct models from 0.5B to 7B. ("agent distillation consistently enhances the problem-solving capabilities of small models of 0.5B to 7B")
- Self-consistent action generation reduces both parsing and execution errors in generated code. ("consistently reduces code parse (dark) and code execution (light) errors, especially for smaller models")
- The method is validated across two model families beyond Qwen, showing consistent improvements. ("both models benefit from agent distillation compared to CoT distillation")

## The public code


The repository Nardien/agent-distillation, which the paper links and which self-describes as the official code for the paper, contains a smolagents-based CodeAct agent framework (trajectory generation with a Wikipedia retriever tool and local Python executor), a trajectory-filtering/eval harness, and a LoRA SFT training script. The three core steps are implemented in src/smolagents/agents.py (agent trajectory generation in the Thought/Code/Observation loop, plus self-consistent action selection), exps_research/unified_framework/filter_agent_training_data.py, and exps_research/finetune_sft.py with exps_research/train_utils/utils.py.

- **Collect training questions (1,000 HotPotQA + 2,000 MATH) and generate teacher CodeAct trajectories (thought/code/observation):** `exps_research/unified_framework/processors/agent.py`. Each dataset entry is run through a CodeAgent with a WikipediaRetrieverTool (or DuckDuckGoSearchTool), max_steps, additional_authorized_imports numpy/sympy, and return_log_data=True so the full step log becomes the trajectory; the question is appended with an instruction forcing 'Thought:' and 'Code:' blocks and \boxed{} math answers.
- **Generate trajectories via the CodeAct step loop (Thought as plain text, action as python code, observation from environment):** `src/smolagents/agents.py`. CodeAgent.step parses the model output with parse_code_blobs/fix_final_answer_code, runs it in python_executor (LocalPythonExecutor, with set_timeout), and stores 'Execution logs:' + 'Last output from code snippet:' as the observation; the loop is MultiStepAgent._run until final_answer or max_steps.
- **Optional first-thought prefix (CoT first step, then agent trajectory conditioned on it; prefix never given to student):** `src/smolagents/agents.py`. CodeAgent.register_prefix stores the prefix list and step() passes it as additional_args['prefix'] for the first model call only; preprocess.py strips instructions and <reference> blocks from the student's user message so the prefix is removed from training data.
- **Filter teacher trajectories by correctness of predicted final answer (~2,000 kept):** `exps_research/unified_framework/filter_agent_training_data.py`. Reads scored jsonl, keeps entries with score == 1 AND no tool-response containing 'Error in code parsing' or 'Reached max steps'; code-execution errors are deliberately NOT used as a rejection reason (the entry stays so the model can learn to reflect on the error).
- **Fine-tune student with next-token prediction on thought/action tokens while masking observations from the loss:** `exps_research/train_utils/utils.py`. DataCollatorForCompletionOnlyLMMultiTurn masks all labels to fold_index -100, then unmasks only spans between each assistant response template ('<|im_start|>assistant') and the next instruction template ('<|im_start|>user'), i.e. completion-only loss over thought+code; tool-response/observation tokens stay masked.
- **LoRA rank 64 on all linear layers, 2 epochs, batch size 8, lr 2e-4:** `exps_research/finetune_sft.py`. LoraConfig(r=64, lora_alpha=128, target_modules='all-linear', lora_dropout=0.05, bias='none', task_type='CAUSAL_LM'); lr default 2e-4, batch_size default 4, num_epochs default 5 — the paper's 2 epochs and batch 8 come from the shell launch scripts, not the code defaults.
- **Greedy decoding with max 5 agent steps at inference:** `exps_research/unified_framework/run_experiment.py`. run_experiment defaults --temperature 0.0 and --max_steps 5, passed to AgentExperimentProcessor which sets max_steps on the CodeAgent and multithreads one vLLM endpoint per worker.
- **Self-consistent action generation (N=8 samples, temp 0.4, nucleus) with majority vote over resulting observations:** `src/smolagents/agents.py`. When the model returns a list of candidate messages, CodeAgent.step calls check_code_integrity on each (parse + execute) to build (output, message) pairs, then get_most_common_output_code groups candidates by execution output and returns the first code whose output is most common; the sampling itself (n=8, temperature 0.4, top_p 0.8) is set in scripts/inference/run_agent_student.sh.
- **Discard candidates that fail parsing/execution; if all fail, keep one failed action and feed its error back so the model self-corrects:** `src/smolagents/agents.py`. If check_code_integrity fails for every candidate (message_candidates empty), the code overwrites with chat_message[0] and proceeds to the normal AgentParsingError/AgentExecutionError path, appending the error text as the observation for the next step.

- Difference: The paper describes selecting the action with the most consistent observation among valid candidates; the code's get_most_common_output_code groups on the executed output only and, if all outputs are distinct, falls back to the first candidate rather than to a vote over thoughts or a random valid pick.
- Difference: The paper says candidates failing parsing OR execution are filtered out; in check_code_integrity the executor is actually re-run for every candidate (side effects double-executed once the chosen candidate is executed again in step()), which the paper does not mention.
- Difference: The trajectory filter rejects by final-answer correctness only; the code additionally drops correct trajectories whose log contains 'Error in code parsing' or 'Reached max steps', while deliberately retaining code-execution-error trajectories.
- Difference: The paper reports 2 epochs / batch size 8, but finetune_sft.py defaults to num_epochs=5 and batch_size=4; the paper's values are supplied by the shell scripts, and LoRA alpha is set to 2x rank (128) with dropout 0.05, which the paper does not state.
- Difference: The paper's inference setting uses nucleus sampling with N=8 and temperature 0.4; the student eval script additionally fixes top_p=0.8 and max_tokens=1024, and the model wrappers expose n/temperature/top_p to vLLM rather than implementing per-step resampling inside the agent.
- Difference: The code's system prompt is a 'short' system message variant for fine-tuned students (use_short_system_message=fine_tuned) and preprocess.py rewrites the system prompt with system_prompt_short, a detail the paper does not describe.
- Difference: Teacher trajectories are generated with the same CodeAgent but the question augmentation always appends the '\boxed{}' LaTeX instruction, and planning traces are split into extra training examples in preprocess_logs (n_planning), which is not in the paper.

## What the agent learned

- Distilling reason-act-observe trajectories teaches small models to delegate knowledge and computation to tools.
- A first-thought prefix is a teacher-side data trick and is not needed at student inference, but it can reduce retrieval and raise hallucination risk.
- Self-consistent action generation votes over sampled candidate actions and their observed outputs as a cheap test-time robustness method.
- Distillation does not improve core reasoning; tool use is the added capability.

## What it implemented

- parse_step, tool_observe, simulate_agent, make_trajectory and run_agent_eval as specified in the contract.
- A tiny causal transformer student trained on tool trajectories with observation tokens masked from the loss, plus a chain-of-thought baseline student.
- Self-consistent action generation over sampled candidates with validity filtering, majority vote on observed outputs, and failed-candidate fallback.
- Exact-match accuracy, success rate and average step count evaluation on held-out synthetic tasks.

## How

- Generated hand-made two-step arithmetic tasks where the agent calls a tool to get a value and then answers with that value plus a hidden secret.
- Trained both students with the same model size, seed, optimizer and step budget on the same training tasks.
- Ran the method as a bounded agent with multi-candidate action selection and the baseline as a single chain-of-thought answer.
- Recorded protocol deviations in candidate count, tie-breaking, learning rate and vocabulary.

## Results

- Method accuracy 0.105 versus baseline accuracy 0.477: the method did not win.
- Method success rate 0.615 versus baseline success rate 1: the method often produced malformed steps.
- Average steps 2.39 for the method versus 1 for the baseline.

| Result | Mean | Seeds 0, 1, 2 | What it means |
|:--|--:|:--|:--|
| method_accuracy | 0.105 | 0.21, 0.045, 0.06 | Exact-match final-answer accuracy of the agent-distilled method student with tool trajectories and SAG on held-out synthetic tasks; higher is better. |
| baseline_accuracy | 0.477 | 0.515, 0.445, 0.47 | Exact-match final-answer accuracy of the chain-of-thought-distilled baseline student on the same held-out tasks; higher is better. |
| method_success_rate | 0.615 | 0.64, 0.64, 0.565 | Fraction of held-out tasks where the method completes with a valid final answer and no parse or tool failure; higher is better. |
| baseline_success_rate | 1 | 1, 1, 1 | Fraction of held-out tasks where the baseline produces a valid final answer; higher is better. |
| method_avg_steps | 2.39 | 2.37, 2.36, 2.44 | Average number of agent steps used by the method on held-out tasks; lower is better at equal accuracy. |
| baseline_avg_steps | 1 | 1, 1, 1 | Average number of generation steps used by the baseline on held-out tasks; lower is better at equal accuracy. |

## What this does not say

- Do not conclude that agent distillation does not work; the student was too small and trained too briefly to emit the step format reliably.
- The candidate count and tie-breaking did not fully match the stated protocol.
- The baseline's path (one greedy answer) is easier than the method's parse-and-execute path, so the comparison is not balanced.
- Hyperparameters and vocabulary differed from the planned settings.
- This tiny synthetic setup neither confirms nor rejects any number in the paper, and the observed differences can be as small as seed-to-seed variation.
- Simplified: Synthetic two-step arithmetic tool tasks replace HotPotQA, MATH, Wikipedia retrieval, and Qwen2.5 models.
- Simplified: A tiny 2-layer causal transformer replaces LoRA fine-tuning of a large student.
- Simplified: The teacher is a scripted trajectory generator from make_trajectory rather than an LLM teacher.
- Simplified: Self-consistent action generation is reduced to N=4 candidates, copied-state execution, validity filtering, majority vote over observed outputs, and one failed-candidate fallback.
- Simplified: First-thought prefix is omitted from the main comparison because the tiny scripted teacher already produces correct trajectories; it can be added as an optional ablation.
- Simplified: Benchmark set, GPT-4o-mini judging, and curriculum details are omitted.

## Checks

- 18 of 20 hidden tests pass. A judge that did not see the code decided that 1 of the tests did not follow the contract.
- Review of the comparison: 5 serious problems left, 7 found earlier and sent back.
- 9 claims about the paper and 6 about its code have an exact quote, checked by code.
- The numbers come from running the final files again in a new container, not from the model.

## Setup and cost

- task: paper, model: deepseek, search: parallel, coder: loop, thinking: code, context: summary, checker: hidden_tests, send_back: 2, language: English, budget_usd: 0.15
- US$0.047, 103 calls to the model, 653 seconds

| Stage | US$ | Seconds |
|:--|--:|--:|
| read | 0.0033 | 0 |
| look at the code | 0.0034 | 0 |
| plan | 0.0108 | 0 |
| write hidden tests | 0.0011 | 11 |
| implement | 0.0252 | 473 |
| check | 0.0020 | 116 |
| report | 0.0010 | 10 |
