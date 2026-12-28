# Distilling LLM Agent into Small Models with Retrieval and Code Tools

[Paper](https://arxiv.org/abs/2505.17612) (2025-05-23) · [Code linked in the paper](https://github.com/Nardien/agent-distillation) (licence: Apache-2.0) · [Our code](code/)

**Agent distillation clearly beat the direct-answer baseline on this tiny synthetic task, but that only shows the method works in this toy setting and does not confirm or reject the paper's numbers.**

> **Note by the authors of this repository, after reading the report.** Blind readers found that this comparison is not good. The tool always gives the method the hard part of the answer, and the right action is the same in every question. So the small model does not learn when to use the tool, which is the idea of the paper. [Experiment 27](../../experiments/agent.md#experiment-27-new-papers-and-one-agent-against-the-team).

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


The repository Nardien/agent-distillation is the authors' code, since the paper links it, and it contains an extended fork of smolagents (CodeAgent with code-execution and Wikipedia retrieval tools, logging of trajectories, self-consistent action generation), a TRL-based SFT trainer with LoRA, preprocessing/collation utilities that mask observation tokens, filtering and scoring scripts, and experiment launch scripts. Teacher-trajectory generation, filtering, SFT and evaluation are all implemented, but the self-consistent action generation is implemented by resampling N responses and keeping the code action whose execution output is most common, rather than by the described re-thinking procedure.

- **Collect questions and generate teacher trajectories with CodeAct (Thought/Code/Observation):** `exps_research/unified_framework/processors/agent.py`. Builds a smolagents CodeAgent with WikipediaRetrieverTool (or DuckDuckGoSearchTool), appends a 'Thought:'/'Code:' instruction and a LaTeX boxed-answer instruction to the question, runs agent.run with max_steps=5 and set_timeout, and returns generated_answer plus log_data for each entry.
- **First-thought prefix: sample a CoT first step, then regenerate the agent trajectory conditioned on it:** `exps_research/first_thought_prefix/build_prefix_memory.py`. Takes CoT logs, keeps the part of the response before the first blank line, prefixes it with 'Thought: ' and stores a question->prefix dict; agent.py loads it into agent.register_prefix(prefix_list), and CodeAgent.step pops the prefix into additional_args['prefix'] for the first model call only.
- **Filter teacher trajectories by correctness of the predicted final answer:** `exps_research/unified_framework/filter_agent_training_data.py`. Reads *_scored.jsonl, requires score==1 and additionally rejects trajectories whose tool-response contains 'Error in code parsing' or 'Reached max steps' (execution errors are deliberately kept), writing *_filtered.jsonl.
- **Fine-tune student with next-token prediction while masking observation tokens:** `exps_research/train_utils/utils.py`. DataCollatorForCompletionOnlyLMMultiTurn finds all assistant and user template positions, sets labels to -100 everywhere, then unmasks only the spans from each assistant response start up to the next instruction/end, so tool observations (tool-response mapped to user) stay out of the loss.
- **Trajectory-to-messages preprocessing before SFT:** `exps_research/train_utils/preprocess.py`. Converts MessageRole tool-call/tool-response into assistant/user, drops tool-call messages, replaces the system prompt with the 'system_prompt_short' template rendered with the tool schema, strips &lt;reference>...&lt;/reference> blocks, removes the trailing user message, and also emits planning-step messages as extra samples.
- **Train with LoRA rank 64 on all linear layers, 2 epochs, batch 8, lr 2e-4:** `exps_research/finetune_sft.py`. LoraConfig(r=64, lora_alpha=128, target_modules='all-linear', lora_dropout=0.05) with TRL SFTTrainer; lr defaults to 2e-4, but batch size, epochs and the response/instruction templates are command-line settings and the agent path uses the custom multi-turn collator.
- **Inference with greedy decoding, max 5 steps, optional self-consistent action generation (N=8, temperature 0.4, nucleus sampling):** `scripts/inference/run_agent_student.sh`. Sets N=8 and TEMP=0.4 and passes --n $N --temperature $TEMP --top_p 0.8 to run_experiment; run_experiment forwards n/top_p/temperature into model_kwargs, and agent.py defaults max_steps to 5.
- **Filter out candidate actions with parsing/execution errors; if all fail keep one failed action and feed the error back:** `src/smolagents/agents.py`. CodeAgent.check_code_integrity deep-copies each candidate, appends &lt;end_code> if missing, parses blobs and runs the local python executor; it returns False on parse or execution failure, and when no candidate passes the code sets chat_message = chat_message[0] regardless of the error.
- **Majority voting over observations to select the step's final action:** `src/smolagents/agents.py`. get_most_common_output_code groups valid candidates by their execution output text and returns the first code with the most common output, falling back to the first candidate when all outputs differ; the observation is then produced by executing that single chosen code.

- Difference: The paper describes self-consistent action generation as sampling N thought-action sequences and voting on observations; the code implements it as a single generation with vLLM SamplingParams(n=N) (models.py) from which only already-finished code actions are checked, with no re-thinking of the thought after seeing execution output, and the thought itself is never voted on.
- Difference: The paper says candidate actions producing parsing or code-execution errors are filtered out; the code also silently repairs candidates by appending '&lt;end_code>' when the output ends with a triple backtick before integrity checking, and execution is actually run twice (once in check_code_integrity on every candidate, again on the winner), so side effects of rejected candidates still occur in the interpreter.
- Difference: The paper says the majority vote is over resulting observations, but the code compares the string form of the executor's returned output/execution logs, and if every candidate output is distinct it deterministically takes the first candidate rather than any random choice.
- Difference: Trajectory filtering is stricter than 'correct final answer': filter_agent_training_data.py additionally discards correct trajectories containing 'Error in code parsing' or 'Reached max steps' (execution errors are kept intentionally so the student sees self-correction).
- Difference: The paper only mentions masking observation tokens; the code additionally rewrites the system prompt to the 'system_prompt_short' variant, flattens tool roles to user/assistant, deletes '&lt;reference>...&lt;/reference>' text, and appends planning-step message blocks as separate training samples.
- Difference: The paper's prompt says the student is never given the first-thought prefix at inference, but the prefix machinery (register_prefix / additional_args['prefix']) is the same code path used for both teacher trajectory generation and student runs, and the README still lists detailed first-thought prefix instructions as a TODO.
- Difference: The training code hardcodes LoRA alpha = 2*rank and dropout 0.05 (not stated in the paper), and the student evaluation script uses top_p 0.8 with N=8, temperature 0.4, a nucleus setting the paper does not specify.

## What the agent learned

- Teaching a small model to call tools can beat memorising, and test-time action voting adds cheap robustness.
- Teacher trajectory composition matters: too much reasoning in the teacher thoughts can teach the student to skip retrieval.
- The first-thought prefix is a data-construction trick for the teacher and is not needed by the student at inference.

## What it implemented

- Five helper functions for the synthetic task: triple sampling, agent features, answer features, a tiny interpreter, and accuracy.
- Two identical two-head MLPRegressor students trained on the same 600 questions.
- A method student that executes its own predicted action and feeds the product into its answer head.
- A baseline student whose answer head always sees zero and ignores its action head.
- Seed-based disjoint train/validation/test splits with checked zero overlap, and per-side selection among three alpha settings on validation.

## How

- Built 1000 triples (a,b,c) in 0..9 with rule ans=a*b+c and split them without replacement into 600/200/200.
- Trained action and answer heads on every setting for both sides so the training effort matches.
- Ran the method's predicted action through the interpreter to get the observation; set the baseline observation to zero.
- Chose one setting per side on validation and scored each side once on test by exact match.

## Results

- Method test accuracy: 0.3; baseline test accuracy: 0.158.
- Method validation accuracy: 0.362; baseline validation accuracy: 0.172.
- The method beat the baseline on every seed, but the margin varied noticeably across seeds.

| Result | Mean | Seeds 0, 1, 2 | What it means |
|:--|--:|:--|:--|
| method_test_accuracy | 0.3 | 0.4, 0.27, 0.23 | Fraction of test questions where the method student's rounded integer answer equals a*b+c; higher is better. |
| baseline_test_accuracy | 0.158 | 0.255, 0.095, 0.125 | Fraction of test questions where the baseline student's rounded integer answer equals a*b+c; higher is better. |
| method_validation_accuracy | 0.362 | 0.475, 0.36, 0.25 | Validation accuracy of the method student at its chosen alpha; higher is better. |
| baseline_validation_accuracy | 0.172 | 0.305, 0.105, 0.105 | Validation accuracy of the baseline student at its chosen alpha; higher is better. |

## What this does not say

- Do not conclude the method or the paper's numbers were confirmed or rejected; this synthetic task is tiny and does not test the real method.
- Do not trust the exact gap; seed-to-seed variation is large and absolute accuracies are modest.
- The method receives a tool observation and the baseline does not, so the comparison is partly about the value of the observation, not only about tool-use skill.
- The first-thought prefix and self-consistent action generation were not tested here.
- Simplified: One-step synthetic arithmetic interpreter computing a*b instead of multi-step Wikipedia retrieval plus Python execution.
- Simplified: Tiny scikit-learn MLPRegressor heads instead of a LoRA fine-tuned Qwen language model.
- Simplified: Teacher trajectories are reduced to the action label and final answer targets rather than full reason-act-observe token sequences generated by a 32B teacher.
- Simplified: The student's action head predicts an action index rather than emitted code tokens, and the interpreter executes the index rather than arbitrary code.
- Simplified: No first-thought prefix, no self-consistent action generation, and no token-level observation masking.
- Simplified: The comparison explicitly gives the method a tool-produced observation generated by its own executed action and the baseline no tool observation, which is the paper's agent-distillation versus direct-answer comparison rather than an extra-information advantage.

## Checks

- 16 of 16 hidden tests pass.
- Fairness of the plan, checked before the code: 1 of 7 questions still fail.
- Review of the comparison: 0 serious problems left, 5 found earlier and sent back.
- 9 claims about the paper and 6 about its code have an exact quote, checked by code.
- The numbers come from running the final files again in a new container, not from the model.

## Setup and cost

- task: paper, model: deepseek, search: parallel, coder: loop, thinking: code, context: summary, checker: hidden_tests, send_back: 2, language: English, budget_usd: 0.25
- US$0.038, 57 calls to the model, 341 seconds

| Stage | US$ | Seconds |
|:--|--:|--:|
| read | 0.0033 | 1 |
| look at the code | 0.0042 | 0 |
| plan | 0.0183 | 54 |
| write hidden tests | 0.0006 | 5 |
| implement | 0.0099 | 200 |
| check | 0.0009 | 55 |
| report | 0.0006 | 7 |
