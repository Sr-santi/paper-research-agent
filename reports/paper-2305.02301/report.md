# Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes

[Paper](https://arxiv.org/abs/2305.02301) (2023-05-03) · [Code linked in the paper](https://github.com/google-research/distilling-step-by-step) (licence: Apache-2.0) · [Our code](code/)

**The tiny synthetic test was inconclusive and the comparison was not clean, so it gives no support for the paper's claim that rationale multi-task training beats label-only training.**

> **Note by the authors of this repository, after reading the report.** For two blind readers this comparison is not fair. The answer is already in the input, so there is nothing to reason about. [Experiment 27](../../experiments/agent.md#experiment-27-new-papers-and-one-agent-against-the-team).

## Key points of the paper

- The method extracts LLM rationales as additional supervision for training small models in a multi-task framework. ("Our method extracts LLM rationales as additional supervision for training small models within a multi-task framework.")
- Chain-of-thought prompting is used to elicit rationales from the LLM. ("Specifically, we utilize Chain-of-Thought (CoT) prompting (Wei et al., 2022) to elicit and extract rationales from LLMs.")
- The training objective combines label loss and rationale generation loss with a weight lambda. ("The rationale generation loss enables the model to learn to generate the intermediate reasoning steps for the prediction")
- Task prefixes select whether the model outputs a label or a rationale. ("We prepend “task prefixes” ([label], [rationale]) to the input examples and train the smaller model")
- Distilling step-by-step outperforms standard finetuning with far fewer labeled examples. ("Distilling step-by-step consistently achieves better performance than standard finetuning across varying numbers of labeled examples used.")
- Multi-task training outperforms treating rationale and label prediction as a single task, which can hurt performance. ("Our proposed multi-task training framework consistently leads to better performances than treating rationale and label predictions as a single task.")
- Downstream models inherit biases from the larger teacher LLM. ("the behavior of the our downstream smaller models is subject to biases inherited from the larger teacher LLM.")

## The public code


The authors' repository google-research/distilling-step-by-step (linked in the paper) contains the complete training pipeline: run.py for dataset/model-type preparation and CLI args, data_utils.py with per-dataset loaders and parsers for pre-collected PaLM and GPT-NeoX rationales/labels, model_utils.py with the multi-task collator and trainer, train_utils.py for model and HuggingFace training setup, metrics.py for accuracy, plus datasets.zip. LLM prompting itself is not included; the code consumes pre-generated rationale files from disk.

- **Extract rationales by querying an LLM with a few-shot CoT prompt:** `data_utils.py`. Not implemented; load_llm_preds/load_gpt_preds read pre-generated JSON (datasets/&lt;name>/llm/{split}_CoT_{idx}.json or datasets/gpt-neox/&lt;name>/{split}.json) and _parse_llm_output/_parse_gpt_output split the raw text into rationale and label by string surgery.
- **Student is a pretrained T5 text-to-text model:** `train_utils.py`. T5ForConditionalGeneration.from_pretrained(args.from_pretrained) with optional model.parallelize(); README lists google/t5-v1_1-small/base/large/xxl.
- **Multi-task objective L = L_label + lambda * L_rationale:** `model_utils.py`. TaskPrefixTrainer.compute_loss runs two forward passes and returns alpha * pred_outputs.loss + (1 - alpha) * expl_outputs.loss (default alpha 0.5).
- **Task prefixes select label vs rationale behaviour in one shared model and one loop:** `run.py`. task_prefix tokenize_function prepends literal 'predict: ' and 'explain: ' to each input, producing input_ids/labels and expl_input_ids/aux_labels; TaskPrefixDataCollator reshuffles these into 'pred' and 'expl' sub-batches.
- **At test time only the label-prefixed input is used:** `model_utils.py`. prediction_step calls the superclass prediction_step only on inputs['pred']; inputs['expl'] is evaluated only when --output_rationale, otherwise pred_outputs is reused as placeholder.
- **Training settings (lr 5e-5, batch 64, max input length 1024, 10000 steps, AdamW, seeds):** `run.py`. argparse defaults set lr=5e-5, batch_size=64, max_input_length=1024, max_steps=10000, optimizer AdamW, alpha=0.5; train_utils builds Seq2SeqTrainingArguments and set_seed(run).
- **Unlabeled-only setting distills LLM labels (standard distillation) vs LLM labels plus rationales:** `run.py`. When --label_type llm, the gold 'label' column is removed and replaced by 'llm_label'; --model_type standard then trains a Seq2SeqTrainer on LLM labels only.
- **Augment scarce SVAMP training set with ASDiv examples:** `run.py`. For --dataset asdiv, concatenate_datasets([svamp['train'], asdiv['train']]) is the training set and SVAMP test is the test set; ASDivDatasetLoader reshapes Body/Question into input.

- Difference: The paper names prefixes [label] and [rationale]; the code uses the literal strings 'predict: ' and 'explain: '.
- Difference: The paper writes L = L_label + lambda * L_rationale; the code instead uses convex weighting alpha * label_loss + (1 - alpha) * rationale_loss with default alpha = 0.5 (documented in README, not in the paper).
- Difference: Target sequences (labels and rationales) are truncated at 256 tokens and generation at evaluation is capped by gen_max_len=64; neither limit is stated in the paper.
- Difference: Validation data: datasets without a valid split get a 10% train split with fixed seed 0, independent of the --run seed, while eSNLI/ANLI1 use their dev sets.
- Difference: Training-set size for subsampling is hard-coded per loader through fixed batch_size and train_batch_idxs constants (e.g. eSNLI batch_size=5500 with range(100)); SVAMP's 800/97 split comes from a fixed numpy RandomState(seed=0) permutation.
- Difference: Math accuracy is numeric equality of eval()-ed equations (NaN on parse failure) rather than string match of predicted equations.
- Difference: The SVAMP source is read from a local datasets/svamp/SVAMP.json with Body/Question/Equation keys instead of the arkilpatel/SVAMP HuggingFace dataset loaded by other loaders.
- Difference: For the ASDiv-augmented setting the code concatenates PaLM rationale/label files for both SVAMP and ASDiv; GPT-NeoX rationales are unsupported there (ASDivDatasetLoader._parse_gpt_output raises NotImplementedError).
- Difference: ANLIDatasetLoader._parse_llm_output strips the last character of the label without a try/except guard, unlike the CQA/SVAMP/eSNLI parsers which fall back to a blank string.
- Difference: The code reports only label-head accuracy at evaluation and performs one run per --run seed; the paper's mean and standard error over 4 runs is aggregated outside the repository.

## What the agent learned

- LLM rationales can be used as extra supervision in a multi-task loss, not only as labels to distil.
- Task prefixes let one small model predict a label or a rationale, so test time needs no LLM.
- The training objective combines label loss and rationale loss with a weight alpha.
- Rationale quality depends on the teacher LLM, and students inherit teacher bias.

## What it implemented

- A tiny numpy MLP with a shared trunk and separate label and 12-position rationale heads.
- The convex objective alpha*label loss + (1-alpha)*rationale loss with full-batch gradient descent.
- A 900-row synthetic XOR task with a fixed 12-token rationale and disjoint train, validation and test splits.
- Validation selection over a shared step grid for both method and baseline.

## How

- Both sides used the same rows, seeds, learning rate and step budget; only the rationale term differed.
- The best setting per side was picked on validation data and the test set was scored once per side.
- Training data was cut from 220 to 10 rows because both sides saturated at 100% accuracy.

## Results

- Method test accuracy 0.831, baseline test accuracy 0.834, gap -0.00317.
- The gap is tiny and flips sign across seeds, so the two sides are effectively tied.

| Result | Mean | Seeds 0, 1, 2 | What it means |
|:--|--:|:--|:--|
| method_test_acc | 0.831 | 0.798, 0.702, 0.993 | method's test label accuracy after validation selection, higher is better |
| baseline_test_acc | 0.834 | 0.795, 0.71, 0.998 | baseline's test label accuracy after validation selection, higher is better |
| method_val_acc | 0.844 | 0.825, 0.742, 0.967 | validation label accuracy of the method's chosen setting, higher is better |
| baseline_val_acc | 0.858 | 0.825, 0.75, 1 | validation label accuracy of the baseline's chosen setting, higher is better |
| acc_gap | -0.00317 | 0.00238, -0.00714, -0.00476 | method_test_acc - baseline_test_acc; positive means the rationale objective helped |

## What this does not say

- Do not conclude that the paper's method fails or succeeds; this tiny synthetic experiment neither confirms nor rejects the paper's numbers.
- The method was not tuned over its contracted alpha grid, so the comparison does not isolate the rationale term alone.
- The training set cut from 220 to 10 rows was an unplanned deviation from the contract.
- The rationale columns mainly supervise the latent bits while the label column is a copy of the answer, which gives a shortcut.
- The gap is about the size of seed-to-seed variation, and seed 2 is near saturation.
- Simplified: A 6->16 tanh MLP in numpy replaces the pretrained T5 student and the 540B LLM rationale extractor.
- Simplified: Rationales are a fixed 12-position deterministic encoding of intermediates instead of free-form LLM CoT text.
- Simplified: The paper's two T5 task prefixes become two output heads over a shared trunk; the convex weighting alpha*L_label + (1-alpha)*L_rationale is kept as written.
- Simplified: Scale is tiny (900 rows, 200 full-batch steps, 3 settings, one CPU core) so the whole comparison finishes in seconds.

## Checks

- 13 of 15 hidden tests pass.
- Fairness of the plan, checked before the code: it passes the 7 questions.
- Review of the comparison: 1 serious problems left, 6 found earlier and sent back.
- 7 claims about the paper and 6 about its code have an exact quote, checked by code.
- The numbers come from running the final files again in a new container, not from the model.

## Setup and cost

- task: paper, model: deepseek, search: parallel, coder: loop, thinking: code, context: summary, checker: hidden_tests, send_back: 2, language: English, budget_usd: 0.25
- US$0.043, 63 calls to the model, 687 seconds

| Stage | US$ | Seconds |
|:--|--:|--:|
| read | 0.0032 | 35 |
| look at the code | 0.0023 | 19 |
| plan | 0.0073 | 139 |
| write hidden tests | 0.0007 | 6 |
| implement | 0.0275 | 448 |
| check | 0.0018 | 29 |
| report | 0.0006 | 7 |
