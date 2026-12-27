# Plan of the adapter experiment

**Status: plan, December 27, 2026.** Nothing here is trained yet. The measurements that support it are in [Experiments 14 to 16](EXPERIMENTS.md#experiment-14-small-model-without-training).

**Question.** Can a small model learn to find the answer with fewer searches, without losing accuracy?

## Stages

![Stages of the adapter experiment](diagrams/20-adapter-stages.gif)

1. **Data.** DeepSeek answers each training question 4 times. We keep the right runs with the fewest searches.
2. **Imitation.** Qwen learns to write the searches and answers of those runs.
3. **Reinforcement learning (RL).** Qwen tries by itself and gets a reward.
4. **Test.** Every design answers questions that the training never saw.

## Designs we compare

![Designs in the adapter test](diagrams/23-adapter-test.svg)

| Design | What it tells us |
|:--|:--|
| Qwen | The starting point |
| Qwen + imitation | What it learns from DeepSeek |
| Qwen + imitation + RL | What the reward adds |
| DeepSeek | The reference |

All of them use **parallel search**, our default design, with the same tools, prompt and limits. Only the model changes.

## The adapter

![LoRA adapter with dynamic inference](diagrams/22-adapter-layer.svg)

- **Dynamic inference:** the adapter is not joined to the model. Each layer adds its part: `y = W x + (α/r) B(A x)`.
- **Only A and B are trained.** The Qwen weights stay fixed, so we can turn the adapter off and get the original model.
- **First size:** r = 16, α = 32.

## The reward

![Reinforcement learning: one training step](diagrams/21-adapter-reward.gif)

`R = correct × (1 + 0.10 × (0.6 × S*/S + 0.4 × D*/D))`

- **correct** is 1 if the answer is right and its quotes are real. If not, R is 0. Code decides it, with no paid calls.
- **S** is the number of searches and **D** the number of different documents. S* and D* are those of the best right run of the same question. Each fraction is 1 at most.
- Being right is worth 1, and searching less adds 0.10 at most. So a wrong answer is never better than a right one.
- Time is not in the reward.
- [Harness Adapters at Scale](https://huggingface.co/blog/harness-adapters-at-scale) also uses correctness plus a tool-efficiency bonus of 0.1.
- The algorithm is GRPO: it compares several tries of the same question. The text of the documents does not count for the training, only what Qwen writes, as in [Search-R1](https://arxiv.org/abs/2503.09516).

## Questions

| Group | Questions | Use |
|:--|--:|:--|
| Training | 250 with linked facts, and the 100 of Experiment 15 | Imitation and RL |
| Validation | 40 with linked facts | When to stop training |
| Test, same type | 100 new with linked facts | Did it learn? |
| Test, other type | The 60 questions of Experiments 3 to 13 | Does it work on harder questions? |
| Final test | 26 never used | One time only, at the end |

No question is in two groups. Questions that DeepSeek answers without searching leave the training group. BrowseComp-Plus is only for testing.

## Rules, fixed before training

- **The adapter is accepted** if its accuracy rises and the 95% range is above zero, or if accuracy falls 2 points at most and searches fall at least 20%. The comparison is with Qwen without adapter, on the 100 new questions.
- **We measure** accuracy, answers with real quotes, searches, different documents, and share of documents cited. 3 runs per question.
- **RL stops** if validation accuracy falls 5 points, or if there is no gain in 3 checks in a row.

## Validations before paying for the training

| Check | Why | Passes if |
|:--|:--|:--|
| Answers without searching | The model may know the answer | Done: 24%. Those questions leave the training group |
| Untrained Qwen on linked questions | RL needs both right and wrong tries | Done: 4 of 20 have both, with 2 runs |
| Reward | A mistake here teaches the wrong thing | Wrong or invented quotes get 0, and fewer searches get more |
| Qwen 4B and 9B on the GPU | The smaller one is cheaper to train | We take the 4B if at least 20% of its questions have right and wrong tries |
| Same search on both machines | The model must train with the tools of the test | 50 searches give the same results |
| What counts for the training | The model must not learn to copy documents | Only text written by Qwen counts |
| Small training, 10 runs | Finds errors for little money | It learns the 10 runs, and with the adapter off the output is the original one |
| Speed and price | We do not know the real price yet | A measured price per 100 questions, before the full training |

## Where it runs

Hugging Face Jobs, with an L4 GPU of 24 GB at [US$0.80 per hour](https://huggingface.co/docs/hub/jobs-pricing). The search for the BrowseComp-Plus test stays on our computer, so that collection is not uploaded.

| Step | Estimate | Paid to |
|:--|--:|:--|
| Runs of 200 more training questions | US$0.65 | OpenRouter |
| Validations on the GPU | US$1 | Hugging Face |
| Imitation | US$1 | Hugging Face |
| RL | US$3 | Hugging Face |

The GPU numbers are guesses until the speed check. We do not start the full training before it.

## Risks

- **It may not work on harder questions.** The training questions come from Wikipedia. The test with the 60 questions will show it.
- **The small model may not reach DeepSeek.** The goal is to improve Qwen, not to replace DeepSeek.
- **Small differences are not proven** with 100 questions. We report the 95% range.
