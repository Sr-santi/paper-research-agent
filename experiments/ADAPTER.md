# Plan of the adapter experiment

**Stopped on December 27, 2026.** We measured that DeepSeek is better than the small models, and the research agent fails in other stages. This page stays as a record.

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

## Which small model

The model must have open weights, fit on one cheap GPU, and use our tools. We checked the model cards and files on December 27, 2026.

| Model | Size of the files | License | Tools in its chat format | Decision |
|:--|--:|:--|:--|:--|
| [Qwen 3.5 4B](https://huggingface.co/Qwen/Qwen3.5-4B) | 9.3 GB | Apache 2.0 | Yes | Compare |
| [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it) | 16.0 GB | Apache 2.0 | Yes | Compare |
| [Qwen 3.5 9B](https://huggingface.co/Qwen/Qwen3.5-9B) | 19.3 GB | Apache 2.0 | Yes | Compare |
| [Gemma 4 12B](https://huggingface.co/google/gemma-4-12B-it) | 23.9 GB | Apache 2.0 | Yes | Only if the small ones fail: it needs compression on a 24 GB GPU |
| [Granite 4.2 8B](https://huggingface.co/ibm-granite/granite-4.2-8b) | 17.6 GB | Apache 2.0 | Yes | Backup: the page of [training formats](https://huggingface.co/docs/trl/main/en/chat_templates) of our library does not name it |
| [DR-Tulu2 4B](https://huggingface.co/allenai/DR-Tulu2-4B) | 9.1 GB | Apache 2.0 | Yes | Reference: it is Qwen 3.5 4B, already trained with RL to search |

**Why not the others.** The smallest versions of DeepSeek, Kimi and GLM that can use tools are too big to train on one 24 GB GPU:

| Model | Parameters | Size of the files | Compressed |
|:--|--:|--:|--:|
| [DeepSeek V4 Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) | 284B | 160 GB | [83 GB](https://huggingface.co/unsloth/DeepSeek-V4-Flash-GGUF) |
| [DeepSeek V4.1 Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), our reference | 763B | 510 GB | [233 GB](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) |
| [Kimi Linear](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct) | 48B | 98 GB | about 25 GB (estimate, 4 bits) |
| [GLM 4.7 Flash](https://huggingface.co/zai-org/GLM-4.7-Flash) | 31B | 62 GB | about 16 GB (estimate, 4 bits). It could answer on this GPU, but leaves little memory to train |

The small DeepSeek R1 models (1.5B to 70B) are Qwen or Llama models trained with DeepSeek answers. The ones we checked have no tools in their chat format.

**How we choose.** The three models marked "Compare" answer the 20 questions of Experiment 16, 2 runs each, on the same GPU (`gpu.py`), before any training. We keep those with right and wrong runs on at least 20% of the questions, and take the most accurate. If two are within 10 points, we take the smaller one. DR-Tulu2 was trained with thinking on, so we compare it with Qwen 4B, also with thinking on. The difference shows what RL gave to the same model, with our tools.

**Result ([Experiment 17](EXPERIMENTS.md#experiment-17-small-models-on-a-rented-gpu)).** The rule gives Qwen 9B. Gemma E4B has the same accuracy with 3.4 times fewer searches, but misses the rule by one question. So we tested Gemma with 30 new questions and 4 runs each, as in RL ([Experiment 18](EXPERIMENTS.md#experiment-18-gemma-with-thinking-off-and-on)): 30% of them have right and wrong runs. **We train Gemma E4B.**

In this plan, "Qwen" means the chosen model.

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
- **Change to test first:** a very small model is rarely right, so "right or wrong" gives almost no signal. A [study from September 2026](https://arxiv.org/abs/2609.28765) trained Qwen 0.8B to search with GRPO and compared three rewards, 3 times each. "Right or wrong" was the worst in all of them. **Partial credit** worked better: F1, the share of words that the answer and the correct answer have in common. Our own agent found this paper ([Experiment 22](EXPERIMENTS.md#experiment-22-research-and-finance-questions)).
- So the first training will compare `R = F1` with `R = correct`, both with real quotes and without the bonus for fewer searches. The same study cites another one where F1 alone made larger models stop answering, so we will watch the empty answers.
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

## Closed loops

**When the agent answers.** It searches, reads, and gives an answer with quotes. Code checks that each quote is in its document. If a quote fails, the agent gets the error and corrects the answer once. This loop already works, and it is the same one in training.

**When the model trains.** Every few steps we stop, measure on the validation questions, and decide: continue, change something, or go back to the last good adapter. We change one thing at a time.

| We measure | Healthy | Alarm | What we do |
|:--|:--|:--|:--|
| **Validation accuracy** | Goes up or stays | Falls 5 points | Stop, go back to the best adapter |
| **Reward**, and accuracy inside it | Both go up | Reward up, accuracy flat | The model only learned to search less: lower the bonus |
| **Searches and documents per question** | Fall slowly | Fall fast, with accuracy | It stops too early: lower the bonus |
| **Answers with real quotes** | Goes up | Falls | Read 10 runs by hand: it may be cheating the check |
| **Questions with equal rewards in all tries** | Under half | Over 80% | Nothing to compare: change to harder or easier questions |
| **Entropy** (how much the model doubts) | Falls slowly | Close to 0 early | It always writes the same: lower the learning rate |
| **Entropy and length of the runs, together** | Both change slowly | Entropy goes up and the runs get much shorter | The model is breaking: stop, go back to the last good adapter, lower the learning rate. [Explained below](#entropy-with-an-example) |
| **KL** (distance from the starting model) | Small and stable | Jumps | Lower the learning rate |
| **Size of the gradient** | Stable | Jumps, or is not a number | Stop, lower the learning rate |
| **Runs without an answer** | Falls | Goes up | The model does not know when to stop: more short examples in the imitation |
| **Cut answers and failed tool calls** | Close to 0 | Over 5% | Fix the limits or the format before continuing |
| **Learning rate** | Follows its plan | – | Shown to explain the other lines |
| **Imitation loss**, in training and validation | Both fall | Validation goes up | It memorizes: stop the imitation |
| **Cache in use and text reused** | Under 80%, and over 60% reused | Cache near 100%, less text reused | Fewer runs at a time |
| **GPU minutes and US$** | Inside the budget | Over the limit | The job stops by itself |

In RL the loss is not a sign of progress by itself: it can go up while the model improves. So accuracy and reward decide, and the loss only helps to find errors. The limits in this table are starting points, and we will adjust them with the small training of 10 runs.

### The metrics in simple words

| Metric | What it is | Think of it as |
|:--|:--|:--|
| **Reward** | The points of each try | The grade of an exam |
| **Validation accuracy** | Right answers on questions that are not in the training | An exam with new questions |
| **Loss** | The number that the training tries to make smaller | How wrong the model is, during imitation |
| **Learning rate** | How big each change of the adapter is | The size of your steps: too small is slow, too big and you fall |
| **Gradient** | The direction and strength of the next change | How hard you are pushed at each step |
| **KL** | How different the model is from where it started | The distance from home |
| **Entropy** | How much the model doubts when it chooses the next word | Sure of the way, or lost |

### Entropy, with an example

The model writes one word at a time. Before each word, it gives a probability to each option. Imagine that it has 4 options for the next search word:

| The model is | Probabilities | Entropy |
|:--|:--|--:|
| Very sure | 97%, 1%, 1%, 1% | 0.17 (low) |
| Lost: all look the same | 25%, 25%, 25%, 25% | 1.39 (high) |

![Reading the health of a training](diagrams/24-training-health.gif)

During a good training, entropy falls slowly: the model learns which searches work, so it doubts less. It can go wrong in two ways:

| | It gets stuck | It breaks |
|:--|:--|:--|
| **Entropy** | Falls to almost 0, too early | Goes up |
| **Length of the runs** | Normal | Gets much shorter |
| **What happens** | The 4 tries of a question are the same, so there is nothing to compare and it stops learning | It forgets how to work: it writes almost at random and stops before it finds the answer |
| **Example** | It always searches "museum architect", for any question | It makes one strange search and answers anything |
| **Usual cause** | It learned one habit too fast | The changes were too big: a high learning rate |

**Why we look at both together.** Short runs alone can be good: we want fewer searches. High entropy alone can be normal at the start. But if entropy goes up **and** the runs get much shorter, the model is not more efficient, it is breaking. Accuracy confirms it: it stays or goes up in a good training, and falls when the model breaks.

**It happened to others.** In [Harness Adapters at Scale](https://huggingface.co/blog/harness-adapters-at-scale), with a learning rate of 1e-4 the runs went from 18 turns to 6 while entropy went up. With 5e-5 the training improved first, and became unstable later. They used 2e-5. We start with 2e-5 too.

### Thinking off and on

We train with thinking off, because the runs are shorter and cheaper. We test with thinking off and on. In the same article, adapters trained with thinking off also helped with thinking on: from 55.5% to 63.5%, average of 6 tests.

**Efficiency.** We also report the accuracy points gained per GPU hour. We do not assume that less computing means a smaller gain: we measure it. Our possible advantages are a narrow task, the same tools in training and test, a start by imitation, and questions chosen because they have right and wrong runs.

## Where the results are saved

| What | Where |
|:--|:--|
| Code, plan, tables, plots, metrics of every step (CSV) | This repository |
| Adapter, with its model card | Hugging Face, model repository. The card links to the commit that made it |
| Training runs that we imitate | Hugging Face, dataset repository, if the licenses of the sources allow it |
| Live metrics while it trains | [Trackio](https://huggingface.co/docs/trl/main/en/trackio_integration), then copied here as CSV |
| Raw files of each job | Hugging Face bucket, temporary |

Each result keeps the commit, model version, settings, seed and job number, so it can be repeated.

## Validations before paying for the training

| Check | Why | Passes if |
|:--|:--|:--|
| Answers without searching | The model may know the answer | Done: 24%. Those questions leave the training group |
| Untrained Qwen on linked questions | RL needs both right and wrong tries | Done: 4 of 20 have both, with 2 runs |
| Reward | A mistake here teaches the wrong thing | Wrong or invented quotes get 0, and fewer searches get more |
| Qwen 4B, Qwen 9B and Gemma E4B on the GPU | The first choice was not compared with others | [The rule above](#which-small-model) gives one model |
| Same search on both machines | The model must train with the tools of the test | 50 searches give the same results |
| What counts for the training | The model must not learn to copy documents | Only text written by Qwen counts |
| Small training, 10 runs | Finds errors for little money | It learns the 10 runs, and with the adapter off the output is the original one |
| Runs at a time | More runs together cost less, until the cache is full | Done: 40 ([Experiment 19](EXPERIMENTS.md#experiment-19-how-many-runs-fit-on-one-gpu)). In training the same GPU may also hold the training, so we measure again |
| Speed and price | We do not know the real price of the training yet | A measured price per 100 questions, before the full training |

## Where it runs

Hugging Face Jobs, with an A10G GPU of 24 GB at [US$1.00 per hour](https://huggingface.co/docs/hub/jobs-pricing). The search for the BrowseComp-Plus test stays on our computer, so that collection is not uploaded.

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
