# Can a small model do the search?

[Index of the experiments](README.md) · [Common procedure](method.md)

Experiments 14 to 19. We stopped this line on December 27, 2026: DeepSeek is better and the research agent fails in other stages. The training plan is in [ADAPTER.md](ADAPTER.md). Nothing was trained.

- [Experiment 14: small model without training](#experiment-14-small-model-without-training)
- [Experiment 15: training data pilot](#experiment-15-training-data-pilot)
- [Experiment 16: training questions with linked facts](#experiment-16-training-questions-with-linked-facts)
- [Experiment 17: small models on a rented GPU](#experiment-17-small-models-on-a-rented-gpu)
- [Experiment 18: Gemma with thinking off and on](#experiment-18-gemma-with-thinking-off-and-on)
- [Experiment 19: how many runs fit on one GPU](#experiment-19-how-many-runs-fit-on-one-gpu)

**Colours of the diagrams:** blue is a model call, white is data or a tool, red is a check, and green is the answer. The sources are in [`diagrams/`](diagrams).

## Experiment 14: small model without training

**Question.** Can a small model write useful searches before we train it?

**Procedure.** Qwen 3.5 9B searches with the same tools as parallel search. We score its own answer, and also the answer of DeepSeek when it only reads the texts that Qwen found. Every design has 1 run of the same 12 questions: 6 research, 3 news and 3 regulatory (`python run.py small small_search`, then `python pilot.py`).

![small model without training](diagrams/14-small-model.gif)

**Results.**

| Design | Correct | Research | News | Regulatory | Searches | US$ per 1,000 questions |
|:--|--:|--:|--:|--:|--:|--:|
| DeepSeek | 83.3% | 83.3% | 100.0% | 66.7% | 19.8 | 2.19 |
| Qwen 9B | 58.3% | 50.0% | 66.7% | 66.7% | 17.7 | 14.81 |
| Qwen 9B searches, DeepSeek answers | 50.0% | 33.3% | 66.7% | 66.7% | 17.7 | 15.19 |

**Observations.**

- Qwen can use the tools and solves simple questions, but it is clearly weaker on research questions.
- DeepSeek does not help if it only reads what Qwen found. The problem is the search, not the answer.
- Through the API, Qwen costs about 7 times more per question. [Experiment 16](#experiment-16-training-questions-with-linked-facts) explains why.
- With 12 questions, this only shows a direction: one news question is 33 points. With 3 runs, DeepSeek gets 86.1%.

## Experiment 15: training data pilot

**Question.** Do repeated runs of the same question give good and bad examples to train the adapter?

**Procedure.** 100 new questions, 4 parallel search runs each: 40 from [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa) (Wikipedia), 30 regulatory and 30 news (`python data.py training`, `python run.py train`, then `python pilot.py`). A question is useful if one run is right, and another is wrong or uses at least 25% more searches. No question is in our tests, and no regulatory one shares a rule with them.

![training data pilot](diagrams/15-training-data.gif)

**Results.**

| Questions | Correct | Always right | Sometimes | Never | Useful to train | Searches, average right run | Searches, shortest right run |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Wikipedia (40) | 93.8% | 36 | 3 | 1 | 26 | 3.1 | 2.5 |
| Regulatory (30) | 93.3% | 28 | 0 | 2 | 26 | 15.8 | 11.5 |
| News (30) | 90.8% | 24 | 6 | 0 | 27 | 7.1 | 4.7 |
| All (100) | 92.8% | 88 | 9 | 3 | 79 | 8.0 | 5.8 |

**Observations.**

- 79 of the 100 questions are useful. The shortest right run uses 28% fewer searches than the average right run.
- Almost all of them teach to search less. Only 9 teach the difference between a right and a wrong answer.
- These questions are easier than the research ones, where Qwen fails. We need harder training questions.

## Experiment 16: training questions with linked facts

**Question.** Do harder questions give more examples of right and wrong runs? Can untrained Qwen solve some of them?

**Procedure.** 50 questions from [MuSiQue](https://arxiv.org/abs/2108.00573), half with 3 linked facts and half with 4, over 84,559 paragraphs. DeepSeek answers with parallel search, 4 runs each (`python run.py linked`), and once without searching. Qwen 3.5 9B answers the first 20, 2 runs each (`python run.py linked_small`, then `python pilot.py`). Each table compares the same questions with the same number of runs.

![training questions with linked facts](diagrams/16-linked-questions.gif)

**Results.**

Small or large model: the same 20 questions, 2 runs each.

| Design | Correct | 3 facts | 4 facts | Searches | US$ per 1,000 questions |
|:--|--:|--:|--:|--:|--:|
| DeepSeek | 80.0% | 90.0% | 70.0% | 18.4 | 0.83 |
| Qwen 9B | 40.0% | 35.0% | 45.0% | 23.0 | 8.92 |

With or without searching: the same 50 questions, 1 run each.

| Design | Correct | 3 facts | 4 facts | Searches | US$ per 1,000 questions |
|:--|--:|--:|--:|--:|--:|
| DeepSeek | 70.0% | 76.0% | 64.0% | 17.0 | 0.79 |
| DeepSeek without searching | 24.0% | 16.0% | 32.0% | 0 | 0.01 |

Easier or harder training questions: DeepSeek, 4 runs each.

| Questions | Correct | Always right | Sometimes | Never | Useful to train |
|:--|--:|--:|--:|--:|--:|
| Experiment 15 (100) | 92.8% | 88% | 9% | 3% | 79% |
| Linked facts (50) | 72.5% | 58% | 28% | 14% | 82% |

Why Qwen costs more: average of one run, from the first table.

| Model | Model calls | New input tokens | Repeated input tokens | Output tokens | Price per 1M: new, repeated, output | US$ for repeated input | US$ total |
|:--|--:|--:|--:|--:|--:|--:|--:|
| DeepSeek | 8.3 | 8,615 | 50,403 | 1,008 | 0.05, 0.002, 0.30 | 0.00010 | 0.00083 |
| Qwen 9B | 14.9 | 19,392 | 93,402 | 1,002 | 0.085, 0.0765, 0.125 | 0.00715 | 0.00892 |

**Observations.**

- 28% of these questions have right and wrong runs, against 9% in Experiment 15. We use them to train.
- Untrained Qwen gets half of what DeepSeek gets, and has right and wrong runs on 4 of 20 questions. So there is something to learn, and RL has examples to compare.
- DeepSeek knows 24% of the answers without searching. Those questions leave the training group.
- Qwen costs about 11 times more, and most of it is the price, not the size of the model. An agent sends its whole history again in every call. Our DeepSeek provider charges 0.002 per 1M repeated tokens, and our Qwen provider 0.0765, 38 times more. That line is 80% of the cost of Qwen.
- Qwen also makes more calls, so it reads 1.9 times more tokens. With the prices of DeepSeek, its runs would cost 1.8 times more, not 11.
- On our own GPU we pay per hour, not per token, so this price does not apply to the training.
- The next step is the [adapter experiment](ADAPTER.md).

## Experiment 17: small models on a rented GPU

**Question.** Which small model should we train? Does a model that was already trained with RL to search do better with our tools?

**Procedure.** Small models answer the first 20 questions of Experiment 16, 2 runs each, on a rented A10G GPU of Hugging Face (`python gpu.py pack`, the job runs `gpu_job.sh`, then `python gpu.py score gpu_out`). The agent, tools, prompt and limits are those of parallel search. Qwen 3.5 9B and DeepSeek come from Experiment 16, through the API.

![small models on a rented GPU](diagrams/17-small-models.gif)

**Results.**

The same 20 questions, 2 runs each, thinking off:

| Design | Correct | 3 facts | 4 facts | Runs without an answer | Questions with right and wrong runs | Searches |
|:--|--:|--:|--:|--:|--:|--:|
| DeepSeek (reference) | 80.0% | 90.0% | 70.0% | 0 of 40 | 2 of 20 | 18.4 |
| Gemma 4 E4B | 42.5% | 55.0% | 30.0% | 2 of 40 | 3 of 20 | 6.7 |
| Qwen 3.5 9B | 40.0% | 35.0% | 45.0% | 0 of 40 | 4 of 20 | 23.0 |
| Qwen 3.5 4B | 27.5% | 20.0% | 35.0% | 26 of 40 | 5 of 20 | 28.6 |

Thinking on, only the 13 runs that both models finished:

| Design | Correct |
|:--|--:|
| Qwen 3.5 4B | 6 of 13 |
| DR-Tulu2 4B (Qwen 3.5 4B after RL) | 4 of 13 |

**Observations.**

- Gemma E4B and Qwen 9B have about the same accuracy. The difference is 2.5 points (95% range -17.5 to +22.5). Gemma makes 3.4 times fewer searches.
- Gemma is 15 points above Qwen 4B, but 20 questions do not prove it (95% range -7.5 to +37.5).
- Qwen 4B does not know when to stop: 24 of 40 runs reach the limit of 20 model calls without an answer.
- With the rule we fixed before (right and wrong runs on at least 20% of the questions), Qwen 9B is the choice. Gemma has 15%, one question less than it needs.
- The test with thinking is not complete: the jobs were cut, because the waiting time counts in the time limit of a job. DR-Tulu2 was trained with up to 150 tool calls, and we allow 16. So this does not say if its training was good.
- The GPU cost about US$0.89, calculated from the time that the jobs ran. It is not in the US$8 of the API.

## Experiment 18: Gemma with thinking off and on

**Question.** Does Gemma E4B have enough questions with right and wrong runs to learn with RL? Does thinking help it?

**Procedure.** Gemma answers the other 30 questions of Experiment 16, 4 runs each, first with thinking off and then on. The rest is the same as in Experiment 17. The rule was fixed before the test: we train Gemma if at least 20% of the questions have right and wrong runs, and Qwen 9B if not.

![Gemma with thinking off and on](diagrams/18-gemma-thinking.gif)

**Results.** The same 30 questions:

| Design | Runs | Correct | 3 facts | 4 facts | Runs without an answer | Questions with right and wrong runs | Searches |
|:--|--:|--:|--:|--:|--:|--:|--:|
| DeepSeek (reference) | 120 | 66.7% | 65% | 68% | 0 | 8 of 30 | 17.2 |
| Gemma E4B, thinking on | 107 | 41.1% | 38% | 44% | 1 | 10 of 30 | 5.3 |
| Gemma E4B, thinking off | 120 | 29.2% | 25% | 33% | 25 | 9 of 30 | 4.9 |

**Observations.**

- Gemma passes the rule: 9 of 30 questions (30%) have right and wrong runs with thinking off. We train Gemma E4B.
- Thinking on is better by 10.6 points (95% range 3.1 to 18.3), on the 107 runs that both have. The job ended before the last 13 runs with thinking.
- With thinking off, 25 of 120 runs end with an empty reply of the model. This is part of the difference, and a new try may fix it without training.
- Gemma searches 3.5 times less than DeepSeek. It may stop too early, so the reward must not push it to search even less at first.
- These 30 questions are harder than the first 20: DeepSeek falls from 80.0% to 66.7%.
- The server worked on only 10 runs at a time and used about 12% of the memory for the cache. The next jobs can do more at once.
- The GPU cost about US$0.38, calculated from the time that the job ran.

## Experiment 19: how many runs fit on one GPU

**Question.** How many runs should work at the same time, to finish more work for the same price? Does trying again fix the empty replies of Gemma?

**Procedure.** Gemma E4B, with thinking off, answers with 10, 40 and 80 runs at a time on the same A10G GPU. Every level has 4 runs per question, as in RL, and starts with an empty cache. If a reply is empty, the agent asks again, twice at most (`python gpu.py speed gemma_e4b`).

![How many runs fit on one GPU](diagrams/19-runs-at-a-time.gif)

**Results.**

| Runs at a time | Runs finished | Runs per minute | US$ per 1,000 runs | Seconds per run | Tokens written per second | Cache in use | Text reused from the cache |
|:--|--:|--:|--:|--:|--:|--:|--:|
| 10 | 40 of 40 | 11.3 | 1.48 | 47 | 336 | 12% | 67% |
| **40** | 120 of 120 | **27.8** | **0.60** | 70 | **753** | 47% | 65% |
| 80 | 89 of 160 | 21.0 | 0.79 | 122 | 656 | 96% | 32% |

The price does not include loading the model: 4.6 minutes, about US$0.08 per job.

Trying again, on the same 30 questions with 4 runs each:

| Design | Correct | Runs without an answer | Questions with right and wrong runs |
|:--|--:|--:|--:|
| Without trying again (Experiment 18) | 29.2% | 25 of 120 | 9 of 30 |
| Trying again | 35.0% | 5 of 120 | 7 of 30 |

**Observations.**

- 40 runs at a time finish 2.5 times more work per minute than 10, and each run costs 59% less.
- With 80, the cache is full. The GPU loses text that it could reuse and has to read it again, so it writes less per second than with 40.
- The job ended before it finished the level of 80, and before a level of 20. So the runs per minute of 80 are approximate. The best number may be between 40 and 80.
- "GPU at 100%" does not say that the GPU is well used: it was 100% with 10 runs and with 40.
- Trying again removes most of the empty replies. Accuracy goes up 5.8 points, but 30 questions do not prove it (95% range -1.7 to +14.2).
- Gemma still passes the rule to learn with RL: 7 of 30 questions (23%).
- The GPU cost about US$0.29, calculated from the time that the job ran.
