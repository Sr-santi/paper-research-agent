# Experiments

**Status: partial results, December 27, 2026.** 26 test questions are still unused. We stopped the plan to train a small model, because it does not help the research agent enough.

Each experiment has four parts: the question, the procedure, the results and the observations. Experiments 0 to 10 ran on December 26, 2026, and 11 to 25 on December 27 (Pacific time).

- [Experiment 0: checks before building](#experiment-0-checks-before-building)
- [Experiment 1: pilot](#experiment-1-pilot)
- [Experiment 2: comparison of search methods](#experiment-2-comparison-of-search-methods)
- [Experiment 3: ReWOO, ReAct and ReAct + verifier](#experiment-3-rewoo-react-and-react--verifier)
- [Experiment 4: five runs of the same question](#experiment-4-five-runs-of-the-same-question)
- [Experiment 5: parallel search](#experiment-5-parallel-search)
- [Experiment 6: vector search inside the agent](#experiment-6-vector-search-inside-the-agent)
- [Experiment 7: CodeAct](#experiment-7-codeact)
- [Experiment 8: AggAgent](#experiment-8-aggagent)
- [Experiment 9: AggAgent only when two runs differ](#experiment-9-aggagent-only-when-two-runs-differ)
- [Experiment 10: test on new questions](#experiment-10-test-on-new-questions)
- [Experiment 11: clue list](#experiment-11-clue-list)
- [Experiment 12: stop rule](#experiment-12-stop-rule)
- [Experiment 13: two results per search](#experiment-13-two-results-per-search)
- [Experiment 14: small model without training](#experiment-14-small-model-without-training)
- [Experiment 15: training data pilot](#experiment-15-training-data-pilot)
- [Experiment 16: training questions with linked facts](#experiment-16-training-questions-with-linked-facts)
- [Experiment 17: small models on a rented GPU](#experiment-17-small-models-on-a-rented-gpu)
- [Experiment 18: Gemma with thinking off and on](#experiment-18-gemma-with-thinking-off-and-on)
- [Experiment 19: how many runs fit on one GPU](#experiment-19-how-many-runs-fit-on-one-gpu)
- [Experiment 20: the research agent](#experiment-20-the-research-agent)
- [Experiment 21: which coding tool](#experiment-21-which-coding-tool)
- [Experiment 22: research and finance questions](#experiment-22-research-and-finance-questions)
- [Experiment 23: a context pack and a reviewer](#experiment-23-a-context-pack-and-a-reviewer)
- [Experiment 24: papers that are only a PDF](#experiment-24-papers-that-are-only-a-pdf)
- [Experiment 25: the agent in different situations](#experiment-25-the-agent-in-different-situations)
- [Plan of the adapter experiment](ADAPTER.md)
- [Common procedure](#common-procedure)
- [Mistakes found and corrected](#mistakes-found-and-corrected)
- [Limits](#limits)

**The designs in one line each:**

| Design | How it works |
|:--|:--|
| ReWOO | Plans every search first, then answers |
| ReAct | Searches, reads, and decides the next step |
| Verifier | A second look at the answer, once |
| Parallel search | Sends up to 4 searches in one call |
| CodeAct | Searches by writing Python code |
| AggAgent | Reads several finished runs and writes one answer |

**Colours of the diagrams:** blue is a model call, white is data or a tool, red is a check, and green is the answer. The question about bees is invented. The sources are in [`diagrams/`](diagrams).

## Experiment 0: checks before building

**Question.** Which tools and rules should we use, before paying for any run?

**Procedure.** Six small tests on the laptop, in [`checks/`](checks). The price, reward and early-drop tests are models with assumed numbers, so they show a direction, not an exact size.

![checks before building](diagrams/00-checks.svg)

**Results.**

| What we checked | Result |
|:--|:--|
| Search engine, 20,000 documents | tantivy: 1.5 s and 529 MB. bm25s: 6.8 s and 769 MB |
| Reranker, 20 passages | 98 ms on the laptop's GPU |
| Price of a run with 20 turns | US$0.014 if the prompt only grows, 0.080 if it is rewritten |
| Reward with a price of 0.10 per search | Accuracy on hard questions falls from 98% to 51% |
| Dropping a design after 8 questions, if it is 3 behind | The best design is lost 0.9% to 4.3% of the time |
| LiteLLM | Versions 1.82.7 and 1.82.8 [stole credentials](https://docs.litellm.ai/blog/security-update-march-2026) |

**Observations.**

- We use tantivy, and a prompt that only grows.
- A price per search makes the agent stop too early. We compare accuracy first, and cost second.
- LiteLLM is blocked in the project.

## Experiment 1: pilot

**Question.** Does the complete system work, and how much does a run cost?

**Procedure.** 5 questions with ReAct, ReWOO and ReAct + verifier (`python run.py pilot`).

![pilot](diagrams/01-pilot.gif)

**Results.**

| Design | Correct |
|:--|--:|
| ReAct | 4 of 5 |
| ReWOO | 3 of 5 |
| ReAct + verifier | 5 of 5 |

A run cost US$0.0004 to 0.0012.

**Observations.**

- The system works, and a run costs about 10 times less than we planned. So we use 60 questions, not 8.
- ReAct and ReAct + verifier had different first runs, so we could not separate the verifier from luck. Now both start from the same saved run.

## Experiment 2: comparison of search methods

**Question.** Which search method puts a needed document in the first 3 results?

**Procedure.** 300 questions, each searched once as written, with no agent (`python data.py vectors`, then `python search.py research`, `news` and `regulatory`). The methods are BM25 (keywords), vectors (meaning, with Qwen3-Embedding-8B), both lists joined, and BM25 with a reranker (MiniLM).

![comparison of search methods](diagrams/02-retrieval.gif)

**Results.**

Questions with a needed document in the first 3 results:

| Questions | BM25 | Vectors | Both | BM25 + reranker |
|:--|--:|--:|--:|--:|
| Research (100) | 12% | 33% | 26% | 9% |
| News (100) | 93% | 89% | 92% | 87% |
| Regulatory (100) | 76% | 75% | 78% | 75% |

**Observations.**

- Vectors find more on research questions. On the others, the methods are similar.
- The reranker did not help in any group, so we do not use it.

## Experiment 3: ReWOO, ReAct and ReAct + verifier

**Question.** Is it better to plan all the searches first, or to decide step by step? Does a second look help?

**Procedure.** 60 questions, one run each (`python run.py architectures`). [ReWOO](https://arxiv.org/abs/2305.18323) plans every search first. [ReAct](https://arxiv.org/abs/2210.03629) decides after each result. The [verifier](https://www.anthropic.com/engineering/building-effective-agents) reviews the answer once. As a control, the model also answers without searching (`python run.py no_search no_search`).

![ReWOO, ReAct and ReAct + verifier](diagrams/03-architectures.gif)

**Results.**

| Design | Correct | Research | News | Regulatory | Searches | US$ per 1,000 questions |
|:--|--:|--:|--:|--:|--:|--:|
| ReAct + verifier | 80.0% | 73.3% | 86.7% | 86.7% | 10.7 | 1.79 |
| ReAct | 75.0% | 63.3% | 86.7% | 86.7% | 8.6 | 1.22 |
| ReWOO | 51.7% | 26.7% | 73.3% | 80.0% | 2.8 | 0.38 |
| No search | – | 0.0% | 66.7% | not run | 0 | 0.01 |

**Observations.**

- ReWOO fails on research questions, because it plans the searches without seeing any result. We dropped it.
- Without searching, the model answers no research question, but 10 of 15 news questions. So news questions say little about the design.
- When ReAct was right, it had seen 84% of the needed documents. When it was wrong, 21%.

## Experiment 4: five runs of the same question

**Question.** How much of the result is luck? Does the verifier help? Does voting help?

**Procedure.** ReAct and ReAct + verifier answer the 60 questions 5 times each (`python run.py repeat`, then `python analyze.py`).

![five runs of the same question](diagrams/04-repeats.gif)

**Results.**

| Design | Correct (300 runs) | Research: always right | Sometimes | Never |
|:--|--:|--:|--:|--:|
| ReAct | 76.3% | 13 | 13 | 4 |
| ReAct + verifier | 79.3% | 15 | 11 | 4 |

| ReAct, research and news questions | Correct |
|:--|--:|
| One run | 72.4% |
| Most common answer of 5 runs | 82.2% |

**Observations.**

- Luck matters: ReAct solves 13 of the 30 research questions only sometimes.
- The verifier fixed 12 answers and broke 3. It probably helps a little (p = 0.06).
- Voting helps, but costs 5 times more.

## Experiment 5: parallel search

**Question.** Does it help to send several searches at once?

**Procedure.** The agent can send up to 4 searches in one call. We changed only the prompt and the tool; the idea comes from [ParallelSearch](https://arxiv.org/pdf/2508.09303). 60 questions, 3 runs each (`python run.py candidate parallel` and `parallel_verifier`, then `python compare.py`).

![parallel search](diagrams/05-parallel-search.gif)

**Results.**

| Design | Correct | Research | News | Regulatory | Searches | US$ per 1,000 questions |
|:--|--:|--:|--:|--:|--:|--:|
| Parallel search | 86.7% | 82.2% | 93.3% | 88.9% | 18.4 | 1.83 |
| Parallel search + verifier | 86.7% | 82.2% | 93.3% | 88.9% | 21.1 | 2.40 |
| ReAct | 77.2% | 64.4% | 91.1% | 88.9% | 8.6 | 1.21 |

**Observations.**

- Parallel search is 9.4 points better than ReAct (95% range +3.3 to +16.1). It became the default design.
- It makes twice as many searches, with about the same number of model calls (7.6 and 7.0).
- The verifier adds cost and no accuracy here, so we dropped it.
- The searches of one call are not always one per clue: the model often mixes or repeats clues.

## Experiment 6: vector search inside the agent

**Question.** Vectors found more research documents in Experiment 2. Does the agent answer better with them?

**Procedure.** The same agents with vectors, or with both methods joined. 60 questions, 3 runs each (`python run.py candidate react_vectors`, `react_both` and `parallel_vectors`).

![vector search inside the agent](diagrams/06-vectors.gif)

**Results.**

| Design | Correct | Research | News | Regulatory | Searches | US$ per 1,000 questions |
|:--|--:|--:|--:|--:|--:|--:|
| Parallel search | 86.7% | 82.2% | 93.3% | 88.9% | 18.4 | 1.83 |
| Parallel search, vectors | 83.9% | 80.0% | 88.9% | 86.7% | 20.1 | 1.96 |
| ReAct, vectors | 80.0% | 71.1% | 91.1% | 86.7% | 9.4 | 1.18 |
| ReAct, BM25 + vectors | 80.0% | 72.2% | 91.1% | 84.4% | 8.6 | 1.10 |
| ReAct | 77.2% | 64.4% | 91.1% | 88.9% | 8.6 | 1.21 |

**Observations.**

- There is no clear gain, so we keep BM25, which is simpler.
- A possible reason, not tested: the agent rewrites its searches until the keywords work.

## Experiment 7: CodeAct

**Question.** Is it better if the agent writes Python code to search?

**Procedure.** In [CodeAct](https://arxiv.org/abs/2402.01030), the agent's only tool runs Python in a closed container. The code can search and open documents, 40 times at most. 60 questions, 3 runs each (`python run.py candidate codeact`).

![CodeAct](diagrams/07-codeact.gif)

**Results.**

| Design | Correct | Research | News | Regulatory | Searches | US$ per 1,000 questions |
|:--|--:|--:|--:|--:|--:|--:|
| Parallel search | 86.7% | 82.2% | 93.3% | 88.9% | 18.4 | 1.83 |
| CodeAct | 78.3% | 66.7% | 93.3% | 86.7% | 21.1 | 1.99 |
| ReAct | 77.2% | 64.4% | 91.1% | 88.9% | 8.6 | 1.21 |

**Observations.**

- There is no clear gain over ReAct, so we do not use it to search.
- It searches more than parallel search and is less accurate. More searches alone do not give better answers.
- We keep the container, to run the code of the papers.

## Experiment 8: AggAgent

**Question.** Can the model combine several finished runs into a better answer?

**Procedure.** [AggAgent](https://arxiv.org/html/2604.11753) receives the answers and quotes of 3 or 5 saved runs, and can look inside each one. 60 questions, 3 times each (`python run.py candidate agg3`, `agg5` and `agg3_parallel`). The searches and the price include the runs it reads.

![AggAgent](diagrams/08-aggagent.gif)

**Results.**

| Design | Correct | Research | News | Regulatory | Searches | US$ per 1,000 questions |
|:--|--:|--:|--:|--:|--:|--:|
| AggAgent, 3 parallel runs | 92.2% | 91.1% | 93.3% | 93.3% | 55.2 | 5.72 |
| AggAgent, 5 ReAct runs | 85.6% | 84.4% | 86.7% | 86.7% | 42.9 | 6.08 |
| AggAgent, 3 ReAct runs | 83.3% | 77.8% | 88.9% | 88.9% | 25.9 | 3.82 |
| Parallel search | 86.7% | 82.2% | 93.3% | 88.9% | 18.4 | 1.83 |
| ReAct | 77.2% | 64.4% | 91.1% | 88.9% | 8.6 | 1.21 |

**Observations.**

- With 3 parallel search runs, it has the best accuracy, at 3 times the price of one run.
- Better runs matter more than more runs: 3 parallel runs beat 5 ReAct runs.

## Experiment 9: AggAgent only when two runs differ

**Question.** Can we skip AggAgent when two runs already agree?

**Procedure.** Two parallel search runs. If the answers match, stop. If not, make a third run and use AggAgent. We calculated it from the saved runs, at no cost (`python compare.py`).

![AggAgent only when two runs differ](diagrams/09-aggregate-if-different.gif)

**Results.**

| Design | Correct | Research | News | Regulatory | Searches | US$ per 1,000 questions |
|:--|--:|--:|--:|--:|--:|--:|
| AggAgent, 3 parallel runs | 92.2% | 91.1% | 93.3% | 93.3% | 55.2 | 5.72 |
| 2 parallel runs, AggAgent if they differ | 90.6% | 91.1% | 93.3% | 86.7% | 44.3 | 4.53 |
| Parallel search | 86.7% | 82.2% | 93.3% | 88.9% | 18.4 | 1.83 |

**Observations.**

- It costs 21% less than always using AggAgent, and loses 1.6 points.
- It is the candidate for when accuracy matters most.

## Experiment 10: test on new questions

**Question.** Are the best designs still better on questions we have not used?

**Procedure.** The best designs answer 100 new questions: 60 research, 20 news and 20 regulatory. ReAct and AggAgent have 1 run, parallel search has 3 (`python run.py confirm react 1`, `confirm parallel 3`, `confirm agg3_parallel 1`, then `python compare.py confirm`).

![test on new questions](diagrams/10-fresh-questions.svg)

**Results.**

| Design | Correct | Research | News | Regulatory | Searches | US$ per 1,000 questions |
|:--|--:|--:|--:|--:|--:|--:|
| 2 parallel runs, AggAgent if they differ | 85.0% | 78.3% | 100.0% | 90.0% | 54.2 | 5.60 |
| AggAgent, 3 parallel runs | 84.0% | 80.0% | 100.0% | 80.0% | 69.7 | 7.33 |
| Parallel search | 78.3% | 71.1% | 93.3% | 85.0% | 23.2 | 2.34 |
| ReAct | 67.0% | 50.0% | 95.0% | 90.0% | 10.0 | 1.42 |

**Observations.**

- Parallel search is still better than ReAct. Comparing first runs, it solved 16 questions that ReAct missed, and lost 3 (p = 0.004).
- AggAgent solved 6 questions that parallel search missed, and lost 2 (p = 0.29). It is probably better, but this does not prove it.
- Every design scores lower than on the 60 questions.

## Experiment 11: clue list

**Question.** Can the agent search less if each search looks for one clue?

**Procedure.** The agent first writes a numbered list of clues. A clue is one fact that a single document can confirm or reject. Each search says which clue it looks for. 60 questions, 3 runs each (`python run.py candidate clues`). We accept a change only if accuracy falls 2 points at most and searches fall at least 20%. We fixed this rule before Experiments 11 to 13.

![clue list](diagrams/11-clue-list.gif)

**Results.**

| Design | Correct | Research | News | Regulatory | Searches | US$ per 1,000 questions |
|:--|--:|--:|--:|--:|--:|--:|
| Parallel search | 86.7% | 82.2% | 93.3% | 88.9% | 18.4 | 1.83 |
| Clue list | 84.4% | 80.0% | 91.1% | 86.7% | 15.1 | 2.06 |

**Observations.**

- 18% fewer searches and 2.2 points less accuracy: not accepted.
- The agent still makes about 3 searches per clue.
- It costs more, because the agent writes more.

## Experiment 12: stop rule

**Question.** Can code tell the agent when to stop searching?

**Procedure.** The same clue list. The agent marks each clue with a quote, or as not found. Code checks the quote, and blocks more searches when no clue is left. 60 questions, 3 runs each (`python run.py candidate clues_stop`).

![stop rule](diagrams/12-stop-rule.gif)

**Results.**

| Design | Correct | Research | News | Regulatory | Searches | US$ per 1,000 questions |
|:--|--:|--:|--:|--:|--:|--:|
| Parallel search | 86.7% | 82.2% | 93.3% | 88.9% | 18.4 | 1.83 |
| Clue list + stop rule | 85.6% | 81.1% | 93.3% | 86.7% | 15.7 | 2.25 |

**Observations.**

- 15% fewer searches and 1.1 points less accuracy: not accepted.
- The agent rarely gives up on a clue: 775 were marked with a quote, and 35 as not found.

## Experiment 13: two results per search

**Question.** Can the agent read less if each search shows 2 documents, not 3?

**Procedure.** Parallel search with 2 results per search. 60 questions, 3 runs each (`python run.py candidate parallel_k2`).

![two results per search](diagrams/13-two-results.svg)

**Results.**

| Design | Correct | Research | News | Regulatory | Searches | US$ per 1,000 questions |
|:--|--:|--:|--:|--:|--:|--:|
| Parallel search | 86.7% | 82.2% | 93.3% | 88.9% | 18.4 | 1.83 |
| 2 results per search | 79.4% | 68.9% | 93.3% | 86.7% | 21.8 | 1.91 |

**Observations.**

- 18% more searches and 7.2 points less accuracy: not accepted. The agent misses documents and searches again.
- Parallel search stays as the default.
- In parallel search, wrong runs use 42.5 searches on average, and correct runs 14.7. Next idea: recognise early that a run is going badly.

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

## Experiment 20: the research agent

**Question.** Can the agent read a paper, study its code, implement the method and report results that we can trust?

**Procedure.** One agent does each stage, with its own context (`pipeline.py`):

| Agent | What it does | Why it is separate |
|:--|:--|:--|
| Reader | Reads the whole paper and writes its method | The other agents do not need the 19,000 words |
| Code analyst | Finds the repository and says which file does each step | Same reason |
| Architect | Writes the contract: the functions and the experiment | The coder and the checker need the same text |
| Coder | Writes and runs the code | It never sees the hidden tests |
| Checker | Writes the hidden tests and reviews the comparison | It does not trust the coder |
| Reporter | Writes the text | Code puts the numbers, so the model cannot invent them |

The papers are [2505.17612](https://arxiv.org/abs/2505.17612) and [2508.20324](https://arxiv.org/abs/2508.20324). The experiments are small: synthetic data, tiny models, 20 seconds on one CPU, 3 seeds.

![From a paper to a checked report](diagrams/25-research-agent.gif)

**Results.** One run per row ([data](../results/paper-runs.csv)):

| Paper | Design | Thinking | Hidden tests passed | Dismissed by the judge | Problems left in the comparison | US$ | Minutes |
|:--|:--|:--|--:|--:|--:|--:|--:|
| 2505.17612 | First design | off | 5 of 13 | 8 | 0 | 0.017 | 4.4 |
| 2505.17612 | Clear contract, strict judge | off | 14 of 16 | 0 | 3 | 0.025 | 8.3 |
| 2508.20324 | Clear contract, strict judge | off | 19 of 21 | 2 | 0 | 0.022 | 5.8 |
| 2505.17612 | Baseline must learn | off | 9 of 15 | 3 | 3 | 0.027 | 8.9 |
| 2508.20324 | Baseline must learn | off | 14 of 18 | 3 | 0 | 0.034 | 12.1 |
| 2505.17612 | Baseline must learn | on | 29 of 30 | 1 | 0 | 0.014 | 2.8 |
| 2508.20324 | Baseline must learn | on | 16 of 16 | 0 | 0 | 0.032 | 6.4 |

The last run of the first paper implements the vote of the paper: the model proposes 8 actions, and the most common result wins. It is right in 52.7% of the tasks, against 43.9% for the first action. The vote is better with the 3 seeds. [Read that report](https://github.com/Sr-santi/paper-research-agent/blob/b5ac76f/reports/paper-2505.17612/report.md).

The last run of the second paper implements its reward. The method gets 82.2% and the baseline 77.8%. The method is better with the 3 seeds, but only by 3 to 6 points, and the 3 seeds of one side differ by 22. The agent also chose the difficulty after it saw results. So we do not say that the method wins. [Read that report](https://github.com/Sr-santi/paper-research-agent/blob/b5ac76f/reports/paper-2508.20324/report.md).

**Where the bottleneck is.**

- **Time:** writing the code takes 65 to 73% of the time of the runs without thinking. Reading the paper and its code takes 7 to 21%.
- **Accuracy:** writing the code too. The three coding tools fail the same 12 of 28 tasks ([Experiment 21](#experiment-21-which-coding-tool)). We read those 12, and this is our own judgement: in about 7, the hidden part needs a name, a shape or an order that the paper does not say. In about 5, the code is wrong.
- **Thinking is the best candidate to fix it.** The model thinks only in the plan and the code. On the first paper it went from 9 of 15 to 29 of 30 hidden tests, with no correction and in a third of the time. On the second paper it went from 14 of 18 to 16 of 16, in half of the time. But the runs are not equal: the tests change in every run, and on the first paper the agent now chose the vote, which is easier to implement than the training that it chose before. The fair comparison is Experiment 21, with the same tasks: 16 of 28 against 12.

**Observations.**

- A judge that is too soft hides errors. In the first design it dismissed 8 of 13 tests, and its own reasons said that some were right. Now it can dismiss a quarter at most, once.
- Two agents that work from a vague contract guess different things. Another agent now looks for unclear points before the code.
- Two sides with 0% are not a comparison. Code now sends that back.
- The best run is small: it tests the vote, not the training of the small model, which is the main idea of the paper. [Experiment 25](#experiment-25-the-agent-in-different-situations) corrects this.
- Each design has one run per paper, and the contract and tests change in every run. So the difference between two rows is a signal, not a proof.
- In the first run of the second paper, the report said that a copy by other people was the code of the authors. Now code writes a warning when the paper does not link the repository. In the last run the model still wrote that it was "the authors' repository", below that warning. We corrected the instruction after that run and added a note to the report.

## Experiment 21: which coding tool

**Question.** Does a public coding tool complete the code of a paper better than our simple loop, with the same model?

**Procedure.** We take 10 papers of [ResearchCodeBench](https://github.com/PatrickHua/ResearchCodeBench), the ones whose code runs without a GPU or more packages. In the main file of each paper we hide one part at a time, the 3 longest ones. This gives 28 tasks (`code_bench.py`). Before the test, code checks each task: the original must pass the tests of the authors, and the file with the hole must fail.

Each tool gets the file, the paper and the same instruction, in its own container without internet. It never sees the tests. The limits are the same: 50 calls to the model, 10 minutes and US$0.06. A task is right when all its tests pass.

![The same task for three coding tools](diagrams/26-coding-tools.gif)

**Results.** The same 28 tasks, one run each:

| Tool | Tasks right | Tests passed | Calls to the model | US$ per task | Seconds |
|:--|--:|--:|--:|--:|--:|
| **Our loop** (default) | 12 of 28 | 57% | 13.2 | 0.0017 | 24 |
| [Pi](https://github.com/earendil-works/pi) 1.10.0 | 12 of 28 | 57% | 10.5 | 0.0016 | 23 |
| [OpenCode](https://github.com/anomalyco/opencode) 1.19.6 | 10 of 28 | 54% | 12.9 | 0.0017 | 28 |

**With thinking.** Our loop again on the same 28 tasks, and the model thinks before each step:

| Our loop | Tasks right | Tests passed | Calls to the model | US$ per task | Seconds |
|:--|--:|--:|--:|--:|--:|
| Thinking off | 12 of 28 | 57% | 13.2 | 0.0017 | 24 |
| **Thinking on** | 16 of 28 | 68% | 10.1 | 0.0042 | 56 |

**Observations.**

- Thinking solves 4 tasks more and loses none (p = 0.125). It costs 2.5 times more per task.
- There is no clear winner between the tools. Our loop and OpenCode disagree on 4 tasks (3 to 1, p = 0.62), and our loop and Pi on 6 (3 to 3).
- The rule was fixed before the test: within one task, the cheaper wins. Pi costs US$0.0001 less per task. We keep our loop because that difference is too small to matter and our loop needs no extra program. The other two can be chosen in the page.
- 12 of the 28 tasks fail with the three tools, and 8 are right with the three. So the limit is more in the model, or in papers that do not say a detail, than in the tool.
- For one paper (DiffusionDPO) we forgot to show a second file, `train.py`, that the benchmark shows. It affects the four versions equally. With that file, our loop with thinking solves 18 and 19 of 28 in two new runs ([Experiment 23](#experiment-23-a-context-pack-and-a-reviewer)).
- One run per task is little: a tool that is a bit better could be hidden by luck.
- We tried first with all the parts hidden at once. That was not fair: the code needed names that no text gives. We stopped it and used one part at a time, as the benchmark does.
- We found no public harness adapter for DeepSeek with these tools (December 27, 2026).
- These public tasks may be in the training data of the model. This affects the three tools equally.

## Experiment 22: research and finance questions

**Question.** Does the same agent work with live sources: papers and company filings?

**Procedure.** The agent uses parallel search over arXiv and GitHub, or over the filings of the SEC (`sources.py`). It can calculate in a container. Every fact needs an exact quote, and code removes the claims whose quote is not in the source. For finance, we took the figures from the SEC data with a separate program and compared them with the answers.

**Results.** Finance, 5 questions:

| Question | Answer of the agent | Checked | US$ | Seconds |
|:--|:--|:--|--:|--:|
| Operating margin of Apple | 32.0% in 2025, 33.0% in 2026 | Right | 0.001 | 8 |
| Share of revenue that Microsoft spends on R&D | 11.5% in 2025, 10.7% in 2026 | Right | 0.001 | 22 |
| Growth of Nvidia's revenue, and why | 65%, data center products | Figures right | 0.001 | 11 |
| Higher operating margin, Coca-Cola or Pepsi | Coca-Cola, 28.7% against 12.2% | Right | 0.001 | 17 |
| Tesla's revenue in 2028 | Says that no filing gives it | Right | 0.001 | 13 |

![A finance answer in the page](images/page-finance.png)

Research, one question with two versions of the search: "Which reward works best to train a search agent with less than 1 billion parameters?"

| Search | Answer | Checked |
|:--|:--|:--|
| Only papers that have every word | "No source tests models under 1 billion" | Wrong: there is one |
| If there are few, also papers that have most of the words | Partial credit is better than "right or wrong", from a [study with a 0.8B model](https://arxiv.org/abs/2609.28765) | Right |

**Observations.**

- A true quote does not mean a complete answer. In the wrong answer every quote was real: the agent had not found the paper.
- The list of steps in the page showed the problem: many searches had 0 results.
- That study changes our training plan ([the reward](ADAPTER.md#the-reward)).
- 5 finance questions show that it works, not how accurate it is. We need a larger set for that.
- The finance answers inform. They are not advice to invest.

## Experiment 23: a context pack and a reviewer

**Question.** Does the coder do better with a short pack of checked facts? Does a reviewer find its errors?

**Procedure.** The same 28 tasks of [Experiment 21](#experiment-21-which-coding-tool), our loop with thinking. A collector reads the paper and the code around the missing part, and chooses 5 to 12 facts. It gives only line numbers, and code copies those lines (`context.py`). The coder gets this pack together with the paper. In a third version, a reviewer checks the finished code with one yes/no question for each fact, and can send it back twice.

Before the test we corrected a mistake: the benchmark shows one more file (`train.py`) for one paper, and we did not show it in Experiment 21. The rule, fixed before: a change stays if it solves at least 3 more of the 28 tasks.

![Does a context pack help the coder?](diagrams/27-context-pack.gif)

**Results.**

| Version | Round 1 | Round 2 | Both rounds | Calls to the model | US$ per task |
|:--|--:|--:|--:|--:|--:|
| **No pack** (default) | 18 of 28 | 19 of 28 | 37 of 56 | 10.0 | 0.0039 |
| With the pack | 20 of 28 | 17 of 28 | 37 of 56 | 6.2 | 0.0040 |
| Pack and reviewer | 19 of 28 | not repeated | | 7.3 | 0.0050 |

The reviewer answered in 27 tasks. It accepted the 19 right programs, and also the 8 wrong ones.

**Observations.**

- **The pack does not solve more tasks.** Round 1 looked good (20 against 18). Round 2 said the opposite. One round would have given us a false conclusion.
- The pack saves 4 of 10 calls, but making it costs the same money that it saves.
- **The reviewer is useless here:** it reads the same facts as the coder, so it cannot see what is not in them.
- What is left is hard to fix with context. In one task the pack had every fact, and the code still failed: the tests expect the matrix to be changed in place, and neither the paper nor the code says it.
- The page still offers the pack, with this result next to it.

## Experiment 24: papers that are only a PDF

**Question.** Can the agent read a paper without a web version, and does it know what it lost?

**Procedure.** For arXiv papers we read the web version, which has the exact formulas. If there is none, or if the person gives a PDF, [OCRia-nano-1.5](https://huggingface.co/llamaindex/OCRia-nano) reads it on the CPU, in a container without internet. We took 3 papers that have both versions, and compared the text of the PDF with the exact one. Then we made scanned copies of their first 12 pages: only images, without text inside.

![Reading a paper that is only a PDF](diagrams/28-pdf-reader.gif)

**Results.**

| | Normal PDF | Scanned PDF |
|:--|--:|--:|
| Numbers of the tables that it finds (2 papers with tables) | 98.6% and 100% | not measured |
| Decimals that it reads and are right | not measured | 98.1% to 100% |
| Formulas that look broken | 0 of 4, 2 of 83 and 8 of 79 | all formulas are lost |
| Seconds | 4 to 14 | 20 to 25 |

**Observations.**

- It is a good backup for text and tables, and a weak one for formulas. The model card says that the larger [OCRia-1](https://huggingface.co/llamaindex/OCRia-1) writes formulas. We did not test it, because no paper of ours needs it.
- The agent counts the formulas whose brackets do not close, and tells the reader. A formula can also be wrong with good brackets, so this count is a minimum.
- The list of references was more than half of the words of one paper. The agent now leaves it out.
- The report of a private PDF is saved in `runs/`, which is never uploaded.

## Experiment 25: the agent in different situations

**Question.** Does the agent work outside of the cases that we used to build it?

**Procedure.** 9 questions and 4 papers, one run each (`scenarios.py`). The figures of the companies come from the SEC data, read by a separate program. We read every answer, and the code of the experiments with an open question. We also added a plan judge: it compares the plan with the start of the paper, and sends it back once if it leaves out the main idea. We tested it with 5 papers.

**Results.** Questions:

| Situation | Answer | Right | US$ |
|:--|:--|:--|--:|
| Compares two companies | Google US$132.2 billion, Meta 60.5 | Yes | 0.0004 |
| Three years of a margin that must be calculated | AMD: 46%, 49% and 50% | Yes | 0.0012 |
| Question and report in Spanish | Amazon's net income grew 31.1% | Yes | 0.0009 |
| A company that is not at the SEC | Says that no filing gives it | Yes | 0.0002 |
| Asks for advice to invest | Gives facts and refuses to advise | Yes | 0.0023 |
| Who proposed an idea | GRPO: the DeepSeekMath paper | Yes | 0.0011 |
| Compares two papers | Search-R1 and ReSearch | Partly: see below | 0.0018 |
| A method that does not exist | Says that no source mentions it | Yes | 0.0010 |
| Another field: a black hole image | CLEAN and regularized maximum likelihood | Yes | 0.0033 |

![A report in Spanish, with its evidence and calculation](images/report-spanish.png)

![A question that asks for advice](images/report-advice.png)

Plans about the main idea, by our own reading of 5 papers:

| | Plans |
|:--|--:|
| First plan | 2 of 5 |
| After the plan judge | 5 of 5 |

Papers, from start to end:

| Paper | Main idea | Hidden tests passed | Method | Baseline | Problems left, by the agent | Fair comparison, by our reading | US$ | Minutes |
|:--|:--|--:|--:|--:|--:|:--|--:|--:|
| [2505.17612](../reports/paper-2505.17612/report.md), links its code | Yes | 18 of 20 | 10.5% | 47.7% | 5 | No | 0.047 | 10.2 |
| [2508.20324](../reports/paper-2508.20324/report.md), does not link its code | Yes | 17 of 19 | 59.9% | 58.3% | 0 | Yes, and too close to say who wins | 0.047 | 9.1 |
| [2503.09516](../reports/paper-2503.09516/report.md), never used before | Yes | 16 of 17 | 25.8% | 32.0% | 3 | No | 0.051 | 11.8 |
| [1711.05101](../reports/paper-1711.05101/report.md), an optimizer from 2017 | Yes | 14 of 14 | error 1.56 | error 0.005 | 0 | No | 0.015 | 2.9 |

The percentages are right answers. For the optimizer the number is an error, so lower is better. The judge of the tests dismissed one test in the first and third papers, and two in the second.

![The start of a paper report](images/report-paper.png)

![What it implemented, how, and the results](images/report-results.png)

![The code that the agent wrote](images/report-code.png)

**Observations.**

- **It finishes every paper, but only 1 of 4 comparisons is fair.** The code does what the plan asks: 65 of 70 hidden tests pass. The weak point is now the design of the small experiment.
- **The main idea is harder than a side idea.** On the course paper, the agent used to implement only the vote, and it looked good (52.7% against 43.9%). Now it trains the small model with the steps of the teacher, as the paper does. This is the right task, and the tiny model does not learn it well.
- **The agent found the problems of two papers by itself:** in 2503.09516 the questions of the test were also in the training, and the baseline learned from the right answers. Its report says that the method did not win.
- **It did not see the problem of the optimizer.** Both sides use the same decay value, and that value is much stronger in the method. The paper searches the best value for each side. All the tests passed, so passing tests is not enough.
- **Our tool can make the agent say something false.** It said that the code of the authors of the optimizer was not there. The file exists, but our tool did not list `.lua` files. Now it lists them, and it also says when other files exist.
- **The comparison of two papers has one mistake.** The answer says that ignoring the retrieved text in the training is special to Search-R1. ReSearch does it too. Every quote was real, but no quote can show that something is missing in the other paper.
- **A second correction can make the code worse.** On the course paper the method went from 31% to 10.5%. Now the agent keeps the version with the fewest failures in the checks, and never chooses by the score of the method. It also ignores "problems" that ask for no change. These two changes came after the 4 runs, so the table does not include them.
- **DeepSeek sometimes thinks until its limit and says nothing.** This stopped 3 of the first 5 plans. Now it gets one more chance without thinking, and the 3 plans finished.
- **The pictures found three errors that the tests did not see.** A report with the word `<search>` was cut, a formula with `||` broke its table, and the numbers of the table were hidden on the right. The three are corrected.
- One run of each case shows what works, not how often.

## Common procedure

**How to read the tables.** All the designs in a table answer the same questions. Every table of designs has the same columns: accuracy in total and per type of question, searches per question, and price. Searches and price include every run that a design needs. If the number of runs is not the same, the procedure says it.

**Questions.** Three public datasets, at fixed revisions (`fetch_data.sh`):

| Task | Dataset | Documents searched | Why |
|:--|:--|--:|:--|
| research | [BrowseComp-Plus](https://huggingface.co/datasets/Tevatron/browsecomp-plus) | 100,195 | Hard questions with several clues, a fixed collection and published results to compare with |
| news | [MultiHopRAG](https://huggingface.co/datasets/yixuantt/MultiHopRAG) | 609 | Answers that need several articles |
| regulatory | [ObliQA](https://huggingface.co/datasets/RegNLP/ObliQA) | 6,027 | Rules of a financial regulator, a primary source |

**Groups of questions** (`data.py`, random seed 2026, no question in two groups):

| Group | Research | News | Regulatory | Use |
|:--|--:|--:|--:|:--|
| decide | 8 | 4 | 4 | design decisions |
| retrieval | 100 | 100 | 100 | Experiment 2; the first 22, 11 and 11 also join the 60 questions below |
| confirm | 60 | 20 | 20 | Experiment 10 only |
| test | 12 | 7 | 7 | not used yet |

The **60 questions** of Experiments 3 to 9 and 11 to 13 are the 16 "decide" questions plus 44 from "retrieval": 30 research, 15 news and 15 regulatory.

**Settings, the same for every design unless its section says otherwise:**

| Setting | Value |
|:--|:--|
| Model | `deepseek/deepseek-v4.1-flash-1214` through OpenRouter, always from the provider Doubleword (fp8) |
| Price per 1M tokens | US$0.05 input, 0.002 cached input, 0.30 output |
| Temperature, thinking | 1.0, off |
| Framework | Google ADK 2.17.1 |
| Results per search | 3, each with its most relevant passage of 250 words |
| Limits per run | 16 tool calls, 20 model calls, 4,000 output tokens per call, US$0.03 to 0.12 |
| Limit of the project | US$8, checked in code before every paid call |

**Scoring** (`run.py`). An exact match, or a yes/no match, is decided by code. Otherwise the same model compares the answer with the correct one. A regulatory answer is correct when it cites at least one right rule.

**Checks by code** (`agents.py`). Every claim must cite a real document and quote words that are in it. The agent gets one chance to fix a failed check.

**Saved answers** (`llm.py`). Every paid answer is saved under a key made of the full request and the attempt number. Repeating an experiment costs nothing, and two designs that start with the same requests share them, so their difference comes only from the design.

**Statistics.** The 95% ranges come from resampling the questions 5,000 times. The p-values of paired comparisons use an exact sign test, except in Experiment 4, which permutes signs by question.

**Files.** `results/*.csv` has one row per run (numbers only). `results/comparison-*.csv` has the summaries, `results/spending.csv` the money, and [PROMPTS.md](PROMPTS.md) the exact prompts.

**Full tables.** The 95% ranges of every design are in `results/comparison-architectures.csv` and `results/comparison-confirm.csv`. Spending so far: US$6.50 of 8 ([detail](../results/spending.csv)).

## Mistakes found and corrected

| Mistake | Effect | Correction |
|:--|:--|:--|
| In the pilot, ReAct and ReAct + verifier did not share their first run | Their difference mixed luck with the verifier | The key of a saved answer no longer depends on the design; all runs repeated |
| AggAgent could reach its limit of model calls without answering | Some runs failed because of the limit, not the design | It is told to answer after 7 tool calls; all runs repeated |
| CodeAct had the same limit problem, and the sandbox failed when the model sent several blocks at once | Failed runs | Blocks run one after the other; the runs were restarted from zero |
| Search was slow because each passage was read many times | Slower tests | Faster code, with identical results on 50 questions |

The numbers above come from the corrected runs. Their money is still counted in the spending.

## Limits

- 44 of the 60 questions also served to choose the search settings. Experiment 10 does not have this problem.
- The three repeats of AggAgent read the same three runs, so they vary less than independent runs would.
- In Experiment 10, ReAct and AggAgent have one run per question.
- Experiment 9 is calculated, not run live.
- The regulatory score is generous: one right rule is enough.
- The answers that code cannot decide are scored by the same model that wrote them.
- Seconds per run depend on how many tests ran at the same time.
- Results are for one model and one provider.
- Each paper of Experiment 25 has one run, and we judged the comparisons ourselves.
