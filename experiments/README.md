# Experiments: guide

**Status: December 28, 2026.** The agent is finished, and a single agent did at least as well as the team ([Experiment 27](agent.md#experiment-27-new-papers-and-one-agent-against-the-team)). 26 test questions of the search are still unused.

Each experiment has four parts: the question, the procedure, the results and the observations. We started with the search, because every task needs it. Then we built the agent for papers. The numbers follow that order in time, and this page puts the agent first.

## The procedure that we followed

![How we decide if a change stays](diagrams/30-procedure.svg)

| Step | What we did | What we found | What we did next |
|:-:|:--|:--|:--|
| 1 | Checked the tools, the prices and the risks before paying (0) | A repeated prompt is 25 times cheaper than a new one | Prompts that only grow, saved answers and a limit in code |
| 2 | Compared ways of searching on 60 questions (1 to 9) | Several searches at once is better than one by one | Parallel search became the default |
| 3 | Repeated the best ones on 100 new questions (10) | The gain holds: 78.3% against 67.0% | We stopped looking for new designs |
| 4 | Tried to search less (11 to 13) | It saved little or lost accuracy | We dropped the three ideas |
| 5 | Studied if a small model could learn to search (14 to 19) | Untrained, it is worse than DeepSeek | We did not train it, because the agent failed in other stages |
| 6 | Built the agent for papers (20) | The bottleneck is writing the code | We compared coding tools and thinking |
| 7 | Tested tools, thinking, context and a reviewer on 28 tasks (21, 23) | Only thinking gives a good signal | We kept thinking and dropped the reviewer |
| 8 | Tested live questions, PDFs and 13 situations (22, 24, 25) | The code is right, but the comparisons are not fair | We added the fairness check |
| 9 | Checked the plan before the code (26) | From 1 to 3 of 4 fair comparisons, by our own reading | The check stays |
| 10 | Tried new papers, a single agent and blind readers (27) | Good experiments: 2 of 8 for the team, 4 of 8 for a single agent | The check does not hold on new papers. We say so in the results |

The pattern is always the same: find the weakest stage, change one thing there, measure, and look for the next weak stage.

## Every decision and its measurement

| Part | Decision | What we measured | Experiment |
|:--|:--|:--|:-:|
| Model | DeepSeek V4.1 Flash | 83% on 12 questions, against 58% for Qwen 9B | [14](small-model.md#experiment-14-small-model-without-training) |
| Search | Parallel: up to 4 searches in one call | 78.3% on 100 new questions, against 67.0% one by one (ReAct) | [10](search.md#experiment-10-test-on-new-questions) |
| Coding tool | Our own simple loop | 12 of 28 tasks. Pi 12, OpenCode 10 | [21](agent.md#experiment-21-which-coding-tool) |
| Thinking | Only in the plan and the code | 16 of 28 tasks, against 12 without it | [21](agent.md#experiment-21-which-coding-tool) |
| Plan judge: main idea | Yes | From 2 to 5 of 5 plans about the main idea | [25](agent.md#experiment-25-the-agent-in-different-situations) |
| Plan judge: fair comparison | It stays in the code, but it did not hold on new papers | By our reading, from 1 to 3 of 4. With blind readers, 2 of 4, and 0 of 4 new papers | [26](agent.md#experiment-26-a-fairness-check), [27](agent.md#experiment-27-new-papers-and-one-agent-against-the-team) |
| Several agents | Not justified by our data | Good experiments: 2 of 8, against 4 of 8 for a single agent that costs 29% less | [27](agent.md#experiment-27-new-papers-and-one-agent-against-the-team) |
| PDF without web version | OCRia-nano, as a backup | It reads 98.6% to 100% of the numbers of the tables. Formulas can break | [24](agent.md#experiment-24-papers-that-are-only-a-pdf) |

**What we tried and left out:**

| Idea | Why not | Experiment |
|:--|:--|:-:|
| Combine several runs (AggAgent) | 85.0% on the new questions, but it costs 2.4 times more | [10](search.md#experiment-10-test-on-new-questions) |
| Plan all the searches first (ReWOO) | 51.7%, against 75.0% for ReAct | [3](search.md#experiment-3-rewoo-react-and-react--verifier) |
| Clue list, stop rule, fewer results | They lost accuracy or did not save enough | [11 to 13](search.md#experiment-11-clue-list) |
| A pack of checked facts for the coder | 37 of 56 tasks with and without it. It stays as an option | [23](agent.md#experiment-23-a-context-pack-and-a-reviewer) |
| A reviewer that reads the same facts | It found 0 of 8 errors | [23](agent.md#experiment-23-a-context-pack-and-a-reviewer) |
| Train a small model to search | Without training the small models are worse, and search is not the weak point. Nothing was trained | [14 to 19](small-model.md) |

## 1. The research agent

From a paper to a checked report. This is the main work of the project: [agent.md](agent.md).

| # | Experiment | Question | Result |
|:-:|:--|:--|:--|
| 20 | [The research agent](agent.md#experiment-20-the-research-agent) | Can it implement a paper with results that we can trust? | With thinking, it passes 29 of 30 and 16 of 16 hidden tests on two papers. Before, 9 of 15 and 14 of 18 |
| 21 | [Which coding tool](agent.md#experiment-21-which-coding-tool) | Our loop, OpenCode or Pi? | No clear winner: 12, 10 and 12 of 28 tasks. Thinking gives 16 |
| 22 | [Research and finance questions](agent.md#experiment-22-research-and-finance-questions) | Does it work with live sources? | 5 of 5 finance questions right |
| 23 | [A context pack and a reviewer](agent.md#experiment-23-a-context-pack-and-a-reviewer) | Do checked facts help the coder? | No: 37 of 56 tasks with and without them. The reviewer found 0 of 8 errors |
| 24 | [Papers that are only a PDF](agent.md#experiment-24-papers-that-are-only-a-pdf) | Can it read a PDF or a scan? | Text and tables yes, formulas only in part |
| 25 | [The agent in different situations](agent.md#experiment-25-the-agent-in-different-situations) | Does it work outside of the cases that we used? | Questions: 8 of 9 right. Papers: 4 of 4 finished, 1 of 4 with a fair comparison |
| 26 | [A fairness check](agent.md#experiment-26-a-fairness-check) | Can the agent design a fair comparison? | From 1 to 3 of 4 by our own reading. Experiment 27 corrects it |
| 27 | [New papers, and one agent against the team](agent.md#experiment-27-new-papers-and-one-agent-against-the-team) | Does it hold on new papers? Is a team better than one agent? | No, and not in our data: 2 of 8 good experiments for the team, 4 of 8 for a single agent |

## 2. How the agent searches

Which way of searching gives the best accuracy at the lowest price. The agent uses the winner, parallel search: [search.md](search.md).

| # | Experiment | Question | Result |
|:-:|:--|:--|:--|
| 0 | [Checks before building](search.md#experiment-0-checks-before-building) | Which tools and rules, before paying? | tantivy, a prompt that only grows, no price per search |
| 1 | [Pilot](search.md#experiment-1-pilot) | Does it work, and at what cost? | Yes, for US$0.0004 to 0.0012 per run |
| 2 | [Comparison of search methods](search.md#experiment-2-comparison-of-search-methods) | Which method finds the needed documents? | Research: vectors 33%, BM25 12%. The reranker does not help |
| 3 | [ReWOO, ReAct and ReAct + verifier](search.md#experiment-3-rewoo-react-and-react--verifier) | Plan first, or step by step? | ReAct + verifier 48 of 60, ReAct 45, ReWOO 31 |
| 4 | [Five runs of the same question](search.md#experiment-4-five-runs-of-the-same-question) | How much is luck? | ReAct solves 13 of 30 research questions only sometimes |
| 5 | [Parallel search](search.md#experiment-5-parallel-search) | Several searches at once? | 86.7%, and 77.2% for ReAct. **Default design** |
| 6 | [Vector search inside the agent](search.md#experiment-6-vector-search-inside-the-agent) | Does the agent answer better with vectors? | No clear gain |
| 7 | [CodeAct](search.md#experiment-7-codeact) | Is it better to search with code? | No clear gain: 78.3% |
| 8 | [AggAgent](search.md#experiment-8-aggagent) | Can it combine finished runs? | 92.2% with 3 parallel runs |
| 9 | [AggAgent only when two runs differ](search.md#experiment-9-aggagent-only-when-two-runs-differ) | Can we skip it when two runs agree? | 90.6%, for 21% less money |
| 10 | [Test on new questions](search.md#experiment-10-test-on-new-questions) | Do the gains hold? | 2 runs with AggAgent 85%, parallel search 78.3%, ReAct 67% |
| 11 | [Clue list](search.md#experiment-11-clue-list) | Fewer searches with one clue each? | 18% fewer, 2.2 points less. Not accepted |
| 12 | [Stop rule](search.md#experiment-12-stop-rule) | Can code say when to stop? | 15% fewer, 1.1 points less. Not accepted |
| 13 | [Two results per search](search.md#experiment-13-two-results-per-search) | Can it read less? | 18% more searches, 7.2 points less. Not accepted |

## 3. Can a small model do the search?

Stopped, because DeepSeek is better and the search is not the weak point. Nothing was trained: [small-model.md](small-model.md).

| # | Experiment | Question | Result |
|:-:|:--|:--|:--|
| 14 | [Small model without training](small-model.md#experiment-14-small-model-without-training) | Can a small model search? | Same 12 questions: Qwen 9B 58%, DeepSeek 83% |
| 15 | [Training data pilot](small-model.md#experiment-15-training-data-pilot) | Are there good and bad examples? | 79 of 100 questions are useful, but too easy |
| 16 | [Training questions with linked facts](small-model.md#experiment-16-training-questions-with-linked-facts) | Are harder questions better to train? | Yes: 28% have right and wrong runs, against 9% |
| 17 | [Small models on a rented GPU](small-model.md#experiment-17-small-models-on-a-rented-gpu) | Which small model should we train? | Qwen 9B (40%) or Gemma E4B (42.5%, with 3.4 times fewer searches) |
| 18 | [Gemma with thinking off and on](small-model.md#experiment-18-gemma-with-thinking-off-and-on) | Can Gemma learn with RL? Does thinking help? | Yes: 30% of the questions have right and wrong runs. Thinking on 41.1%, off 29.2% |
| 19 | [How many runs fit on one GPU](small-model.md#experiment-19-how-many-runs-fit-on-one-gpu) | How many runs at a time give the best price? | 40: 2.5 times more work per minute than 10, at US$0.60 per 1,000 runs |

## Other files

| File | Content |
|:--|:--|
| [method.md](method.md) | The common procedure, how to repeat the search experiments, the mistakes that we corrected, and the limits |
| [PROMPTS.md](PROMPTS.md) | The exact prompts of the search designs. The prompts of the agent are in `pipeline.py` |
| [ADAPTER.md](ADAPTER.md) | The training plan that we stopped |
| [`diagrams/`](diagrams) | The diagrams and their sources (`render.sh` draws them) |
| [`plots/`](plots) | The plots. `uv run --with matplotlib==3.10.7 python experiments/plots.py` draws them from the data |
| [`proofs/`](proofs/Rules.lean) | The rules that Lean proves |
| [`recover.py`](recover.py) | Checks, from the saved data only, [what can be recovered from a run](method.md#can-a-run-be-recovered-from-what-it-saved) |
| [`images/`](images) | Pictures of the page and of the reports |
| [`checks/`](checks) | The scripts of Experiment 0 |
| [`../results/`](../results/README.md) | The data: one row per run, summaries and spending |
