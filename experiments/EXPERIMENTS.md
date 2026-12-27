# Experiments

**Status: partial results, December 27, 2026.** The final test questions are unused, and the part that reads and implements papers is not built yet.

Each experiment gives its question, the reason for it, the method, the commands, the results, and the decision. Experiments 0 to 10 ran on December 26, 2026, and 11 to 13 on December 27 (Pacific time).

- [Common procedure](#common-procedure)
- [Experiment 0: checks before building](#experiment-0-checks-before-building)
- [Experiment 1: pilot](#experiment-1-pilot)
- [Experiment 2: which search finds the evidence](#experiment-2-which-search-finds-the-evidence)
- [Experiment 3: ReWOO, ReAct and a verifier](#experiment-3-rewoo-react-and-a-verifier)
- [Experiment 4: skill or luck](#experiment-4-skill-or-luck)
- [Experiment 5: parallel search](#experiment-5-parallel-search)
- [Experiment 6: vectors inside the agent](#experiment-6-vectors-inside-the-agent)
- [Experiment 7: CodeAct](#experiment-7-codeact)
- [Experiment 8: AggAgent](#experiment-8-aggagent)
- [Experiment 9: aggregate only when two runs differ](#experiment-9-aggregate-only-when-two-runs-differ)
- [Experiment 10: check on fresh questions](#experiment-10-check-on-fresh-questions)
- [Experiments 11 to 13: fewer and more precise searches](#experiments-11-to-13-fewer-and-more-precise-searches)
- [Decisions and their reasons](#decisions-and-their-reasons)
- [Mistakes found and corrected](#mistakes-found-and-corrected)
- [Limits](#limits)

## Common procedure

Each experiment has a diagram in [`diagrams/`](diagrams), with its D2 source next to it. Blue is a model call, white is data or code, red is a check, green is kept, and dashed grey is not kept.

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

## Experiment 0: checks before building

![Six checks and what each one decided](diagrams/00-checks.svg)

**Question.** Which tools and rules should the design use, before paying for any run?

**Method and results.** Scripts in [`checks/`](checks). Except for the timings, these are models with assumed numbers: they show the direction, not the size.

| Check | Result | Decision |
|:--|:--|:--|
| Search engine: tantivy (Rust) or bm25s (Python), 20,000 synthetic documents (`bench.py`) | Index in 1.5 s and 529 MB, against 6.8 s and 769 MB | tantivy |
| Reranker MiniLM, 20 passages (`rerank.py`) | 98 ms on the laptop's GPU, 244 ms on its CPU | Fast enough to test |
| Price of a 20-turn run, at DeepSeek's own prices (`model.py`) | US$0.014 if the prompt only grows, 0.080 if it is rewritten every turn | The prompt only grows |
| Reward for fewer searches, toy model (`reward.py`, `Gate.lean`) | A price of 0.10 per search lowers hard-question accuracy from 98% to 51% | No price per search. Compare accuracy first, then cost |
| Dropping a design early, simulation (`race.py`) | With 8 questions and a gap of 3, the best design is lost 0.9% of the time if it is about 25 points better, 4.3% if about 15 points | Drop only designs that are clearly behind |
| LiteLLM | Versions 1.82.7 and 1.82.8 [stole credentials](https://docs.litellm.ai/blog/security-update-march-2026) | Not used, and blocked in `pyproject.toml` |

## Experiment 1: pilot

![The pilot and the flaw it found](diagrams/01-pilot.svg)

**Question.** Does the whole path work, and what does a run cost?

**Method.** 5 questions with ReAct, ReWOO and ReAct + verifier: `python run.py pilot`.

**Result.** It works. A run cost US$0.0004 to 0.0012, about 10 times less than planned. ReAct got 4 of 5, ReWOO 3 of 5 and ReAct + verifier 5 of 5.

**Conclusion.** These scores are not used. ReAct and ReAct + verifier had separate random first runs, so their difference said nothing about the verifier.

**Decision.** Share the saved answers between designs, and use 60 questions in place of the 8 planned, because runs are cheap.

## Experiment 2: which search finds the evidence

![Four ways to search and how often each finds a needed document](diagrams/02-retrieval.svg)

**Question.** Which search puts a needed document in the first 3 results?

**Why.** The agent cannot answer from documents it never sees.

**Method.** The question is searched as written, once, with no agent. Vectors: Qwen3-Embedding-8B; the research vectors are [published by the authors of the benchmark](https://huggingface.co/datasets/Tevatron/browsecomp-plus-indexes). "Both" joins the two lists by rank (reciprocal rank fusion). Reranker: `ms-marco-MiniLM-L-6-v2` over 20 results. Command: `python data.py vectors`, then `python search.py research` (also `news`, `regulatory`).

**Result.** Share of questions with at least one needed document in the first 3 results:

| Questions | BM25 | vectors | both | BM25 + reranker |
|:--|--:|--:|--:|--:|
| research (100) | 12% | 33% | 26% | 9% |
| news (100) | 93% | 89% | 92% | 87% |
| regulatory (100) | 76% | 75% | 78% | 75% |

**Conclusion.** The reranker did not help in any group. Vectors help on research questions, and make little difference on the others. In a one-time comparison on the 100 research questions, the first 1,024 numbers of each vector found as much as all 4,096 (33 against 34 questions).

**Decision.** Reranker off. Vectors of 1,024 numbers, to test inside the agent (Experiment 6).

## Experiment 3: ReWOO, ReAct and a verifier

![ReWOO, ReAct, and ReAct with a verifier](diagrams/03-architectures.svg)

**Question.** Should the agent plan every search first, or decide step by step? Does a second look help?

**Why these three.** [ReAct](https://arxiv.org/abs/2210.03629) is the simplest and the baseline. [ReWOO](https://arxiv.org/abs/2305.18323) makes the fewest model calls. The verifier is the [evaluator-optimizer](https://www.anthropic.com/engineering/building-effective-agents) pattern. A lead agent with specialists was left out: [a study](https://arxiv.org/html/2512.08296) found only 0.2% of improvement on BrowseComp-Plus.

**Method.** 60 questions, one run each: `python run.py architectures`. A control answers without any search: `python run.py no_search no_search`.

**Result.**

| Design | Correct | Research | News | Regulatory | Searches | US$ per run |
|:--|--:|--:|--:|--:|--:|--:|
| No search | – | 0/30 | 10/15 | – | 0 | under 0.0001 |
| ReWOO | 31/60 | 8/30 | 11/15 | 12/15 | 2.8 | 0.0004 |
| ReAct | 45/60 | 19/30 | 13/15 | 13/15 | 8.6 | 0.0012 |
| ReAct + verifier | 48/60 | 22/30 | 13/15 | 13/15 | 10.7 | 0.0018 |

ReAct solved 15 questions that ReWOO missed, and the opposite happened once (p = 0.001). When ReAct was right it had seen 84% of the needed documents; when wrong, 21%.

**Conclusion.** Planning blind fails on research questions. The research score comes from searching, not from memory. The news questions are too easy to separate designs.

**Decision.** Drop ReWOO. Improve the search step first, because that is where wrong runs differ.

## Experiment 4: skill or luck

![Five runs per question, counted and voted](diagrams/04-repeats.svg)

**Question.** Which questions are solved always, sometimes or never? Is the verifier's gain real? Does voting help?

**Method.** Four more runs per question for ReAct and ReAct + verifier, 5 in total: `python run.py repeat`, then `python analyze.py`. Output in `results/stability.txt`.

**Result.** 300 runs each:

| | Correct | Research: always, sometimes, never |
|:--|--:|:--|
| ReAct | 76.3% | 13, 13, 4 of 30 |
| ReAct + verifier | 79.3% | 15, 11, 4 of 30 |

The verifier fixed 12 answers and broke 3: +3.0 points (95% range +0.3 to +5.7, p = 0.06). On research and news, the most common of 5 ReAct answers is right 82.2% of the time, against 72.4% for one run.

**Conclusion.** The verifier probably helps a little. Almost half of the research questions depend on luck, so combining runs can help.

**Decision.** Test designs that search more broadly (5 to 7) and that combine runs (8 and 9).

## Experiment 5: parallel search

![Parallel search, step by step](diagrams/05-parallel-search.svg)

**Question.** Does searching several clues at once help?

**Why.** Research questions have several clues. [ParallelSearch](https://arxiv.org/pdf/2508.09303) trains a model to split them. Here only the prompt and the tool change.

**Method.** The tool takes up to 4 searches in one call. 60 questions, 3 runs each: `python run.py candidate parallel`, and `parallel_verifier`. Comparison: `python compare.py`.

**Result.**

| Design | Correct | Research | News | Regulatory | US$ per 1,000 questions | Points against ReAct (95% range) | Searches | Model calls |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Parallel search | 86.7% | 82.2% | 93.3% | 88.9% | 1.83 | +9.4 (+3.3 to +16.1) | 18.4 | 7.6 |
| Parallel + verifier | 86.7% | 82.2% | 93.3% | 88.9% | 2.40 | +9.4 (+3.3 to +16.1) | 21.1 | 10.4 |
| ReAct + verifier | 78.9% | 70.0% | 86.7% | 88.9% | 1.84 | +1.7 (-1.7 to +5.6) | 10.6 | 10.3 |
| ReAct | 77.2% | 64.4% | 91.1% | 88.9% | 1.21 | baseline | 8.6 | 7.0 |

**Conclusion.** The largest gain of a single run. The searches of one call are not always one per clue: the model often mixes clues or repeats one. It makes twice as many searches with about the same number of model calls. The verifier adds cost and no accuracy on top of it.

**Decision.** Parallel search becomes the default. The verifier is dropped.

## Experiment 6: vectors inside the agent

![The agent searching by meaning and by keywords](diagrams/06-vectors.svg)

**Question.** Vectors find more in one search (Experiment 2). Does the full agent answer better with them?

**Why.** In the [BrowseComp-Plus paper](https://arxiv.org/html/2508.06600v1), changing BM25 for these vectors took GPT-5 from 56% to 70%.

**Method.** `python run.py candidate react_vectors`, `react_both` and `parallel_vectors`, 3 runs each.

**Result.**

| Design | Correct | Research | News | Regulatory | US$ per 1,000 questions | Points against ReAct (95% range) |
|:--|--:|--:|--:|--:|--:|--:|
| Parallel search | 86.7% | 82.2% | 93.3% | 88.9% | 1.83 | +9.4 (+3.3 to +16.1) |
| Parallel, vectors | 83.9% | 80.0% | 88.9% | 86.7% | 1.96 | +6.7 (-1.7 to +15.6) |
| ReAct, vectors | 80.0% | 71.1% | 91.1% | 86.7% | 1.18 | +2.8 (-5.0 to +11.7) |
| ReAct, BM25 + vectors | 80.0% | 72.2% | 91.1% | 84.4% | 1.10 | +2.8 (-3.9 to +9.4) |
| ReAct | 77.2% | 64.4% | 91.1% | 88.9% | 1.21 | baseline |

**Conclusion.** No clear gain: every range includes zero. A likely reason, not tested, is that the agent rewrites its searches until keywords work.

**Decision.** Keep BM25, which is simpler and needs no paid call.

## Experiment 7: CodeAct

![The agent writing Python in a closed container](diagrams/07-codeact.svg)

**Question.** Is it better if the agent writes Python that searches, filters and combines?

**Why.** [CodeAct](https://arxiv.org/abs/2402.01030) reports fewer steps, and [a coding agent](https://arxiv.org/html/2603.20432) reached 88.5% on BrowseComp-Plus, against 72.5% for ReAct (GPT-5).

**Method.** One tool runs Python in a container with no network, no writable files, no privileges and 256 MB of memory (`sandbox.py`). The code can only call `search` and `open_doc`, 40 times at most. `python run.py candidate codeact`, 3 runs each.

**Result.**

| Design | Correct | Research | News | Regulatory | US$ per 1,000 questions | Points against ReAct (95% range) | Searches | Model calls |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Parallel search | 86.7% | 82.2% | 93.3% | 88.9% | 1.83 | +9.4 (+3.3 to +16.1) | 18.4 | 7.6 |
| CodeAct | 78.3% | 66.7% | 93.3% | 86.7% | 1.99 | +1.1 (-5.6 to +8.3) | 21.1 | 11.9 |
| ReAct | 77.2% | 64.4% | 91.1% | 88.9% | 1.21 | baseline | 8.6 | 7.0 |

**Conclusion.** No clear gain over ReAct, although it searches more than parallel search. So the number of searches alone does not explain the gain of Experiment 5.

**Decision.** Not used for search. The sandbox stays, to run the code of the papers.

## Experiment 8: AggAgent

![AggAgent reading three finished runs](diagrams/08-aggagent.svg)

**Question.** Can one more call combine several finished runs better than one run?

**Why.** [AggAgent](https://arxiv.org/html/2604.11753) reports 49% for one run and 71% after reading 8, on BrowseComp-Plus with GLM-4.7-Flash.

**Method.** The agent receives the answers, quotes and searches of the saved runs, and can look inside each run. `python run.py candidate agg3`, `agg5` and `agg3_parallel`. The price includes the runs it reads.

**Result.**

| Design | Correct | Research | News | Regulatory | US$ per 1,000 questions | Points against ReAct (95% range) |
|:--|--:|--:|--:|--:|--:|--:|
| AggAgent, 3 parallel runs | 92.2% | 91.1% | 93.3% | 93.3% | 5.72 | +15.0 (+7.8 to +23.3) |
| AggAgent, 5 runs | 85.6% | 84.4% | 86.7% | 86.7% | 6.08 | +8.3 (+1.7 to +15.6) |
| AggAgent, 3 runs | 83.3% | 77.8% | 88.9% | 88.9% | 3.82 | +6.1 (+1.7 to +10.6) |
| Parallel search | 86.7% | 82.2% | 93.3% | 88.9% | 1.83 | +9.4 (+3.3 to +16.1) |
| ReAct | 77.2% | 64.4% | 91.1% | 88.9% | 1.21 | baseline |

**Conclusion.** Better runs matter more than more runs: 3 parallel runs beat 5 ReAct runs.

**Decision.** Combine it with parallel search, and look for a cheaper way (Experiment 9).

## Experiment 9: aggregate only when two runs differ

![Two runs, and a third with AggAgent only if they differ](diagrams/09-aggregate-if-different.svg)

**Question.** Can AggAgent be skipped when two runs already agree?

**Why.** Most of the price is the runs it reads.

**Method.** Two parallel runs. If their answers match, stop. If not, a third run and AggAgent. Calculated from the saved runs of Experiments 5 and 8 (`compare.py`), with no new paid calls. Two answers match when one contains all the words of the other, or, for regulatory questions, when they cite a rule in common.

**Result.**

| Design | Correct | Research | News | Regulatory | US$ per 1,000 questions | Points against ReAct (95% range) |
|:--|--:|--:|--:|--:|--:|--:|
| AggAgent, 3 parallel runs | 92.2% | 91.1% | 93.3% | 93.3% | 5.72 | +15.0 (+7.8 to +23.3) |
| Parallel: 2 runs, AggAgent if they differ | 90.6% | 91.1% | 93.3% | 86.7% | 4.53 | +13.3 (+6.1 to +21.7) |
| react_verifier until 2 agree | 86.2% | 81.8% | 93.3% | 88.0% | 4.65 | +9.0 (+2.6 to +15.9) |
| react until 2 agree | 81.7% | 73.3% | 92.0% | 88.0% | 3.31 | +4.4 (+0.6 to +9.2) |
| Parallel search | 86.7% | 82.2% | 93.3% | 88.9% | 1.83 | +9.4 (+3.3 to +16.1) |

**Conclusion.** Nearly as accurate as always using AggAgent, for less money.

**Decision.** Candidate for the high-accuracy mode. Check it on fresh questions.

## Experiment 10: check on fresh questions

![The leaders run again on fresh questions](diagrams/10-fresh-questions.svg)

**Question.** Do the gains hold on questions that no decision has used?

**Why.** The best of 14 designs on 60 questions is partly luck.

**Method.** The 100 "confirm" questions. ReAct 1 run, parallel search 3 runs, AggAgent 1 run: `python run.py confirm react 1`, `confirm parallel 3`, `confirm agg3_parallel 1`, then `python compare.py confirm`.

**Result.**

| Design | Correct | Research | News | Regulatory | US$ per 1,000 questions | Points against ReAct (95% range) |
|:--|--:|--:|--:|--:|--:|--:|
| Parallel: 2 runs, AggAgent if they differ | 85.0% | 78.3% | 100.0% | 90.0% | 5.60 | +18.0 (+10.0 to +26.0) |
| AggAgent, 3 parallel runs | 84.0% | 80.0% | 100.0% | 80.0% | 7.33 | +17.0 (+9.0 to +25.0) |
| Parallel search | 78.3% | 71.1% | 93.3% | 85.0% | 2.34 | +11.3 (+4.7 to +18.3) |
| ReAct | 67.0% | 50.0% | 95.0% | 90.0% | 1.42 | baseline |

| First run of each design | Only the first is right | Only the second is right | p |
|:--|--:|--:|--:|
| Parallel search, ReAct | 16 | 3 | 0.004 |
| AggAgent, parallel search | 6 | 2 | 0.29 |
| AggAgent, ReAct | 19 | 2 | under 0.001 |

**Conclusion.** Parallel search beats ReAct. The gain of AggAgent over parallel search is likely, but not proven with these questions. Scores are lower than on the 60 questions for every design, which is why this check was needed.

**Decision.** Default: parallel search. High accuracy: two parallel runs, and AggAgent if they differ.

## Experiments 11 to 13: fewer and more precise searches

**Question.** Can the agent keep the accuracy of parallel search with fewer searches and fewer documents?

**Why.** In correct runs of parallel search, 3.1 of 14.7 searches brought a document that the answer cites, and 3.6 of 24.2 documents seen were cited. Also, nothing defined what a clue is: the model split the question from one line of the prompt.

**Rule, fixed before the runs.** Accept a change only if average accuracy falls 2 points at most and searches fall at least 20%. One change at a time, against the last accepted design.

**Method.** The same 60 questions, 3 runs each.

- **Experiment 11, clue list** (`python run.py candidate clues`). The agent first writes a numbered list. A clue is one fact that a single document can confirm or reject. Each search names its clue.
- **Experiment 12, clue list + stop rule** (`candidate clues_stop`). The agent settles each clue with a quote, or gives up on it. Code checks the quote, and refuses more searches when every clue is settled.
- **Experiment 13, 2 results per search** (`candidate parallel_k2`). It changes parallel search, because 11 and 12 were not accepted.

![Every search names its clue](diagrams/11-clue-list.svg)

![Code stops the search when every clue is settled](diagrams/12-stop-rule.svg)

![Two results per search against three](diagrams/13-two-results.svg)

**Result.**

| Design | Correct | Points against parallel search (95% range) | Searches | Difference in searches (95% range) | Documents seen | US$ per 1,000 questions | Accepted |
|:--|--:|--:|--:|--:|--:|--:|:--|
| Parallel search | 86.7% | reference | 18.4 | reference | 30.5 | 1.83 | – |
| Clue list | 84.4% | -2.2 (-5.0 to 0.0) | 15.1 | -3.3 (-5.1 to -1.5) | 26.3 | 2.06 | No |
| Clue list + stop rule | 85.6% | -1.1 (-4.4 to +2.2) | 15.7 | -2.7 (-4.5 to -1.0) | 28.0 | 2.25 | No |
| Parallel, 2 results | 79.4% | -7.2 (-11.7 to -3.3) | 21.8 | +3.4 (+1.2 to +5.7) | 25.1 | 1.91 | No |

Searches fell 18% in Experiment 11 and 15% in Experiment 12, and rose 18% in Experiment 13.

**What the runs show.**

- With the clue list, the agent still made about 3 searches per clue.
- The agent rarely gives up: 775 clues were settled with a quote and 35 were given up.
- Wrong runs waste the most. In parallel search they average 42.5 searches, against 14.7 in correct runs. They are 13% of the runs and 31% of the searches.
- A fixed limit is not the answer. Stopping at 20 searches would save 34% of them, but up to 22 points of accuracy (calculated from saved runs, worst case).
- With 2 results per search, the agent misses documents and searches more.

**Conclusion.** None passes the rule. The clue list does save searches, but not enough, and it costs more because the agent writes more.

**Decision.** Keep parallel search. The check on 100 new questions planned as Experiment 14 is not needed, because no new design was accepted.

## Decisions and their reasons

| Decision | Reason |
|:--|:--|
| DeepSeek V4.1 Flash | Low price, tool use and a context of 1M tokens |
| OpenRouter, one fixed provider | One key for many models. Changing provider would change the served model and lose the cached price |
| Google ADK with its own Anthropic class | Chosen for compatibility. It connects to OpenRouter without LiteLLM |
| BM25 with tantivy | Experiments 0, 2 and 6 |
| Parallel search as default | Experiments 5 and 10 |
| AggAgent only when two runs differ | Experiments 9 and 10 |
| No ReWOO, verifier, CodeAct, vectors or reranker in the agent | Experiments 2, 3, 5, 6 and 7 |
| No clue list, stop rule or 2 results per search | Experiments 11 to 13 |
| Question text never committed | BrowseComp-Plus asks not to publish it decrypted |

**Spending.** US$4.24 of 8 in all experiments ([detail](../results/spending.csv)).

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
