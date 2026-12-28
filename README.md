# Paper research agent

A low-cost research agent built with [Google ADK](https://github.com/google/adk-python) and DeepSeek V4.1 Flash. It does three tasks:

- **Paper:** reads an arXiv paper, studies its public code, implements the method in Python, tests it and writes a report.
- **Research:** answers a question from arXiv papers and GitHub, with quotes.
- **Finance:** answers a question from the filings of a company at the SEC, with quotes and calculations.

Every design choice is measured before it stays. The procedure, data and reasons of every experiment are in [experiments/](experiments/README.md).

![From a paper to a checked report](experiments/diagrams/25-research-agent.gif)

## The page

```sh
uv sync --extra page
cp .env.example .env                                              # write your OpenRouter key in it
docker build -t paper-agent-box box                               # the closed container
docker build -t paper-agent-coders -f box/coders.Dockerfile box   # only for OpenCode and Pi
docker build -t paper-agent-ocr -f box/ocr.Dockerfile box         # only for papers without a web version
uv run python app.py                                              # http://127.0.0.1:7860
```

It only answers on your computer. Each option of the setup says what we measured.

![The setup of the agent](experiments/images/page-setup.png)

The steps show every search and what it costs:

![The steps of a research question](experiments/images/page-steps.png)

Without the page: `uv run python pipeline.py input=2505.17612 budget_usd=0.40`. The choices are in `setup.toml`.

## Results of the agent

We tested it in 13 situations, one run each ([Experiment 25](experiments/EXPERIMENTS.md#experiment-25-the-agent-in-different-situations)):

| Task | Result | US$ | Time |
|:--|:--|--:|--:|
| 9 research and finance questions | 8 right, and 1 with a mistake | 0.0002 to 0.003 each | 4 s to 2 min |
| 4 papers | The 4 finish. 65 of 70 hidden tests pass, but only 1 of 4 comparisons is fair | 0.015 to 0.051 each | 3 to 12 min |

| Paper | Hidden tests passed | Method | Baseline | Fair comparison |
|:--|--:|--:|--:|:--|
| [Agent distillation](reports/paper-2505.17612/report.md) (course paper) | 18 of 20 | 10.5% | 47.7% | No |
| [Distillation-guided policy optimization](reports/paper-2508.20324/report.md) | 17 of 19 | 59.9% | 58.3% | Yes, too close to say who wins |
| [Search-R1](reports/paper-2503.09516/report.md) | 16 of 17 | 25.8% | 32.0% | No |
| [AdamW](reports/paper-1711.05101/report.md) (lower is better) | 14 of 14 | 1.56 | 0.005 | No |

These are tiny tests of the idea, not a repetition of the papers. The report says so.

![The start of a paper report](experiments/images/report-paper.png)

![What it implemented, how, and the results](experiments/images/report-results.png)

![A finance report in Spanish](experiments/images/report-spanish.png)

More reports: [a comparison of two papers](reports/research-how-are-search-r1-and-research-different/report.md), [a method that does not exist](reports/research-what-accuracy-does-the-fluxorag-9000-method/report.md), [a question that asks for advice](reports/finance-should-i-buy-nvda-shares-now/report.md).

- **Weak point:** the design of a small and fair experiment. The code usually does what the plan asks.
- **Slowest step:** writing the code, about 70% to 90% of the time of the long runs.
- **What helped:** thinking before the plan and the code (from 12 to 16 of 28 coding tasks, one run each), and a judge that asks if the plan has the main idea of the paper (from 2 to 5 of 5 plans).
- **What did not help:** another coding tool, a pack of checked facts for the coder, and a reviewer that reads the same facts.
- An [earlier run](<https://github.com/Sr-santi/paper-research-agent/blob/b5ac76f/reports/paper-2505.17612/report.md>) of the course paper looked better (29 of 30 tests, 52.7% against 43.9%), but it only implemented a side idea of the paper.

## Results on 100 new questions

Searches and price include every run that a design needs.

The leaders, on 100 fresh questions that no decision had used (60 research, 20 news, 20 regulatory):

| Design | Correct | Research | News | Regulatory | Searches | US$ per 1,000 questions |
|:--|--:|--:|--:|--:|--:|--:|
| Two parallel search runs, AggAgent only if they differ | 85.0% | 78.3% | 100.0% | 90.0% | 54.2 | 5.60 |
| AggAgent over three parallel search runs | 84.0% | 80.0% | 100.0% | 80.0% | 69.7 | 7.33 |
| **Parallel search** (default) | 78.3% | 71.1% | 93.3% | 85.0% | 23.2 | 2.34 |
| ReAct | 67.0% | 50.0% | 95.0% | 90.0% | 10.0 | 1.42 |

- **Parallel search** splits the question and sends up to 4 searches in one call. In the first run of each, it solved 16 questions that ReAct missed and lost 3 (p = 0.004).
- **AggAgent** reads finished runs and writes one answer. Over a single parallel run it solved 6 more and lost 2 (p = 0.29), so its gain is likely but not proven here.
- The two-run design is calculated from saved runs, not run live.

![Parallel search](experiments/diagrams/05-parallel-search.gif)

## All designs, 60 questions, 3 runs each

| Design | Correct | Research | News | Regulatory | Searches | US$ per 1,000 questions | Points against ReAct (95% range) |
|:--|--:|--:|--:|--:|--:|--:|--:|
| AggAgent, 3 parallel runs | 92.2% | 91.1% | 93.3% | 93.3% | 55.2 | 5.72 | +15.0 (+7.8 to +23.3) |
| Parallel: 2 runs, AggAgent if they differ | 90.6% | 91.1% | 93.3% | 86.7% | 44.3 | 4.53 | +13.3 (+6.1 to +21.7) |
| Parallel search | 86.7% | 82.2% | 93.3% | 88.9% | 18.4 | 1.83 | +9.4 (+3.3 to +16.1) |
| Parallel + verifier | 86.7% | 82.2% | 93.3% | 88.9% | 21.1 | 2.40 | +9.4 (+3.3 to +16.1) |
| ReAct + verifier until 2 answers agree | 86.2% | 81.8% | 93.3% | 88.0% | 28.1 | 4.65 | +9.0 (+2.6 to +15.9) |
| AggAgent, 5 runs | 85.6% | 84.4% | 86.7% | 86.7% | 42.9 | 6.08 | +8.3 (+1.7 to +15.6) |
| Clue list + stop rule | 85.6% | 81.1% | 93.3% | 86.7% | 15.7 | 2.25 | +8.3 (+1.7 to +15.6) |
| Clue list | 84.4% | 80.0% | 91.1% | 86.7% | 15.1 | 2.06 | +7.2 (+1.7 to +13.9) |
| Parallel, vectors | 83.9% | 80.0% | 88.9% | 86.7% | 20.1 | 1.96 | +6.7 (-1.7 to +15.6) |
| AggAgent, 3 runs | 83.3% | 77.8% | 88.9% | 88.9% | 25.9 | 3.82 | +6.1 (+1.7 to +10.6) |
| ReAct until 2 answers agree | 81.7% | 73.3% | 92.0% | 88.0% | 24.5 | 3.31 | +4.4 (+0.6 to +9.2) |
| ReAct, vectors | 80.0% | 71.1% | 91.1% | 86.7% | 9.4 | 1.18 | +2.8 (-5.0 to +11.7) |
| ReAct, BM25 + vectors | 80.0% | 72.2% | 91.1% | 84.4% | 8.6 | 1.10 | +2.8 (-3.9 to +9.4) |
| Parallel, 2 results | 79.4% | 68.9% | 93.3% | 86.7% | 21.8 | 1.91 | +2.2 (-3.3 to +7.8) |
| ReAct + verifier | 78.9% | 70.0% | 86.7% | 88.9% | 10.6 | 1.84 | +1.7 (-1.7 to +5.6) |
| CodeAct | 78.3% | 66.7% | 93.3% | 86.7% | 21.1 | 1.99 | +1.1 (-5.6 to +8.3) |
| ReAct | 77.2% | 64.4% | 91.1% | 88.9% | 8.6 | 1.21 | baseline |

- **Searching less:** a clue list, a stop rule and 2 results per search were tested to save searches. None kept the accuracy and saved at least 20% of them ([Experiments 11 to 13](experiments/EXPERIMENTS.md#experiment-11-clue-list)).
- **CodeAct** ran 21 searches per question, more than parallel search (18), without a clear gain over ReAct. More searches alone do not explain the difference.
- **Vectors** find a needed research document in the first 3 results 33% of the time, against 12% with BM25. The full agent gained little, because it rewrites its searches.

## First round

First round: the same 60 questions for each architecture, one run per question, same model, tools and prompts per task.

| Architecture | Correct | Research | News | Regulatory | Searches | US$ per 1,000 questions |
|:--|--:|--:|--:|--:|--:|--:|
| No search (what the model already knows) | – | 0.0% | 66.7% | not run | 0 | 0.01 |
| [ReWOO](https://arxiv.org/abs/2305.18323): plan every search, then answer | 51.7% | 26.7% | 73.3% | 80.0% | 2.8 | 0.38 |
| [ReAct](https://arxiv.org/abs/2210.03629): search, read, decide the next step | 75.0% | 63.3% | 86.7% | 86.7% | 8.6 | 1.22 |
| ReAct + a verifier with a clean context | 80.0% | 73.3% | 86.7% | 86.7% | 10.7 | 1.79 |

- **ReWOO is dropped.** ReAct alone solved 15 questions that ReWOO missed; the opposite happened once (exact sign test, p = 0.001).
- **News says little here:** the model guesses 10 of 15 without reading anything.

### The two best, five runs per question

| 300 runs each | Correct | Research | News | Regulatory | Searches | US$ per 1,000 questions |
|:--|--:|--:|--:|--:|--:|--:|
| ReAct | 76.3% | 64.7% | 88.0% | 88.0% | 8.6 | 1.18 |
| ReAct + verifier | 79.3% | 70.0% | 89.3% | 88.0% | 10.5 | 1.76 |

- **The verifier probably helps.** Both start from the same saved run, so the difference is only the verifier: it fixed 12 answers and broke 3 (+3.0 points, 95% interval +0.3 to +5.7, p = 0.06 by question).
- **Research questions are where luck matters.** With ReAct, 13 of 30 are always solved, 13 sometimes and 4 never.
- **Voting works, at a price.** On research and news, the most common of 5 answers is right 82% of the time with ReAct (72% for one run) and 87% with the verifier (76% for one run), at 5 times the cost.

Limits: 44 of the 60 questions were also used to choose the search settings; a regulatory answer counts as correct when it cites at least one right rule. A separate test set stays unused until the end.

## Test of the reranker

Share of questions where the first 3 results hold a needed document, searching the question as written:

| | BM25 | BM25 + MiniLM reranker |
|:--|--:|--:|
| News (100) | 93% | 87% |
| Regulatory (100) | 76% | 75% |

## Run it

```sh
uv sync
./fetch_data.sh                    # public datasets, several GB
uv run python data.py              # builds the search indexes
uv run python test_all.py          # offline, no key and no cost
uv run python test_pipeline.py
cp .env.example .env               # write your OpenRouter key in it
uv run python run.py architectures
uv run python run.py repeat && uv run python analyze.py
uv run python data.py vectors      # about 2 cents
uv run python run.py candidate parallel
uv run python compare.py
```

| File | What it does |
|:--|:--|
| `llm.py` | The only place that calls the paid API: saved answers, cost per call, and a hard cap of US$8 |
| `search.py` | BM25 search with [tantivy](https://github.com/quickwit-oss/tantivy-py), merging copies of the same text |
| `agents.py` | The architectures, and the checks that every quote exists in its document |
| `run.py` | Runs, scores and compares |
| `analyze.py` | Stability, the verifier's effect and voting, from the saved runs |
| `compare.py` | Every design: accuracy, price and difference with ReAct |
| `pilot.py` | The small model without training, and the examples to train it |
| `gpu.py`, `gpu_job.sh` | Run open models on a rented GPU with the same agent |
| `app.py` | The page |
| `pipeline.py`, `setup.toml` | The stages of the agent and its setup |
| `sources.py` | Reads arXiv, GitHub and the SEC, and no other site |
| `coders.py`, `code_bench.py` | The three coding tools, and their comparison |
| `context.py` | The pack of checked facts (an option), and the reviewer that we tested |
| `scenarios.py` | The 13 situations of Experiment 25 |
| `workspace.py`, `box/` | The closed container where the agent writes and runs code |
| `reports/` | The reports of the agent, with their code and data |
| `sandbox.py` | Runs the model's Python in a container with no network, no files and limited memory (needs Docker) |
| `experiments/` | The register of experiments, the prompts and the early checks |
| `results/` | One row per run |

## Data and safety

- Training questions: [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa), [MuSiQue](https://huggingface.co/datasets/dgslibisey/MuSiQue), and unused ones from MultiHopRAG and ObliQA.
- Questions: [BrowseComp-Plus](https://huggingface.co/datasets/Tevatron/browsecomp-plus) (research), [MultiHopRAG](https://huggingface.co/datasets/yixuantt/MultiHopRAG) (news), [ObliQA](https://huggingface.co/datasets/RegNLP/ObliQA) (regulatory). Their text is never committed; BrowseComp-Plus asks not to publish it decrypted.
- Keys live only in `.env`, which git ignores. To scan for secrets before each push: `git config core.hooksPath .githooks` (needs [gitleaks](https://github.com/gitleaks/gitleaks)).
- LiteLLM is blocked in `pyproject.toml`: versions 1.82.7 and 1.82.8 [stole credentials](https://docs.litellm.ai/blog/security-update-march-2026).
