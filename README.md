# Paper research agent

An agent that reads a scientific paper, studies its public code, implements the method in Python, tests it and writes a report. It uses [Google ADK](https://github.com/google/adk-python) and DeepSeek V4.1 Flash, and one paper costs about US$0.02 to 0.05.

It also answers research questions from papers and GitHub, and finance questions from the filings of the SEC.

**Read in this order:** [results](#results) · [how it works](#how-it-works) · [methodology](#methodology) · [what we decided and why](#what-we-decided-and-why) · [limits](#limits) · [run it](#run-it) · [where everything is](#where-everything-is)

## Results

### Four papers, from start to end

| Paper | Hidden tests passed | Method | Baseline | Fair comparison, by our reading | US$ |
|:--|--:|--:|--:|:--|--:|
| [Agent distillation](reports/paper-2505.17612/report.md) (course paper) | 16 of 16 | 30.0% | 15.8% | Partly: the right action is always the same | 0.038 |
| [Search-R1](reports/paper-2503.09516/report.md) | 29 of 30 | 45.0% | 50.7% | Yes, with a small help for the method | 0.050 |
| [DGPO: distillation-guided policy optimization](reports/paper-2508.20324/report.md) | 21 of 21 | 87.1% | 87.2% | Yes | 0.030 |
| [AdamW](reports/paper-1711.05101/report.md) (an error: lower is better) | 18 of 18 | 0.407 | 0.353 | Yes | 0.016 |

![Method and baseline in the four papers, one point per seed](experiments/plots/papers.svg)

- **The agent finishes the 4 papers**, in about 3 to 22 minutes each, and the code does what the plan asks: 84 of 85 hidden tests pass.
- **Only the course paper shows a gain of the method.** In the other three the difference is too small to say who wins.
- **The design of a fair experiment was the weak point.** Before the fairness check, 1 of 4 comparisons was fair ([Experiment 26](experiments/agent.md#experiment-26-a-fairness-check)).

![Hidden tests and fair comparisons, before and after the check](experiments/plots/fairness.svg)

- These are tiny tests of the idea. They do not confirm or reject the papers, and the reports say so.
- The course paper ran with a later version of the check than the other three, because we improved the check after its first result.

### Nine questions

8 of 9 are right, for US$0.0002 to 0.003 each. They include a company without filings, a method that does not exist and a question that asks for advice to invest. The wrong one says that an idea is special to one paper, and another paper has it too. [All the reports](reports/README.md).

### An example of the report

![The start of a paper report](experiments/images/report-paper.png)

![What it implemented, how, and the results](experiments/images/report-results.png)

## How it works

![From a paper to a checked report](experiments/diagrams/25-research-agent.gif)

Each agent has its own context and gives the next one only what it needs.

| Agent | What it does | Tools | Why it is separate |
|:--|:--|:--|:--|
| Reader | Reads the whole paper: method, limits, key points with quotes | None: it gets the text | The others do not need the full paper |
| Code analyst | Finds the repository and says which file does each step | Search GitHub, list files, open a file | It opens many files that nobody else needs |
| Architect | Writes the contract: the functions and the experiment | None | The coder and the checker need the same text |
| Plan judges | Send the plan back if it leaves out the main idea, or if the comparison is not fair | None | They do not defend a plan that is not theirs |
| Coder | Writes and runs the code | Write, edit and read files, run commands in a closed container | It never sees the hidden tests |
| Checker | Writes hidden tests from the contract, then reviews the comparison | None: code runs the tests | It does not trust the coder |
| Reporter | Writes the text of the report | None: code puts the numbers | It cannot invent a result |

**Who makes sure that the implementation is correct?** Three checks, and none of them is the coder:

1. **Hidden tests**, written before the code exists.
2. **The program itself**, not a model: it runs the final files again with 3 seeds, checks every quote, and checks that no test example was seen before and that both sides had the same number of tries.
3. **A review of the comparison** by an agent with a clean context. The coder can correct its work twice, and the version with the fewest failures is delivered. The score of the method never decides.

**What can we prove?** Four rules of the program hold for every input, and [Lean](experiments/proofs/Rules.lean) checks the proofs: an accepted test example is always new, the score of the method never chooses the version, at least three quarters of the hidden tests always count, and one program never spends more than the limit. The proofs are about the rules, not about the Python code or the judgement of a model ([details](experiments/method.md#what-we-prove-with-lean)).

**Are subagents worth it?** Yes, when they separate who does the work from who checks it, or when they keep long texts out of the way. No, when the second agent reads the same facts as the first: that reviewer accepted 8 of 8 wrong programs.

## Methodology

![How we decide if a change stays](experiments/diagrams/30-procedure.svg)

1. **One question per experiment**, with a rule fixed before the test: what must happen for a change to stay.
2. **Cheap signals first.** A small test decides if a design deserves a larger one. Bad designs stop early.
3. **The same conditions.** Designs in one table answer the same questions, with the same model and limits.
4. **Fresh data at the end.** The best search designs answered 100 questions that no decision had used.
5. **We also read the results.** Passing tests does not prove that a comparison is fair, so we read every experiment by hand.
6. **What fails is also written down**, with the mistakes that we found and corrected.

The whole path, from the first check to the last experiment, is in [the procedure that we followed](experiments/README.md#the-procedure-that-we-followed). Every experiment has its question, procedure, diagram, results and observations: [index of the experiments](experiments/README.md). All the paid work has a limit of US$8 in code. We have used US$6.65, and about US$1.56 more in rented GPUs for the small models.

![Where the money went](experiments/plots/money.svg)

## What we decided and why

| Part | Decision | What we measured | Experiment |
|:--|:--|:--|:-:|
| Model | DeepSeek V4.1 Flash | 83% on 12 questions, against 58% for Qwen 9B | [14](experiments/small-model.md#experiment-14-small-model-without-training) |
| Search | Parallel: up to 4 searches in one call | 78.3% on 100 new questions, against 67.0% one by one (ReAct) | [10](experiments/search.md#experiment-10-test-on-new-questions) |
| Coding tool | Our own simple loop | 12 of 28 tasks. Pi 12, OpenCode 10 | [21](experiments/agent.md#experiment-21-which-coding-tool) |
| Thinking | Only in the plan and the code | 16 of 28 tasks, against 12 without it | [21](experiments/agent.md#experiment-21-which-coding-tool) |
| Plan judge: main idea | Yes | From 2 to 5 of 5 plans about the main idea | [25](experiments/agent.md#experiment-25-the-agent-in-different-situations) |
| Plan judge: fair comparison | Yes | From 1 to 3 of 4 fair comparisons. Hidden tests: from 65 of 70 to 88 of 89 | [26](experiments/agent.md#experiment-26-a-fairness-check) |
| PDF without web version | OCRia-nano, as a backup | It reads 98.6% to 100% of the numbers of the tables. Formulas can break | [24](experiments/agent.md#experiment-24-papers-that-are-only-a-pdf) |

![Accuracy and price of the search designs](experiments/plots/search.svg)

![Coding tasks solved with each tool](experiments/plots/coding.svg)

**What we tried and left out:**

| Idea | Why not | Experiment |
|:--|:--|:-:|
| Combine several runs (AggAgent) | 85.0% on the new questions, but it costs 2.4 times more | [10](experiments/search.md#experiment-10-test-on-new-questions) |
| Plan all the searches first (ReWOO) | 51.7%, against 75.0% for ReAct | [3](experiments/search.md#experiment-3-rewoo-react-and-react--verifier) |
| Clue list, stop rule, fewer results | They lost accuracy or did not save enough | [11 to 13](experiments/search.md#experiment-11-clue-list) |
| A pack of checked facts for the coder | 37 of 56 tasks with and without it. It stays as an option | [23](experiments/agent.md#experiment-23-a-context-pack-and-a-reviewer) |
| A reviewer that reads the same facts | It found 0 of 8 errors | [23](experiments/agent.md#experiment-23-a-context-pack-and-a-reviewer) |
| Train a small model to search | Without training the small models are worse, and search is not the weak point. Nothing was trained | [14 to 19](experiments/small-model.md) |

## Limits

- The experiments on the papers are tiny: synthetic data, small models and less than a minute on one CPU. They test the idea and do not confirm or reject the results of the paper.
- Each paper has one run per version of the agent, and we judged ourselves if each comparison is fair.
- The results are for one model and one provider.
- More: [limits of the search experiments](experiments/method.md#limits).

## Run it

```sh
uv sync --extra page
cp .env.example .env                                              # write your OpenRouter key in it
docker build -t paper-agent-box box                               # the closed container
docker build -t paper-agent-ocr -f box/ocr.Dockerfile box         # only for papers without a web version
docker build -t paper-agent-coders -f box/coders.Dockerfile box   # only for OpenCode and Pi
uv run python app.py                                              # http://127.0.0.1:7860
```

The page only answers on your computer. Each option says what we measured.

![The setup of the agent](experiments/images/page-setup.png)

Without the page: `uv run python pipeline.py input=2505.17612 budget_usd=0.40`. The choices are in `setup.toml`.

Checks without key or cost: `uv run python test_pipeline.py`. To repeat the search experiments, see [how to repeat them](experiments/method.md#repeat-the-search-experiments).

## Where everything is

| Folder | Content |
|:--|:--|
| [`reports/`](reports/README.md) | What the agent delivers: reports, code and data of each run |
| [`experiments/`](experiments/README.md) | The experiments in three groups (the agent, the search and the small model), the plots and the proofs |
| [`results/`](results/README.md) | The data of the experiments, one row per run |
| `box/` | The closed containers |

| Code of the agent | What it does |
|:--|:--|
| `pipeline.py`, `setup.toml` | The stages of the agent, and its setup |
| `sources.py` | Reads arXiv, GitHub and the SEC, and no other site |
| `agents.py` | The base of every agent, the search designs and the check of quotes |
| `coders.py`, `workspace.py` | The coding tools, and the closed container where they work |
| `llm.py` | The only place that calls the paid API: saved answers, cost and the spending limit |
| `context.py` | The pack of checked facts (an option) |
| `app.py` | The page |
| `test_pipeline.py`, `test_all.py` | Checks without network or cost |

| Code of the experiments | What it does |
|:--|:--|
| `scenarios.py` | The 9 questions and 4 papers |
| `code_bench.py` | The 28 coding tasks |
| `run.py`, `compare.py`, `analyze.py` | Run and compare the search designs |
| `data.py`, `search.py`, `sandbox.py`, `fetch_data.sh` | Their data, their search index and the container of CodeAct |
| `pilot.py`, `gpu.py`, `gpu_job.sh` | The small models |

## Safety

- The code that the agent writes runs in a container without internet, keys or files of the computer.
- Pages, papers and repositories are data: the agent never follows instructions found in them.
- Keys live only in `.env`, which git ignores. To scan for secrets before each push: `git config core.hooksPath .githooks` (needs [gitleaks](https://github.com/gitleaks/gitleaks)).
- LiteLLM is blocked in `pyproject.toml`: versions 1.82.7 and 1.82.8 [stole credentials](https://docs.litellm.ai/blog/security-update-march-2026).
