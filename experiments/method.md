# Common procedure, mistakes and limits

[Index of the experiments](README.md)

The common procedure is for the search experiments (0 to 19), except the model, the saved answers and the spending limit, which are the same for all.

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

**Full tables.** The 95% ranges of every design are in `results/comparison-architectures.csv` and `results/comparison-confirm.csv`. Spending so far: US$6.65 of 8 ([detail](../results/spending.csv)).

## Repeat the search experiments

```sh
uv sync
./fetch_data.sh                    # public datasets, several GB
uv run python data.py              # builds the search indexes
uv run python test_all.py          # offline, no key and no cost
cp .env.example .env               # write your OpenRouter key in it
uv run python run.py architectures
uv run python run.py repeat && uv run python analyze.py
uv run python data.py vectors      # about 2 cents
uv run python run.py candidate parallel
uv run python compare.py
```

Questions prepared for the training that we stopped: [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa), [MuSiQue](https://huggingface.co/datasets/dgslibisey/MuSiQue), and unused questions of MultiHopRAG and ObliQA. The text of the questions is never committed; BrowseComp-Plus asks not to publish it decrypted.

## What we prove with Lean

A test checks some cases. [Lean](https://lean-lang.org) checks a proof that covers all of them. We use it only for rules with an exact answer: `lean experiments/proofs/Rules.lean`.

| Rule | What the proof says | Where it is in the code |
|:--|:--|:--|
| Fairness by code | If the check passes, no test example is in the training or in the choice of settings, and both sides had the same number of tries | `unfair_data` in `pipeline.py` |
| Version that is delivered | Changing the score of the method never changes the chosen version | `best_version` in `pipeline.py` |
| Judge of the tests | At least three quarters of the hidden tests always count | `judge_tests` in `pipeline.py` |
| Limit of money | In any order of calls, one program never spends more than the limit | `_pay` in `llm.py` |

**What the proofs do not cover:**

- They are about the rules, written again in Lean. The tests check the Python code.
- The lists of examples come from the program of the coder. The reviewer checks if they are true, and it can be wrong.
- The limit of money assumes that a call never costs more than its worst case. It also covers only one program at a time: writing the proof showed us that two programs together could pass the limit, because each one reads the spending when it starts. We ran two at a time in Experiment 26, far from the limit (US$6.65 of 8).
- A plan that is fair, or a report that is right, cannot be proved. We measure that and read it.

## Can a run be recovered from what it saved?

The idea comes from the [recovery theorem](https://github.com/LispMachineLab/harness-conjugacy/blob/main/RECOVERY.md) of Ryan Kung (December 2026). It asks what must survive between two calls to recover the exact input and state. We use only the question. The theorem is about ideal machines without limits of memory or time, so it proves nothing about our agent.

`uv run python experiments/recover.py` reads the 16 saved runs (8 papers, team and single agent). It runs no experiment and calls no model.

| What we checked | Result |
|:--|--:|
| The coder's container and a new one gave exactly the same numbers, for one seed | 16 of 16 |
| The saved history leads to the same chosen version | 8 of 8 (only the team has versions) |
| The table of the report has the saved numbers | 8 of 8 (only the team writes a report) |
| `fairness.json` was saved, and passes the check again | 13 of 16 |
| Versions of the team that still have their files | 8 of 19 |

**What is lost:**

- The files of the 11 versions that were not chosen. Their numbers and problems are saved, but nobody can run them again.
- `fairness.json` in 3 runs (AdamW on both sides, and DGPO of the team). The most likely cause is that `files` in `workspace.py` skips files over 200 KB.
- The version of our own code, in all the runs. `run.json` does not say it.

Recovering a run does not say that its experiment is good: a bad experiment also gives the same numbers again.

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
- Each paper of Experiments 25 and 26 has one run per version, and we judged the comparisons ourselves.
