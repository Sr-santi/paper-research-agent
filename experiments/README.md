# Experiments: guide

**Status: partial results, December 27, 2026.** The final test questions are unused, and the part that reads and implements papers is not built yet.

A research agent receives a question, searches a collection of documents and answers with quotes. The experiments look for the design that is most accurate at the lowest price.

| # | Question | Result | Decision |
|:-:|:--|:--|:--|
| [0](EXPERIMENTS.md#experiment-0-checks-before-building) | Which tools and rules, before paying? | A price per search makes the agent stop too early | tantivy, a prompt that only grows, accuracy before cost |
| [1](EXPERIMENTS.md#experiment-1-pilot) | Does it work, and at what cost? | US$0.0004 to 0.0012 per run | 60 questions in place of 8 |
| [2](EXPERIMENTS.md#experiment-2-which-search-finds-the-evidence) | Which search finds the evidence? | Vectors win on research (33% against 12%); the reranker does not help | No reranker |
| [3](EXPERIMENTS.md#experiment-3-rewoo-react-and-a-verifier) | Plan first or step by step? | ReWOO 31 of 60, ReAct 45 | Drop ReWOO |
| [4](EXPERIMENTS.md#experiment-4-skill-or-luck) | Skill or luck? | 13 of 30 research questions are solved only sometimes | Test broader search and combined runs |
| [5](EXPERIMENTS.md#experiment-5-parallel-search) | Several searches at once? | 86.7%, against 77.2% for ReAct | **Default design** |
| [6](EXPERIMENTS.md#experiment-6-vectors-inside-the-agent) | Vectors inside the agent? | No clear gain | Keep BM25 |
| [7](EXPERIMENTS.md#experiment-7-codeact) | An agent that writes code? | No clear gain (78.3%) | Not for search |
| [8](EXPERIMENTS.md#experiment-8-aggagent) | Combine finished runs? | 92.2% with 3 parallel runs | Keep, find a cheaper way |
| [9](EXPERIMENTS.md#experiment-9-aggregate-only-when-two-runs-differ) | Combine only when two runs differ? | 90.6%, for 21% less money | High-accuracy mode |
| [10](EXPERIMENTS.md#experiment-10-check-on-fresh-questions) | Do the gains hold on fresh questions? | 85%, 78.3% and 67% (ReAct) | Yes for parallel search; likely for AggAgent |
| [11 to 13](EXPERIMENTS.md#experiments-11-to-13-fewer-and-more-precise-searches) | Can it search less with the same accuracy? | Clue list: 18% fewer searches, 2.2 points less. Stop rule: 15% fewer, 1.1 less. 2 results: more searches, 7.2 less | None accepted, keep parallel search |

| File | Content |
|:--|:--|
| [EXPERIMENTS.md](EXPERIMENTS.md) | Procedure, commands, results, reasons, mistakes and limits |
| [PROMPTS.md](PROMPTS.md) | The exact prompts |
| [`checks/`](checks) | The scripts of Experiment 0 |
| [`../results/`](../results) | The data: one row per run, summaries and spending |
