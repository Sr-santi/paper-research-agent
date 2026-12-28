# Data of the experiments

One row per run, numbers only. The text of the questions is not here, because one of the datasets asks not to publish it.

**The research agent** ([experiments 20 to 27](../experiments/agent.md))

| File | Content | Experiment |
|:--|:--|:-:|
| [paper-runs.csv](paper-runs.csv) | Every paper run: tests, problems, price and time | 20, 25, 26, 27 |
| [single-vs-team.csv](single-vs-team.csv) | The 8 papers for the team and for a single agent: results, verdict of each blind reader, problems, price, time and work. `time_is_real` is 0 when the run reused saved answers | 27 |
| [scenarios.csv](scenarios.csv) | The 9 questions, and the last run of each paper | 25, 26 |
| [code-bench.csv](code-bench.csv) | The 28 coding tasks for each tool and version | 21, 23 |

**How the agent searches** ([experiments 0 to 13](../experiments/search.md))

| File | Content | Experiment |
|:--|:--|:-:|
| `retrieval-*.csv` | The search methods, without an agent | 2 |
| [architectures.csv](architectures.csv), [no_search.csv](no_search.csv) | First round of designs | 3 |
| [repeats.csv](repeats.csv), [stability.txt](stability.txt) | Five runs of the same question | 4 |
| [parallel.csv](parallel.csv), [parallel_verifier.csv](parallel_verifier.csv) | Parallel search | 5 |
| [react_vectors.csv](react_vectors.csv), [react_both.csv](react_both.csv), [parallel_vectors.csv](parallel_vectors.csv) | Vector search | 6 |
| [codeact.csv](codeact.csv) | Search with code | 7 |
| [agg3.csv](agg3.csv), [agg5.csv](agg5.csv), [agg3_parallel.csv](agg3_parallel.csv) | AggAgent | 8, 9 |
| `confirm-*.csv` | The 100 new questions | 10 |
| [clues.csv](clues.csv), [clues_stop.csv](clues_stop.csv), [parallel_k2.csv](parallel_k2.csv) | Three ways to search less | 11, 12, 13 |
| `comparison-*.csv` | Summaries with their 95% ranges | 3 to 13 |

**A small model** ([experiments 14 to 19](../experiments/small-model.md), stopped)

| File | Content | Experiment |
|:--|:--|:-:|
| [small-model.csv](small-model.csv), [small-model-designs.csv](small-model-designs.csv) | Qwen 9B without training | 14 |
| [train-parallel.csv](train-parallel.csv), [training-pilot.csv](training-pilot.csv) | Candidates for training questions | 15 |
| `linked-*.csv` | Questions with linked facts | 16 |
| [gpu-models.csv](gpu-models.csv) | Small models on a rented GPU | 17, 18 |
| [gpu-speed.csv](gpu-speed.csv) | Runs at a time on one GPU | 19 |

**Money:** [spending.csv](spending.csv) has the paid calls and US$ of each part.
