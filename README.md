# Paper research agent

A low-cost research agent built with [Google ADK](https://github.com/google/adk-python) and DeepSeek V4.1 Flash. Every design choice is measured before it stays. Work in progress: reading papers and implementing them comes next.

## Result 1: which architecture (December 26, 2026)

First round: the same 60 questions for each architecture, one run per question, same model, tools and prompts per task.

| Architecture | Correct | Research | News | Regulatory | Searches | US$ per run |
|:--|--:|--:|--:|--:|--:|--:|
| No search (what the model already knows) | | 0/30 | 10/15 | | 0 | 0.00002 |
| [ReWOO](https://arxiv.org/abs/2305.18323): plan every search, then answer | 31/60 | 8/30 | 11/15 | 12/15 | 2.8 | 0.0004 |
| [ReAct](https://arxiv.org/abs/2210.03629): search, read, decide the next step | 45/60 | 19/30 | 13/15 | 13/15 | 8.6 | 0.0012 |
| ReAct + a verifier with a clean context | 48/60 | 22/30 | 13/15 | 13/15 | 10.7 | 0.0018 |

- **ReWOO is dropped.** ReAct alone solved 15 questions that ReWOO missed; the opposite happened once (exact sign test, p = 0.001).
- **News says little here:** the model guesses 10 of 15 without reading anything.

### The two best, five runs per question

| 300 runs each | Correct | Research | News | Regulatory | US$ per run |
|:--|--:|--:|--:|--:|--:|
| ReAct | 76.3% | 65% | 88% | 88% | 0.0012 |
| ReAct + verifier | 79.3% | 70% | 89% | 88% | 0.0018 |

- **The verifier probably helps.** Both start from the same saved run, so the difference is only the verifier: it fixed 12 answers and broke 3 (+3.0 points, 95% interval +0.3 to +5.7, p = 0.06 by question).
- **Research questions are where luck matters.** With ReAct, 13 of 30 are always solved, 13 sometimes and 4 never.
- **Voting works, at a price.** On research and news, the most common of 5 answers is right 82% of the time with ReAct (72% for one run) and 87% with the verifier (76% for one run), at 5 times the cost.

Limits: 44 of the 60 questions were also used to choose the search settings; a regulatory answer counts as correct when it cites at least one right rule. A separate test set stays unused until the end.

## Result 2: the reranker is off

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
cp .env.example .env               # write your OpenRouter key in it
uv run python run.py architectures
uv run python run.py repeat && uv run python analyze.py
```

| File | What it does |
|:--|:--|
| `llm.py` | The only place that calls the paid API: saved answers, cost per call, and a hard cap of US$8 |
| `search.py` | BM25 search with [tantivy](https://github.com/quickwit-oss/tantivy-py), merging copies of the same text |
| `agents.py` | The architectures, and the checks that every quote exists in its document |
| `run.py` | Runs, scores and compares |
| `analyze.py` | Stability, the verifier's effect and voting, from the saved runs |
| `results/` | One row per run |

## Data and safety

- Questions: [BrowseComp-Plus](https://huggingface.co/datasets/Tevatron/browsecomp-plus) (research), [MultiHopRAG](https://huggingface.co/datasets/yixuantt/MultiHopRAG) (news), [ObliQA](https://huggingface.co/datasets/RegNLP/ObliQA) (regulatory). Their text is never committed; BrowseComp-Plus asks not to publish it decrypted.
- Keys live only in `.env`, which git ignores. To scan for secrets before each push: `git config core.hooksPath .githooks` (needs [gitleaks](https://github.com/gitleaks/gitleaks)).
- LiteLLM is blocked in `pyproject.toml`: versions 1.82.7 and 1.82.8 [stole credentials](https://docs.litellm.ai/blog/security-update-march-2026).
