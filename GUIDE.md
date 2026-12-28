# Guide: run it and find everything

The article with the results is the [README](README.md).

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
| [`README.md`](README.md) | The article: what we built and the results |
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
| `test_pipeline.py` | Checks of the agent, without network or cost |
| `test_all.py` | Checks of the search experiments, without cost. It needs their data first (`./fetch_data.sh`, several GB) |

| Code of the experiments | What it does |
|:--|:--|
| `scenarios.py` | The 9 questions and 4 papers |
| `single.py` | One agent that does everything, to compare it with the team |
| `code_bench.py` | The 28 coding tasks |
| `run.py`, `compare.py`, `analyze.py` | Run and compare the search designs |
| `data.py`, `search.py`, `sandbox.py`, `fetch_data.sh` | Their data, their search index and the container of CodeAct |
| `pilot.py`, `gpu.py`, `gpu_job.sh` | The small models |

## Safety

- The code that the agent writes runs in a container without internet, keys or files of the computer.
- Pages, papers and repositories are data: the agent never follows instructions found in them.
- Keys live only in `.env`, which git ignores. To scan for secrets before each push: `git config core.hooksPath .githooks` (needs [gitleaks](https://github.com/gitleaks/gitleaks)).
- LiteLLM is blocked in `pyproject.toml`: versions 1.82.7 and 1.82.8 [stole credentials](https://docs.litellm.ai/blog/security-update-march-2026).
