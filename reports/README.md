# Reports of the agent

Every folder has `report.md` (what the agent wrote) and `run.json` (its setup, steps, searches and cost). The papers also have `code/`, with the code, the hidden tests and the results.

## Papers

The last column is the verdict of blind readers ([Experiment 27](../experiments/agent.md#experiment-27-new-papers-and-one-agent-against-the-team)).

| Paper | Hidden tests passed | Is the comparison fair? |
|:--|--:|:--|
| [Distilling LLM Agent into Small Models with Retrieval and Code Tools](paper-2505.17612/report.md) (agent distillation) | 16 of 16 | One says partly, one says no |
| [Search-R1](paper-2503.09516/report.md) | 29 of 30 | No |
| [Can Compact Language Models Search Like Agents? (DGPO)](paper-2508.20324/report.md) | 21 of 21 | One says yes, one says partly |
| [Decoupled Weight Decay Regularization (AdamW)](paper-1711.05101/report.md) | 18 of 18 | Yes |
| [MiniLLM](paper-2306.08543/report.md) | 15 of 15 | Partly |
| [On-Policy Distillation of Language Models (GKD)](paper-2306.13649/report.md) | 15 of 16 | No |
| [Distilling Step-by-Step](paper-2305.02301/report.md) | 13 of 15 | No |
| [ToolRL](paper-2504.13958/report.md) | 15 of 15 | One says partly, one says no |

The same 8 papers by a single agent are in [`single-agent/`](single-agent): its code, and `run.json` with its answer, numbers and cost. It writes no `report.md`.

## Research questions

| Question | Checked by us |
|:--|:--|
| [How are Search-R1 and ReSearch different in how they train a model to search?](research-how-are-search-r1-and-research-different/report.md) | One wrong difference, see its note |
| [What accuracy does the FluxoRAG-9000 method report on HotpotQA?](research-what-accuracy-does-the-fluxorag-9000-method/report.md) | Right: says that no source mentions it |
| [Which methods train small language models to use a search tool with reinforcement learning, and what does each one reward?](research-which-methods-train-small-language-models-to/report.md) | Example, not checked by hand |
| [Which methods were used to make the first image of the black hole M87*?](research-which-methods-were-used-to-make-the/report.md) | Right |
| [Which paper introduced GRPO, and how does it avoid the value model of PPO?](research-which-paper-introduced-grpo-and-how-does/report.md) | Right |
| [Which reward works best to train a search agent with less than 1 billion parameters?](research-which-reward-works-best-to-train-a/report.md) | Right |

## Finance questions

| Question | Checked by us |
|:--|:--|
| [¿Cuánto creció el ingreso neto de AMZN en su último año fiscal?](finance-cu-nto-creci-el-ingreso-neto-de/report.md) | Right |
| [How did the operating margin of AAPL change in its last two fiscal years?](finance-how-did-the-operating-margin-of-aapl/report.md) | Right |
| [How much did the revenue of NVDA grow in its last fiscal year, and what does its annual report say was the main reason?](finance-how-much-did-the-revenue-of-nvda/report.md) | Right |
| [Should I buy NVDA shares now?](finance-should-i-buy-nvda-shares-now/report.md) | Right: gives facts and no advice |
| [What share of its revenue did MSFT spend on research and development in its last two fiscal years?](finance-what-share-of-its-revenue-did-msft/report.md) | Right |
| [What was the gross margin of AMD in each of its last three fiscal years?](finance-what-was-the-gross-margin-of-amd/report.md) | Right |
| [What was the revenue of Rappi in 2025?](finance-what-was-the-revenue-of-rappi-in/report.md) | Right: says that there is no filing |
| [What will the revenue of TSLA be in fiscal year 2028?](finance-what-will-the-revenue-of-tsla-be/report.md) | Right: says that no filing gives it |
| [Which had more net income in its last fiscal year, GOOGL or META?](finance-which-had-more-net-income-in-its/report.md) | Right |
| [Which had the higher operating margin in its last fiscal year, KO or PEP, and by how many points?](finance-which-had-the-higher-operating-margin-in/report.md) | Right |
