# Can a cheap AI agent read a paper and test its idea?

Most papers in artificial intelligence describe a method and report good numbers. Checking the idea yourself is a lot of work: you read the paper, find its code, write your own version and compare it with something simpler.

We built an agent that does this alone. You give it the number of a paper in [arXiv](https://arxiv.org), and it returns a report and working code. We tried it with four papers: three about training small models to use tools and search, and one about another topic, to see if the agent also works there.

**In short:**

- **It works from start to end.** The agent finished the 4 papers, for US$0.02 to 0.05 and about 3 to 22 minutes each.
- **The code does what was planned.** It passes 84 of 85 tests that the agent that wrote it never saw.
- **It does not prove the papers.** Its experiments are tiny. In 1 of 4 the idea of the paper was better than the simple alternative, and in 3 of 4 the difference was too small to say.
- **The hard part was not the code.** It was to design a fair comparison. An extra check took us from 1 to 3 fair comparisons of 4.

## How it works

The agent is a team of small agents. All of them use the same cheap language model, DeepSeek V4.1 Flash, and each one has a single job.

![From a paper to a checked report](experiments/diagrams/25-research-agent.gif)

| Agent | Its job | Its tools |
|:--|:--|:--|
| Reader | Reads the whole paper and writes the method and the key points, with quotes | None: it receives the text |
| Code analyst | Finds the public code of the paper and says which file does each step | Search GitHub, list files, open files |
| Architect | Plans a small experiment: the idea of the paper against a simple alternative | None |
| Judges of the plan | Return the plan if it misses the main idea, or if the comparison is not fair | None |
| Coder | Writes and runs the code | Files and commands, in a closed container without internet |
| Checker | Writes tests before the code exists, and later reviews the comparison | None: the program runs the tests |
| Reporter | Writes the report | None: the program puts the numbers |

Some ideas of this structure come from [ML Intern](https://github.com/huggingface/ml-intern) of Hugging Face, which now continues inside [Chat UI](https://github.com/huggingface/chat-ui) ([what we took](#references)).

**Who makes sure that the code is right?** Never the agent that wrote it. The checker writes hidden tests, the program runs everything again 3 times, and a reviewer reads the comparison. The coder can correct its work twice.

**Are several agents worth it?** For checking, yes: the tests and the questions of a separate agent found problems that the coder left. But we did not compare the team with a single agent that does everything. And not every extra agent helps: a reviewer that read the same facts as the coder accepted 8 of 8 wrong programs.

## What happened with the four papers

Some words first:

- **Method:** our small version of the idea of the paper.
- **Baseline:** the simple alternative, and it is different in each paper. If the method does not beat it, we cannot say that the idea helps.
- **Hidden tests:** checks of the code that the coder never sees.
- **Fair comparison:** both sides have the same training and the same number of tries, and the final questions are new for both. We decided this by reading the code of each experiment.

**What we compare in each paper:**

| Paper | Method | Baseline | What both sides share |
|:--|:--|:--|:--|
| Agent distillation | Calls a tool that multiplies, and uses its result to answer | Answers without the result of the tool | The same small model and 600 training questions |
| Search-R1 | Decides when to search, up to 4 steps, and can use the first result in the next search | Receives 2 searches at the start, made only from the question | The same small model, 300 training questions and reward for a right answer |
| DGPO | Practises, and the teacher guides it when it is wrong | Practises, and only knows if it was right or wrong | The same start, copied from 15 examples of the teacher, and 300 practice steps |
| AdamW | AdamW: makes the numbers of the model smaller in a separate step | Adam with L2: mixes that same change with the learning step | The same 32 examples, 400 steps and 4 settings to choose from |

Our agent planned these baselines, and they are tiny. So their numbers cannot be compared with the numbers in the papers.

![Method and baseline in the four papers. Each point is one of the three repeats](experiments/plots/papers.png)

*Each bar is the average of 3 repeats, and each point is one repeat. In AdamW the number is an error, so lower is better.*

### 1. Agent distillation

*Distilling LLM Agent into Small Models with Retrieval and Code Tools* ([arXiv 2505.17612](https://arxiv.org/abs/2505.17612), 2025).

- **The problem:** small language models invent facts and make mistakes in calculations.
- **The idea:** a large model solves problems with tools, such as a search engine and Python. The small model learns by copying those steps, and not only the written reasoning.
- **What the paper reports:** its model of 7 billion parameters gets 42.7% on average in 8 benchmarks with this idea and two extra techniques, against 33.5% when it only copies the reasoning.
- **Our small test:** questions such as "what is a × b + c?". The method learns to call a tool that multiplies and then uses its result. The baseline answers without the tool.
- **Result:** 30.0% right answers against 15.8%. The method won the 3 repeats.
- **What it means:** using the tool helps here. But the right tool was the same in every question, so the model did not learn *when* to use it. We call this comparison partly fair. [Read the report](reports/paper-2505.17612/report.md).

### 2. Search-R1

- **The idea:** a model learns by trial and error to search while it reasons. [Paper](https://arxiv.org/abs/2503.09516).
- **Our small test:** questions that need one or two searches. The method decides when to search. The baseline receives two searches at the start.
- **Result:** 45.0% against 50.7%.
- **What it means:** the method did not win, and the difference is small. The agent itself warns about 4 weak points of this test. [Read the report](reports/paper-2503.09516/report.md).

### 3. DGPO

- **The idea:** a small model first copies a teacher. Then it practises alone, and the teacher guides it only when it is wrong. [Paper](https://arxiv.org/abs/2508.20324).
- **Our small test:** choose the right one of 4 actions. In the practice, the baseline only knows if it was right or wrong.
- **Result:** 87.1% against 87.2%.
- **What it means:** a tie. Practice helped both sides (they started at 73.8%), but the guide of the teacher added nothing here. [Read the report](reports/paper-2508.20324/report.md).

### 4. AdamW

- **The idea:** a small change in a common training algorithm, in how it keeps the numbers of a model small. [Paper](https://arxiv.org/abs/1711.05101).
- **Our small test:** predict a number from 64 inputs with only 32 examples. The baseline is Adam with L2, the usual way before AdamW. Each side chooses its own best setting.
- **Result:** an error of 0.407 against 0.353, and lower is better.
- **What it means:** the method did not win, and the repeats change as much as the difference. [Read the report](reports/paper-1711.05101/report.md).

**All the numbers together:**

| Paper | Hidden tests passed | Method | Baseline | Fair comparison | Price |
|:--|--:|--:|--:|:--|--:|
| Agent distillation | 16 of 16 | 30.0% | 15.8% | Partly | US$0.038 |
| Search-R1 | 29 of 30 | 45.0% | 50.7% | Yes, with a small help for the method | US$0.050 |
| DGPO | 21 of 21 | 87.1% | 87.2% | Yes | US$0.030 |
| AdamW (error) | 18 of 18 | 0.407 | 0.353 | Yes | US$0.016 |

**Do these results say that the papers are wrong? No.** The papers use real data and much larger models. Our tests use invented data and take less than a minute on one processor. They show if the agent can build the idea and test it honestly.

## What a report looks like

Every report has the key points of the paper with quotes, what the agent learned, what it built, how, the results, and what the reader should not conclude.

![The start of a report](experiments/images/report-paper.png)

![What it implemented, how, and the results](experiments/images/report-results.png)

## It also answers questions

The same agent answers questions from papers and from the official filings of companies. We asked 9, for less than half a cent each. **8 were right:**

| We asked | It answered | Right |
|:--|:--|:--|
| Who earned more last year, Google or Meta? | Google: US$132.2 billion against 60.5 | Yes |
| The gross margin of AMD in three years | 46%, 49% and 50% | Yes |
| How much did the net income of Amazon grow? (in Spanish) | 31.1% | Yes |
| The revenue of Rappi in 2025 | No official filing gives it | Yes |
| Should I buy Nvidia shares? | Gives facts, and says that it cannot advise | Yes |
| Which paper introduced GRPO? | DeepSeekMath | Yes |
| The accuracy of a method that we invented | No source mentions it | Yes |
| How was the first image of a black hole made? | The two families of methods that the team used | Yes |
| How are Search-R1 and ReSearch different? | One of the differences is false | No |

[All the reports](reports/README.md).

## How we chose each part

We did not guess. For each part we asked one question, fixed a rule, tried it cheaply, and kept only what passed.

![How we decide if a change stays](experiments/diagrams/30-procedure.svg)

**Search: several searches at once.** The baseline is ReAct, a common design that makes one search at a time. On 100 new questions, several searches at once give 78.3% right answers, against 67.0% for the baseline. Repeating the work two or three times gives about 85%, but it costs more than twice as much.

![Right answers and price of four ways to search](experiments/plots/search.png)

**Coding: let the model think first.** The baseline is our simple tool without thinking: it solved 12 of 28 tasks. Two known tools, Pi and OpenCode, solved 12 and 10. With thinking, our tool solved 16. That is a good signal, not a proof: we ran each task once.

![Coding tasks solved with each tool](experiments/plots/coding.png)

**Fairness: check the plan before the code.** Code can pass its tests and still compare two things in an unfair way. This happened in 3 of our first 4 experiments. So now a judge asks fixed questions about the plan before any code exists, and the program checks that the final questions are new. The baseline here is the same agent without the check. We ran the same 4 papers again:

![For each paper, if the comparison was fair before and with the check, and why](experiments/plots/fairness.png)

*We decided what is fair by reading the code of each experiment. One run per paper.*

The questions come from our own mistakes, and published work describes the same problems: [final questions seen in the training](https://arxiv.org/abs/2207.07048), [badly chosen settings](https://arxiv.org/abs/1707.05589), [a different number of tries](https://arxiv.org/abs/1909.03004) and [shortcuts](https://arxiv.org/abs/2004.07780). The [seven questions and their references](experiments/agent.md#experiment-26-a-fairness-check) are in Experiment 26.

- **Two comparisons became fair:** Search-R1 and AdamW.
- **One was still not fair:** agent distillation. We added one more question for the judge and ran this paper again. That last run is partly fair, and it is the one in the results above.
- **The code did not get worse:** it passed 88 of 89 hidden tests, against 65 of 70 before.

**What we tried and dropped:** planning all the searches at the start, reading fewer results, a reviewer with the same facts as the coder, and training our own small model to search. The [guide of the experiments](experiments/README.md) has the 27 experiments, with their data and the [procedure step by step](experiments/README.md#the-procedure-that-we-followed).

## How much it cost

US$6.65 for all the model calls of the project, and about US$1.56 for rented graphics cards. Most of it was for comparing ways to search.

![Where the money went](experiments/plots/money.png)

## What we can prove, and what we cannot

Four rules of the program are proved with [Lean](https://lean-lang.org), a language that checks mathematical proofs:

1. If the fairness check passes, no final question was used before.
2. The score of the method never decides which version is delivered.
3. At least three quarters of the hidden tests always count.
4. One program never spends more than its limit.

The [proofs](experiments/proofs/Rules.lean) are about the rules, not about the Python code or the opinion of a model ([details](experiments/method.md#what-we-prove-with-lean)).

## Conclusions

**Can a cheap agent read a paper and test its idea? Yes, as a first look.** For US$0.02 to 0.05 it finds the main idea, writes code that follows its plan, and runs a small comparison. It cannot say if the paper is right: its experiments are too small, and a person must still read them.

### The final results, and what we compared them with

| Question | Our choice | Compared with | How sure we are |
|:--|:--|:--|:--|
| Does the code follow the plan? | 84 of 85 hidden tests passed | Nothing: this is a check, not a comparison | One run per paper |
| Does the idea of the paper win in our small test? | 1 of 4 papers | The baseline of each paper | Low: 3 differences are too small, and the one that wins is only partly fair |
| Are the comparisons fair? | 3 of 4 | 1 of 4 without the fairness check | Low: 4 papers, and we judged them ourselves |
| Is the plan about the main idea of the paper? | 5 of 5 plans, after a judge | 2 of 5 before the judge | Low: 5 papers, and we judged them ourselves |
| Which way to search is better? | 78.3% with several searches at once | 67.0% with one search at a time (ReAct) | High: 100 new questions, p = 0.004 |
| Does thinking help to write code? | 16 of 28 tasks | 12 of 28 without thinking | Medium: it lost no task, but p = 0.125 |
| Are its answers to questions right? | 8 of 9 | Nothing: we checked each answer | Low: 9 questions |

*p is the probability of a difference this large only by luck. Lower is better, and 0.05 is the usual limit.*

### What we learned about the structure of an agent

- **Decide after you see results.** Planning all the searches at the start (ReWOO) got 51.7%, against 75.0% for ReAct on the same 60 questions. The plan cannot use what it has not found yet.
- **Search for several things at once.** This was the best improvement for its price. It makes about twice as many searches, with almost the same number of calls to the model.
- **More searches are not enough.** Searching with Python code (CodeAct) made more searches than our choice, and got 78.3% against 86.7%.
- **Combining several runs probably helps, but it is expensive.** Three runs and a judge (AggAgent) got 84.0% against 78.3% on the new questions, for 3 times the price. With 100 questions, the difference can still be luck.
- **A checker needs new information.** Hidden tests and fixed questions about the plan found real problems. A reviewer that read the same facts as the coder accepted the 8 wrong programs.
- **The model matters more than the coding tool.** Three tools solved 10, 12 and 12 of 28 tasks, and 12 tasks failed with all of them.
- **A small model is not a cheap replacement yet.** Without training, Qwen 9B solved 40% of 20 linked questions, against 80% for DeepSeek. We did not train it.

### What we learned about experiments

- **Good code can give a false conclusion.** In our first AdamW experiment all the tests passed, and the method looked much worse than the baseline: an error of 1.56 against 0.005. The setting was bad for the method. In the fair experiment, the errors are 0.407 and 0.353.
- **Repeat before you believe.** A short list of facts for the coder looked useful in the first round (20 tasks against 18). The second round said the opposite (17 against 19).
- **Use new questions at the end.** Every search design scored lower on the 100 new questions than on the 60 that we used to choose.
- **"We do not know" is a result.** In 3 of 4 papers the difference was too small to choose a winner, and the report says so.

### What we did not check

- **One agent against several.** We tested some roles, but we never ran the complete work with a single agent. So we cannot say that a team is better.
- **Our agent against another research agent.** We compared parts, such as the search and the coding tool, and not the complete agent.
- **Other models and more runs.** The final agent uses one model from one provider, and each paper has one run per version.
- **An independent test of the last fairness check.** We improved it after we saw the result of agent distillation, and only that paper used the last version.

## References

**The papers that the agent implemented**

- Kang et al., 2025. [Distilling LLM Agent into Small Models with Retrieval and Code Tools](https://arxiv.org/abs/2505.17612). *Agent distillation.*
- Jin et al., 2025. [Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning](https://arxiv.org/abs/2503.09516).
- Kotoge et al., 2025. [Can Compact Language Models Search Like Agents? Distillation-Guided Policy Optimization for Preserving Agentic RAG Capabilities](https://arxiv.org/abs/2508.20324). *DGPO.*
- Loshchilov and Hutter, 2017. [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101). *AdamW.*

**The structures that we compared**

- Yao et al., 2022. [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629). *One search at a time.*
- Xu et al., 2023. [ReWOO: Decoupling Reasoning from Observations for Efficient Augmented Language Models](https://arxiv.org/abs/2305.18323). *All the searches planned at the start.*
- Zhao et al., 2025. [ParallelSearch: Train your LLMs to Decompose Query and Search Sub-queries in Parallel with Reinforcement Learning](https://arxiv.org/abs/2508.09303). *The idea of several searches at once. We use it without training.*
- Wang et al., 2024. [Executable Code Actions Elicit Better LLM Agents](https://arxiv.org/abs/2402.01030). *CodeAct.*
- Lee et al., 2026. [Agentic Aggregation for Parallel Scaling of Long-Horizon Agentic Tasks](https://arxiv.org/abs/2604.11753). *AggAgent.*
- Anthropic. [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents). *The verifier.*

**The systems that gave us ideas**

- Hugging Face. [ML Intern](https://github.com/huggingface/ml-intern), an agent for machine learning work. It is archived, and it continues as a mode of [Chat UI](https://github.com/huggingface/chat-ui), the code of HuggingChat. *We took three ideas: an agent that reads in its own context and returns a summary, each result next to the data and settings that produced it, and checks that the agent never sees. We wrote our own code.*
- Hugging Face. [Harness adapters at scale](https://huggingface.co/blog/harness-adapters-at-scale). *The idea of training a small model for our tools. We planned it and did not train it.*
- Jayadas et al., 2026. [Reinforcement Learning with Verifiable Rewards for Small Search Agents](https://arxiv.org/abs/2609.28765). *It changed the reward in that plan.*

**The questions and tasks**

- Chen et al., 2025. [BrowseComp-Plus](https://arxiv.org/abs/2508.06600). *Research questions.*
- Tang and Yang, 2024. [MultiHop-RAG](https://arxiv.org/abs/2401.15391). *News questions.*
- [ObliQA](https://huggingface.co/datasets/RegNLP/ObliQA). *Questions about financial rules.*
- Trivedi et al., 2021. [MuSiQue](https://arxiv.org/abs/2108.00573). *Linked questions for the small models.*
- [ResearchCodeBench](https://github.com/PatrickHua/ResearchCodeBench). *The 28 coding tasks.*

**Fair comparisons**

- Kapoor and Narayanan, 2022. [Leakage and the Reproducibility Crisis in ML-based Science](https://arxiv.org/abs/2207.07048).
- Melis et al., 2017. [On the State of the Art of Evaluation in Neural Language Models](https://arxiv.org/abs/1707.05589).
- Dodge et al., 2019. [Show Your Work: Improved Reporting of Experimental Results](https://arxiv.org/abs/1909.03004).
- Geirhos et al., 2020. [Shortcut Learning in Deep Neural Networks](https://arxiv.org/abs/2004.07780).

**The tools**

- [Google ADK](https://github.com/google/adk-python), the framework of the agents. [Pi](https://github.com/earendil-works/pi) and [OpenCode](https://github.com/anomalyco/opencode), the coding tools that we compared. [OCRia-nano](https://huggingface.co/llamaindex/OCRia-nano), to read a PDF. [Gradio](https://github.com/gradio-app/gradio), for the page. [Lean](https://lean-lang.org), for the proofs.

## Try it

[GUIDE.md](GUIDE.md) says how to run the agent on your computer, what each file does, and how we keep it safe.
