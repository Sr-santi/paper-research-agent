# Can a cheap AI agent read a paper and test its idea?

Most papers in artificial intelligence describe a method and report good numbers. Checking the idea yourself is a lot of work: you read the paper, find its code, write your own version and compare it with something simpler.

We built an agent that does this alone. You give it the number of a paper in [arXiv](https://arxiv.org), and it returns a report and working code. We tested it with 8 papers.

**In short:**

- **It works from start to end.** It finished the 8 papers, for US$0.02 to 0.05 each. The 4 new papers took 5 to 11 minutes each.
- **Its code follows its plan.** It passes 142 of 146 tests that the author of the code never saw.
- **But a good program can be a bad experiment.** Blind readers checked if each comparison can teach something about the paper. Only 2 of 8 can.
- **A single agent did at least as well as our team of agents.** With the same model and instructions, it got 4 of 8, for 29% less money. The team was faster: 8 minutes per paper against 13.
- **When the experiment was good, we learned something.** In 3 papers the idea won in every repeat. In 2 papers there was no clear winner.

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

**Is a team better than one agent?** Not in our test: see [the results](#the-results-with-eight-papers). The single agent is in [`single.py`](single.py).

## The results with eight papers

**What the agent has to do.** For each paper it invents a tiny experiment, because the real ones need large computers. The experiment compares two sides:

- **Method:** a small version of the idea of the paper.
- **Baseline:** the simple alternative. If the method does not beat it, we cannot say that the idea helps.

**What is a good experiment?** One that is fair and is about the main idea of the paper. Fair means that both sides have the same training, information and number of tries, that the final questions are new, and that either side could win.

**Who decides.** Not us. Readers got the code of each experiment without knowing who wrote it, and answered the same 8 questions. They are another AI model (Claude), so they can be wrong too.

**Who we compare.** Our **team** of agents, against a **single agent** that does all the work alone. Both have the same model, instructions, price limit and automatic checks.

![The eight papers, with the verdict of the blind readers for the team and for the single agent](experiments/plots/verdicts.png)

*Each box has the verdict, the result of the method against its baseline, and the reason. One run per box, and the average of 3 repeats. Do not compare the numbers of the team and the single agent: each one invented its own task.*

### Team against single agent

The single agent works in the **ReAct** way: it thinks, does one action, reads the result, and repeats until it finishes. The coder of the team works in the same way, but it receives a plan from other agents.

![Good experiments, price, time and work of the team and of the single agent](experiments/plots/comparison.png)

| | Team of agents | Single agent (ReAct) | Better |
|:--|--:|--:|:--|
| Good experiments, first 4 papers | 2 | 1 | Team |
| Good experiments, 4 new papers | 0 | 3 | Single |
| **Good experiments, all** | **2 of 8** | **4 of 8** | **Single** |
| Price per paper | US$0.033 | US$0.023 | Single, 29% less |
| Price per good experiment | US$0.13 | US$0.05 | Single |
| Time per paper (4 new papers) | 8.0 minutes | 12.6 minutes | Team, 36% less |
| Calls to the model per paper | 53 | 46 | Single |
| Programs that it ran per paper, to try its code | 18 | 30 | – |
| Files of the authors' code that it read per paper | 8 | 3 | – |
| Writes a complete report | Yes | No, only its answer and data | Team |

*Time only counts the 4 new papers. In the first 4, the team reused saved answers of the model, so its time there is not real. The runs were done two at a time, except one of the single agent.*

**What went wrong in the experiments.** The number of experiments, of 8, where at least one reader found the problem:

| Problem | Team | Single |
|:--|--:|--:|
| The result was decided before the training | 4 | 3 |
| The task was too hard or too easy for the baseline | 3 | 2 |
| The two sides did not have the same information | 2 | 0 |
| The number did not measure the task well | 2 | 2 |
| It did not test the main idea of the paper | 2 | 1 |
| The final questions were not really new | 1 | 1 |
| The two sides did not have the same training | 1 | 0 |
| The two sides did not choose their settings in the same way | 0 | 0 |
| **All the problems** | **15** | **9** |

**What these numbers tell us:**

- **The team is faster, and the single agent is cheaper.** The single agent runs more programs before it finishes, and this probably explains its extra time.
- **The single agent tries more, and the team reads more.** The team read more code of the authors, and that did not give better experiments. A possible reason: the single agent can change its plan when it sees a bad result. In the team, the coder cannot change the plan.
- **The team did well only on the papers that we used to improve it.** On the new ones, its judge approved the 4 plans and its code passed 58 of 61 hidden tests, but no experiment was good.
- **Both make the same main mistake:** the result is decided before the training. The judge of the team asks about this, but it only reads the plan. This problem has to be checked in the program, after it runs.
- **We cannot say that the single agent is better in general.** It was better in 3 papers and worse in 1. With 8 papers, that can be luck (p = 0.63).

### What the good experiments say about the papers

| Paper | The idea, in simple words | Method | Baseline | What we can say |
|:--|:--|--:|--:|:--|
| [GKD](https://arxiv.org/abs/2306.13649) | A small model learns from its own sentences, corrected by a large one | 71.1% | 64.5% | The idea won in the 3 repeats |
| [Distilling Step-by-Step](https://arxiv.org/abs/2305.02301) | A small model also learns to write the explanation, and not only the answer | 76.6% | 43.9% | The idea won in the 3 repeats |
| [ToolRL](https://arxiv.org/abs/2504.13958) | A model that uses tools gets points for each right part, and not only when all is right | 69.2% | 26.8% | The idea won in the 3 repeats |
| [DGPO](https://arxiv.org/abs/2508.20324) | A teacher guides the small model only when it is wrong | 87.1% | 87.2% | A tie: the help of the teacher was very weak here, and for this reason another reader called it only partly fair |
| [AdamW](https://arxiv.org/abs/1711.05101) (error, lower is better) | A small change in how a training algorithm keeps the numbers of a model small | 0.407 | 0.353 | No clear winner. In the other experiment: 0.293 against 0.305 |

**Do these results confirm or reject the papers? No.** The papers use real data and much larger models. Our tests use invented data and take less than a minute on one processor. They are a first look at the idea.

### The paper that we studied most: agent distillation

- **The problem:** small language models invent facts and make mistakes in calculations.
- **The idea:** a large model solves problems with tools, such as a search engine and Python. The small model learns by copying those steps, and not only the written reasoning. [Paper](https://arxiv.org/abs/2505.17612).
- **What the paper reports:** its model of 7 billion parameters gets 42.7% on average in 8 benchmarks with this idea and two extra techniques, against 33.5% when it only copies the reasoning.
- **The experiment of the team:** 30.0% against 15.8%, but it is not a good test. The right tool is always the same, and it gives the hard part of the answer. [Read the report](reports/paper-2505.17612/report.md).
- **The experiment of the single agent:** 97.6% against 49.2%, and it is closer to the paper. The small model learns when to use a tool and when to stop. But half of the answers can only be known with the tool, so the size of the win was decided before the training. [See the code](reports/single-agent/2505.17612/code).
- **What it means:** a tiny model can learn to use a tool by copying the steps of a teacher. We cannot say how much this helps.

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

**Fairness: a check that did not hold.** Code can pass its tests and still compare two things in an unfair way. So we added a judge that asks seven questions about the plan. By our own reading, it took us from 1 to 3 fair comparisons of 4, and we kept it. Then we tried new papers and blind readers. They called only 2 of those 4 comparisons good, and none of the 4 new ones. We had tested the check with the same papers that we used to design it, and we had judged our own work. The details are in [Experiment 26](experiments/agent.md#experiment-26-a-fairness-check) and [Experiment 27](experiments/agent.md#experiment-27-new-papers-and-one-agent-against-the-team).

**What we tried and dropped:** planning all the searches at the start, reading fewer results, a reviewer with the same facts as the coder, and training our own small model to search. The [guide of the experiments](experiments/README.md) has the 28 experiments, with their data and the [procedure step by step](experiments/README.md#the-procedure-that-we-followed).

## How much it cost

US$6.96 for all the model calls of the project, and about US$1.56 for rented graphics cards. Most of it was for comparing ways to search.

![Where the money went](experiments/plots/money.png)

## What we can prove, and what we cannot

Four rules of the program are proved with [Lean](https://lean-lang.org), a language that checks mathematical proofs:

1. If the fairness check passes, no final question was used before.
2. The score of the method never decides which version is delivered.
3. At least three quarters of the hidden tests always count.
4. One program never spends more than its limit.

The [proofs](experiments/proofs/Rules.lean) are about the rules, not about the Python code or the opinion of a model ([details](experiments/method.md#what-we-prove-with-lean)).

## Conclusions

**Can a cheap agent read a paper and test its idea? It can do the work, but a person must check the experiment.** For a few cents it reads the paper, writes working code and reports the result honestly. The weak point is the design of the experiment: at most half of them can teach something about the paper.

### The final results

| Question | Result | Compared with | How sure we are |
|:--|:--|:--|:--|
| Does it finish the work? | 8 of 8 papers | Nothing: this is a check | High for papers like these |
| Does the code follow the plan? | 142 of 146 hidden tests | Nothing: this is a check | High, but it does not say if the plan is good |
| Are the experiments of the team good? | 2 of 8 | 4 of 8 for a single agent | Medium that the team is not better. Low that the single agent is better: p = 0.63 |
| Which one is cheaper and faster? | Single agent: US$0.023 per paper. Team: 8.0 minutes per paper | Team: US$0.033. Single agent: 12.6 minutes | Medium for the price: the single agent was cheaper in 7 of 8 papers (p = 0.07). Low for the time: the team was faster in 3 of only 4 papers |
| Does our fairness judge work on new papers? | 0 of 4 good experiments, and it approved the 4 plans | Our rule asked for 3 of 4 | Medium: 4 papers, and two readers agree |
| Which way to search is better? | 78.3% with several searches at once | 67.0% with one search at a time (ReAct) | High: 100 new questions, p = 0.004 |
| Does thinking help to write code? | 16 of 28 tasks | 12 of 28 without thinking | Medium: it lost no task, but p = 0.125 |
| Are its answers to questions right? | 8 of 9 | Nothing: we checked each answer | Low: 9 questions |

*p is the probability of a difference at least this large if both options were equally good. Lower is better, and below 0.05 is the usual limit to believe a difference.*

### What we learned

1. **Start with one agent, and add another only if it wins a test.** We built a team of agents first, and compared it with a single one at the end. The team was faster, but it cost more and its experiments were not better. The instructions and the automatic checks, which both had, may matter more than the number of agents.
2. **Let the one who plans see the results.** The single agent ran 30 programs per paper and could change its plan. The coder of the team could not. This is our best explanation of the difference, and we did not test it alone.
3. **Tests of the code do not test the experiment.** The answer was inside the input in one experiment, and all the checks of the team missed it.
4. **A check must be tested on new cases, by somebody else.** Our fairness judge looked good on the papers that we used to design it.
5. **Search for several things at once.** This was the best improvement for its price: 78.3% against 67.0%, with almost the same number of calls to the model.
6. **Decide after you see results.** Planning all the searches at the start (ReWOO) got 51.7%, against 75.0% for ReAct on the same 60 questions.
7. **The model matters more than the coding tool.** Three tools solved 10, 12 and 12 of 28 tasks, and 12 tasks failed with all of them.
8. **A checker needs new information.** A reviewer that read the same facts as the coder accepted 8 of 8 wrong programs.
9. **Repeat before you believe.** A short list of facts for the coder looked useful in the first round (20 tasks against 18). The second round said the opposite (17 against 19).

### What we would do next

- **Use the single agent as the base,** and add to it one part of the team at a time, only if blind readers see better experiments.
- **Check the program, and not only the plan:** run the baseline and a version without training, to see if the result was decided before.
- **Run each paper several times.** Now there is one run per paper and side.
- **Ask people who know each paper** to judge the experiments. Our blind readers are an AI model, and in 3 of the 12 experiments that two of them read, they did not agree on how fair it was.

### What we did not check

- **Another complete research agent.** We only compared our own two versions.
- **Other models.** Everything uses one cheap model.

## References

**The papers that the agent implemented**

- Kang et al., 2025. [Distilling LLM Agent into Small Models with Retrieval and Code Tools](https://arxiv.org/abs/2505.17612). *Agent distillation.*
- Jin et al., 2025. [Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning](https://arxiv.org/abs/2503.09516).
- Kotoge et al., 2025. [Can Compact Language Models Search Like Agents? Distillation-Guided Policy Optimization for Preserving Agentic RAG Capabilities](https://arxiv.org/abs/2508.20324). *DGPO.*
- Loshchilov and Hutter, 2017. [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101). *AdamW.*
- Gu et al., 2023. [MiniLLM: On-Policy Distillation of Large Language Models](https://arxiv.org/abs/2306.08543).
- Agarwal et al., 2023. [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649). *GKD.*
- Hsieh et al., 2023. [Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes](https://arxiv.org/abs/2305.02301).
- Qian et al., 2025. [ToolRL: Reward is All Tool Learning Needs](https://arxiv.org/abs/2504.13958).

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

Licence of our code: [Apache 2.0](LICENSE).
