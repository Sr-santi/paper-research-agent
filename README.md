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

**Who makes sure that the code is right?** Never the agent that wrote it. The checker writes hidden tests, the program runs everything again 3 times, and a reviewer reads the comparison. The coder can correct its work twice.

**Are several agents worth it?** Yes, when one does the work and another checks it, or when a long text would distract the others. An extra reviewer that read the same facts as the coder was useless: it accepted 8 of 8 wrong programs.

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

**The limits of this work:**

- Each paper has one run per version of the agent. With more runs, the results can change.
- We decided ourselves which comparisons are fair. Search-R1 is the most doubtful one.
- We improved the check after we saw the first result of the agent distillation paper, so its last run is not an independent test.
- Everything uses one model from one provider.

## What we learned

1. **Code that passes its tests can still give a false conclusion.** Someone must check the experiment too.
2. **A check works when it sees something new,** such as tests written before the code. A second opinion on the same facts does not help.
3. **A fair small experiment often ends in "we do not know".** That is better than a large difference from an unfair one.

## Try it

[GUIDE.md](GUIDE.md) says how to run the agent on your computer, what each file does, and how we keep it safe.
