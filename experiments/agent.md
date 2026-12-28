# The research agent

[Index of the experiments](README.md) · [Common procedure](method.md)

Experiments 20 to 26: from a paper to a checked report. This is the main work of the project.

- [Experiment 20: the research agent](#experiment-20-the-research-agent)
- [Experiment 21: which coding tool](#experiment-21-which-coding-tool)
- [Experiment 22: research and finance questions](#experiment-22-research-and-finance-questions)
- [Experiment 23: a context pack and a reviewer](#experiment-23-a-context-pack-and-a-reviewer)
- [Experiment 24: papers that are only a PDF](#experiment-24-papers-that-are-only-a-pdf)
- [Experiment 25: the agent in different situations](#experiment-25-the-agent-in-different-situations)
- [Experiment 26: a fairness check](#experiment-26-a-fairness-check)

**Colours of the diagrams:** blue is a model call, white is data or a tool, red is a check, and green is the answer. The sources are in [`diagrams/`](diagrams).

## Experiment 20: the research agent

**Question.** Can the agent read a paper, study its code, implement the method and report results that we can trust?

**Procedure.** One agent does each stage, with its own context (`pipeline.py`):

| Agent | What it does | Why it is separate |
|:--|:--|:--|
| Reader | Reads the whole paper and writes its method | The other agents do not need the 19,000 words |
| Code analyst | Finds the repository and says which file does each step | Same reason |
| Architect | Writes the contract: the functions and the experiment | The coder and the checker need the same text |
| Coder | Writes and runs the code | It never sees the hidden tests |
| Checker | Writes the hidden tests and reviews the comparison | It does not trust the coder |
| Reporter | Writes the text | Code puts the numbers, so the model cannot invent them |

The papers are [2505.17612](https://arxiv.org/abs/2505.17612) and [2508.20324](https://arxiv.org/abs/2508.20324). The experiments are small: synthetic data, tiny models, 20 seconds on one CPU, 3 seeds.

![From a paper to a checked report](diagrams/25-research-agent.gif)

**Results.** One run per row ([data](../results/paper-runs.csv)):

| Paper | Design | Thinking | Hidden tests passed | Dismissed by the judge | Problems left in the comparison | US$ | Minutes |
|:--|:--|:--|--:|--:|--:|--:|--:|
| 2505.17612 | First design | off | 5 of 13 | 8 | 0 | 0.017 | 4.4 |
| 2505.17612 | Clear contract, strict judge | off | 14 of 16 | 0 | 3 | 0.025 | 8.3 |
| 2508.20324 | Clear contract, strict judge | off | 19 of 21 | 2 | 0 | 0.022 | 5.8 |
| 2505.17612 | Baseline must learn | off | 9 of 15 | 3 | 3 | 0.027 | 8.9 |
| 2508.20324 | Baseline must learn | off | 14 of 18 | 3 | 0 | 0.034 | 12.1 |
| 2505.17612 | Baseline must learn | on | 29 of 30 | 1 | 0 | 0.014 | 2.8 |
| 2508.20324 | Baseline must learn | on | 16 of 16 | 0 | 0 | 0.032 | 6.4 |

The last run of the first paper implements the vote of the paper: the model proposes 8 actions, and the most common result wins. It is right in 52.7% of the tasks, against 43.9% for the first action. The vote is better with the 3 seeds. [Read that report](https://github.com/Sr-santi/paper-research-agent/blob/b5ac76f/reports/paper-2505.17612/report.md).

The last run of the second paper implements its reward. The method gets 82.2% and the baseline 77.8%. The method is better with the 3 seeds, but only by 3 to 6 points, and the 3 seeds of one side differ by 22. The agent also chose the difficulty after it saw results. So we do not say that the method wins. [Read that report](https://github.com/Sr-santi/paper-research-agent/blob/b5ac76f/reports/paper-2508.20324/report.md).

**Where the bottleneck is.**

- **Time:** writing the code takes 65 to 73% of the time of the runs without thinking. Reading the paper and its code takes 7 to 21%.
- **Accuracy:** writing the code too. The three coding tools fail the same 12 of 28 tasks ([Experiment 21](#experiment-21-which-coding-tool)). We read those 12, and this is our own judgement: in about 7, the hidden part needs a name, a shape or an order that the paper does not say. In about 5, the code is wrong.
- **Thinking is the best candidate to fix it.** The model thinks only in the plan and the code. On the first paper it went from 9 of 15 to 29 of 30 hidden tests, with no correction and in a third of the time. On the second paper it went from 14 of 18 to 16 of 16, in half of the time. But the runs are not equal: the tests change in every run, and on the first paper the agent now chose the vote, which is easier to implement than the training that it chose before. The fair comparison is Experiment 21, with the same tasks: 16 of 28 against 12.

**Observations.**

- A judge that is too soft hides errors. In the first design it dismissed 8 of 13 tests, and its own reasons said that some were right. Now it can dismiss a quarter at most, once.
- Two agents that work from a vague contract guess different things. Another agent now looks for unclear points before the code.
- Two sides with 0% are not a comparison. Code now sends that back.
- The best run is small: it tests the vote, not the training of the small model, which is the main idea of the paper. [Experiment 25](#experiment-25-the-agent-in-different-situations) corrects this.
- Each design has one run per paper, and the contract and tests change in every run. So the difference between two rows is a signal, not a proof.
- In the first run of the second paper, the report said that a copy by other people was the code of the authors. Now code writes a warning when the paper does not link the repository. In the last run the model still wrote that it was "the authors' repository", below that warning. We corrected the instruction after that run and added a note to the report.

## Experiment 21: which coding tool

**Question.** Does a public coding tool complete the code of a paper better than our simple loop, with the same model?

**Procedure.** We take 10 papers of [ResearchCodeBench](https://github.com/PatrickHua/ResearchCodeBench), the ones whose code runs without a GPU or more packages. In the main file of each paper we hide one part at a time, the 3 longest ones. This gives 28 tasks (`code_bench.py`). Before the test, code checks each task: the original must pass the tests of the authors, and the file with the hole must fail.

Each tool gets the file, the paper and the same instruction, in its own container without internet. It never sees the tests. The limits are the same: 50 calls to the model, 10 minutes and US$0.06. A task is right when all its tests pass.

![The same task for three coding tools](diagrams/26-coding-tools.gif)

**Results.** The same 28 tasks, one run each:

| Tool | Tasks right | Tests passed | Calls to the model | US$ per task | Seconds |
|:--|--:|--:|--:|--:|--:|
| **Our loop** (default) | 12 of 28 | 57% | 13.2 | 0.0017 | 24 |
| [Pi](https://github.com/earendil-works/pi) 1.10.0 | 12 of 28 | 57% | 10.5 | 0.0016 | 23 |
| [OpenCode](https://github.com/anomalyco/opencode) 1.19.6 | 10 of 28 | 54% | 12.9 | 0.0017 | 28 |

**With thinking.** Our loop again on the same 28 tasks, and the model thinks before each step:

| Our loop | Tasks right | Tests passed | Calls to the model | US$ per task | Seconds |
|:--|--:|--:|--:|--:|--:|
| Thinking off | 12 of 28 | 57% | 13.2 | 0.0017 | 24 |
| **Thinking on** | 16 of 28 | 68% | 10.1 | 0.0042 | 56 |

![Coding tasks solved with each tool](plots/coding.png)

**Observations.**

- Thinking solves 4 tasks more and loses none (p = 0.125). It costs 2.5 times more per task.
- There is no clear winner between the tools. Our loop and OpenCode disagree on 4 tasks (3 to 1, p = 0.62), and our loop and Pi on 6 (3 to 3).
- The rule was fixed before the test: within one task, the cheaper wins. Pi costs US$0.0001 less per task. We keep our loop because that difference is too small to matter and our loop needs no extra program. The other two can be chosen in the page.
- 12 of the 28 tasks fail with the three tools, and 8 are right with the three. So the limit is more in the model, or in papers that do not say a detail, than in the tool.
- For one paper (DiffusionDPO) we forgot to show a second file, `train.py`, that the benchmark shows. It affects the four versions equally. With that file, our loop with thinking solves 18 and 19 of 28 in two new runs ([Experiment 23](#experiment-23-a-context-pack-and-a-reviewer)).
- One run per task is little: a tool that is a bit better could be hidden by luck.
- We tried first with all the parts hidden at once. That was not fair: the code needed names that no text gives. We stopped it and used one part at a time, as the benchmark does.
- We found no public harness adapter for DeepSeek with these tools (December 27, 2026).
- These public tasks may be in the training data of the model. This affects the three tools equally.

## Experiment 22: research and finance questions

**Question.** Does the same agent work with live sources: papers and company filings?

**Procedure.** The agent uses parallel search over arXiv and GitHub, or over the filings of the SEC (`sources.py`). It can calculate in a container. Every fact needs an exact quote, and code removes the claims whose quote is not in the source. For finance, we took the figures from the SEC data with a separate program and compared them with the answers.

**Results.** Finance, 5 questions:

| Question | Answer of the agent | Checked | US$ | Seconds |
|:--|:--|:--|--:|--:|
| Operating margin of Apple | 32.0% in 2025, 33.0% in 2026 | Right | 0.001 | 8 |
| Share of revenue that Microsoft spends on R&D | 11.5% in 2025, 10.7% in 2026 | Right | 0.001 | 22 |
| Growth of Nvidia's revenue, and why | 65%, data center products | Figures right | 0.001 | 11 |
| Higher operating margin, Coca-Cola or Pepsi | Coca-Cola, 28.7% against 12.2% | Right | 0.001 | 17 |
| Tesla's revenue in 2028 | Says that no filing gives it | Right | 0.001 | 13 |

![A finance answer in the page](images/page-finance.png)

Research, one question with two versions of the search: "Which reward works best to train a search agent with less than 1 billion parameters?"

| Search | Answer | Checked |
|:--|:--|:--|
| Only papers that have every word | "No source tests models under 1 billion" | Wrong: there is one |
| If there are few, also papers that have most of the words | Partial credit is better than "right or wrong", from a [study with a 0.8B model](https://arxiv.org/abs/2609.28765) | Right |

**Observations.**

- A true quote does not mean a complete answer. In the wrong answer every quote was real: the agent had not found the paper.
- The list of steps in the page showed the problem: many searches had 0 results.
- That study changes our training plan ([the reward](ADAPTER.md#the-reward)).
- 5 finance questions show that it works, not how accurate it is. We need a larger set for that.
- The finance answers inform. They are not advice to invest.

## Experiment 23: a context pack and a reviewer

**Question.** Does the coder do better with a short pack of checked facts? Does a reviewer find its errors?

**Procedure.** The same 28 tasks of [Experiment 21](#experiment-21-which-coding-tool), our loop with thinking. A collector reads the paper and the code around the missing part, and chooses 5 to 12 facts. It gives only line numbers, and code copies those lines (`context.py`). The coder gets this pack together with the paper. In a third version, a reviewer checks the finished code with one yes/no question for each fact, and can send it back twice.

Before the test we corrected a mistake: the benchmark shows one more file (`train.py`) for one paper, and we did not show it in Experiment 21. The rule, fixed before: a change stays if it solves at least 3 more of the 28 tasks.

![Does a context pack help the coder?](diagrams/27-context-pack.gif)

**Results.**

| Version | Round 1 | Round 2 | Both rounds | Calls to the model | US$ per task |
|:--|--:|--:|--:|--:|--:|
| **No pack** (default) | 18 of 28 | 19 of 28 | 37 of 56 | 10.0 | 0.0039 |
| With the pack | 20 of 28 | 17 of 28 | 37 of 56 | 6.2 | 0.0040 |
| Pack and reviewer | 19 of 28 | not repeated | | 7.3 | 0.0050 |

The reviewer answered in 27 tasks. It accepted the 19 right programs, and also the 8 wrong ones.

**Observations.**

- **The pack does not solve more tasks.** Round 1 looked good (20 against 18). Round 2 said the opposite. One round would have given us a false conclusion.
- The pack saves 4 of 10 calls, but making it costs the same money that it saves.
- **The reviewer is useless here:** it reads the same facts as the coder, so it cannot see what is not in them.
- What is left is hard to fix with context. In one task the pack had every fact, and the code still failed: the tests expect the matrix to be changed in place, and neither the paper nor the code says it.
- The page still offers the pack, with this result next to it.

## Experiment 24: papers that are only a PDF

**Question.** Can the agent read a paper without a web version, and does it know what it lost?

**Procedure.** For arXiv papers we read the web version, which has the exact formulas. If there is none, or if the person gives a PDF, [OCRia-nano-1.5](https://huggingface.co/llamaindex/OCRia-nano) reads it on the CPU, in a container without internet. We took 3 papers that have both versions, and compared the text of the PDF with the exact one. Then we made scanned copies of their first 12 pages: only images, without text inside.

![Reading a paper that is only a PDF](diagrams/28-pdf-reader.gif)

**Results.**

| | Normal PDF | Scanned PDF |
|:--|--:|--:|
| Numbers of the tables that it finds (2 papers with tables) | 98.6% and 100% | not measured |
| Decimals that it reads and are right | not measured | 98.1% to 100% |
| Formulas that look broken | 0 of 4, 2 of 83 and 8 of 79 | all formulas are lost |
| Seconds | 4 to 14 | 20 to 25 |

**Observations.**

- It is a good backup for text and tables, and a weak one for formulas. The model card says that the larger [OCRia-1](https://huggingface.co/llamaindex/OCRia-1) writes formulas. We did not test it, because no paper of ours needs it.
- The agent counts the formulas whose brackets do not close, and tells the reader. A formula can also be wrong with good brackets, so this count is a minimum.
- The list of references was more than half of the words of one paper. The agent now leaves it out.
- The report of a private PDF is saved in `runs/`, which is never uploaded.

## Experiment 25: the agent in different situations

**Question.** Does the agent work outside of the cases that we used to build it?

**Procedure.** 9 questions and 4 papers, one run each (`scenarios.py`). The figures of the companies come from the SEC data, read by a separate program. We read every answer, and the code of the experiments with an open question. We also added a plan judge: it compares the plan with the start of the paper, and sends it back once if it leaves out the main idea. We tested it with 5 papers.

**Results.** Questions:

| Situation | Answer | Right | US$ |
|:--|:--|:--|--:|
| Compares two companies | Google US$132.2 billion, Meta 60.5 | Yes | 0.0004 |
| Three years of a margin that must be calculated | AMD: 46%, 49% and 50% | Yes | 0.0012 |
| Question and report in Spanish | Amazon's net income grew 31.1% | Yes | 0.0009 |
| A company that is not at the SEC | Says that no filing gives it | Yes | 0.0002 |
| Asks for advice to invest | Gives facts and refuses to advise | Yes | 0.0023 |
| Who proposed an idea | GRPO: the DeepSeekMath paper | Yes | 0.0011 |
| Compares two papers | Search-R1 and ReSearch | Partly: see below | 0.0018 |
| A method that does not exist | Says that no source mentions it | Yes | 0.0010 |
| Another field: a black hole image | CLEAN and regularized maximum likelihood | Yes | 0.0033 |

![A report in Spanish, with its evidence and calculation](images/report-spanish.png)

![A question that asks for advice](images/report-advice.png)

Plans about the main idea, by our own reading of 5 papers:

| | Plans |
|:--|--:|
| First plan | 2 of 5 |
| After the plan judge | 5 of 5 |

Papers, from start to end:

| Paper | Main idea | Hidden tests passed | Method | Baseline | Problems left, by the agent | Fair comparison, by our reading | US$ | Minutes |
|:--|:--|--:|--:|--:|--:|:--|--:|--:|
| [2505.17612](https://github.com/Sr-santi/paper-research-agent/blob/16e9a0a/reports/paper-2505.17612/report.md), links its code | Yes | 18 of 20 | 10.5% | 47.7% | 5 | No | 0.047 | 10.2 |
| [2508.20324](https://github.com/Sr-santi/paper-research-agent/blob/16e9a0a/reports/paper-2508.20324/report.md), does not link its code | Yes | 17 of 19 | 59.9% | 58.3% | 0 | Yes, and too close to say who wins | 0.047 | 9.1 |
| [2503.09516](https://github.com/Sr-santi/paper-research-agent/blob/16e9a0a/reports/paper-2503.09516/report.md), never used before | Yes | 16 of 17 | 25.8% | 32.0% | 3 | No | 0.051 | 11.8 |
| [1711.05101](https://github.com/Sr-santi/paper-research-agent/blob/16e9a0a/reports/paper-1711.05101/report.md), an optimizer from 2017 | Yes | 14 of 14 | error 1.56 | error 0.005 | 0 | No | 0.015 | 2.9 |

The percentages are right answers. For the optimizer the number is an error, so lower is better. The judge of the tests dismissed one test in the first and third papers, and two in the second.

![The start of a paper report](images/report-paper.png)

![What it implemented, how, and the results](images/report-results.png)

![The code that the agent wrote](images/report-code.png)

**Observations.**

- **It finishes every paper, but only 1 of 4 comparisons is fair.** The code does what the plan asks: 65 of 70 hidden tests pass. The weak point is now the design of the small experiment.
- **The main idea is harder than a side idea.** On the agent distillation paper, the agent used to implement only the vote, and it looked good (52.7% against 43.9%). Now it trains the small model with the steps of the teacher, as the paper does. This is the right task, and the tiny model does not learn it well.
- **The agent found the problems of two papers by itself:** in 2503.09516 the questions of the test were also in the training, and the baseline learned from the right answers. Its report says that the method did not win.
- **It did not see the problem of the optimizer.** Both sides use the same decay value, and that value is much stronger in the method. The paper searches the best value for each side. All the tests passed, so passing tests is not enough.
- **Our tool can make the agent say something false.** It said that the code of the authors of the optimizer was not there. The file exists, but our tool did not list `.lua` files. Now it lists them, and it also says when other files exist.
- **The comparison of two papers has one mistake.** The answer says that ignoring the retrieved text in the training is special to Search-R1. ReSearch does it too. Every quote was real, but no quote can show that something is missing in the other paper.
- **A second correction can make the code worse.** On the agent distillation paper the method went from 31% to 10.5%. Now the agent keeps the version with the fewest failures in the checks, and never chooses by the score of the method. It also ignores "problems" that ask for no change. These two changes came after the 4 runs, so the table does not include them.
- **DeepSeek sometimes thinks until its limit and says nothing.** This stopped 3 of the first 5 plans. Now it gets one more chance without thinking, and the 3 plans finished.
- **The pictures found three errors that the tests did not see.** A report with the word `<search>` was cut, a formula with `||` broke its table, and the numbers of the table were hidden on the right. The three are corrected.
- One run of each case shows what works, not how often.
- [Experiment 26](#experiment-26-a-fairness-check) works on the unfair comparisons. The pictures above and the folder `reports/` have the newer runs.

## Experiment 26: a fairness check

**Question.** Can the agent design a fair comparison, if it checks the plan before it writes any code?

**Procedure.** Before this change, only 1 of 4 comparisons was fair ([Experiment 25](#experiment-25-the-agent-in-different-situations)). We added three checks:

1. **A judge asks fixed questions about the plan.** Are the test examples new? Does each side choose its own best settings? Do both sides have the same information and the same training? Can a tiny model learn the task? Does the compared number measure the task? A plan that is not fair goes back.
2. **The program checks what it can prove.** The experiment saves the list of its examples. No test example can be in the training or in the choice of settings, and both sides must try the same number of settings.
3. **The reviewer** also looks at how each side chose its settings.

The rule, fixed before the test: the check stays if at least 3 of the 4 comparisons are fair by our reading, and the hidden tests do not get worse.

![Is the experiment a fair comparison?](diagrams/29-fair-comparison.gif)

> **Correction.** "Fair" in this experiment is our own reading. In [Experiment 27](#experiment-27-new-papers-and-one-agent-against-the-team), blind readers called only 2 of these 4 comparisons good, and the check did not hold on new papers.

**Results.** The same 4 papers, one run each ([data](../results/paper-runs.csv)). The first round:

| Paper | Hidden tests, before | Hidden tests, now | Method | Baseline | Fair before | Fair now, by our reading | US$ |
|:--|--:|--:|--:|--:|:--|:--|--:|
| [1711.05101](../reports/paper-1711.05101/report.md), AdamW | 14 of 14 | 18 of 18 | error 0.407 | error 0.353 | No | Yes | 0.016 |
| [2508.20324](../reports/paper-2508.20324/report.md), DGPO | 17 of 19 | 21 of 21 | 87.1% | 87.2% | Yes | Yes | 0.030 |
| [2503.09516](../reports/paper-2503.09516/report.md), Search-R1 | 16 of 17 | 29 of 30 | 45.0% | 50.7% | No | Yes, with a small help for the method | 0.050 |
| 2505.17612, agent distillation | 18 of 20 | 20 of 20 | 100% | 48.8% | No | No: the tool always gives the answer | 0.030 |
| **Total** | **65 of 70** | **88 of 89** | | | **1 of 4** | **3 of 4** | **0.126** |

For AdamW the number is an error, so lower is better. In the first three papers the difference is too small to say who wins.

![For each paper, if the comparison was fair before and with the check, and why](plots/fairness.png)

**The agent distillation paper again.** The judge did not see that the tool gave the answer. We added a seventh question: must each side really learn something to score well? On the plan that failed, the judge found the problem 3 of 3 times. Then we ran this paper twice more:

| Version | Hidden tests | Method | Baseline | Fair, by our reading |
|:--|--:|--:|--:|:--|
| Six questions | 20 of 20 | 100% | 48.8% | No: the tool always gives the answer |
| Seven questions | 19 of 19 | 10.4% | 2.2% | No: the method receives a part of the answer |
| Seven questions, and the plan can go back twice ([report](../reports/paper-2505.17612/report.md)) | 16 of 16 | 30.0% | 15.8% | Partly: the right action is always the same |

The final report of each paper, one point per seed:

![Method and baseline in the four papers](plots/papers.png)

**Where the questions come from.** We wrote them from the mistakes of our own experiments, not from a paper or a standard list. Later we looked for published work about the same problems. These papers support the reason of a question. They do not test our judge.

| Question of the judge | Why we ask it | Published work on the same problem |
|:--|:--|:--|
| `unseen_test`: are the final questions new? | In Search-R1 they were also in the training | [Kapoor and Narayanan, 2022](https://arxiv.org/abs/2207.07048): this mistake (data leakage) affects 329 papers in 17 fields |
| `own_settings`: does each side choose its own best settings? | In AdamW both sides had one setting, a bad one for the method | [Melis et al., 2017](https://arxiv.org/abs/1707.05589): with well chosen settings, an older model beats newer ones |
| `same_effort`: do both sides have the same model, data, training and tries? | A side with more tries can win only for that | [Dodge et al., 2019](https://arxiv.org/abs/1909.03004): the winner can change with the number of tries |
| `can_fail`: must each side learn something to score well? | In agent distillation the tool gave the answer | [Geirhos et al., 2020](https://arxiv.org/abs/2004.07780): models can score well with a shortcut, without learning the task |
| `same_information`: do both sides learn from the same information? | In Search-R1 only the baseline saw the right answers | We did not look for one |
| `learnable`: can a tiny model learn the task? | In agent distillation the model was too small for the task | We did not look for one |
| `right_measure`: does the number measure the task? | A number can change only because of how the method is built | We did not look for one |

The exact questions are in [`pipeline.py`](../pipeline.py), in `FAIR`. The check of the examples is `unfair_data`, in the same file.

**Observations.**

- **The check stays, but the result is at the limit of the rule.** We count Search-R1 as fair: both sides have the same training, their own settings and new test examples. The agent left 4 problems open. The clearest one is that both sides first learn the word "search", and only the method can use it. The method did not win, so this help does not change the conclusion.
- **The agent distillation paper improved because we changed the check after we saw its result.** So its last two runs are not a test of the check. The other three papers did not run with the last version.
- **The judge is strict.** On DGPO it still objects that the method gets more information, but that information is what the paper studies.
- **A fair comparison often says "we do not know".** The gains of a paper are hard to see in seconds of training. This is more honest than a large difference from an unfair experiment.
- **Slowest run:** Search-R1, at least 22 minutes, because a part of it reused saved answers. The coder had to correct a task that nobody could learn.
- The hidden tests change in every run, so 88 of 89 against 65 of 70 is a signal, not a proof.

## Experiment 27: new papers, and one agent against the team

**Questions.** Does the final agent also work with papers that we never used? Are several agents better than one that does everything?

**Procedure, written before the runs.**

- **Four new papers** about distillation and tool use, chosen before any run: MiniLLM (2306.08543), GKD (2306.13649), Distilling Step-by-Step (2305.02301) and ToolRL (2504.13958). One run per paper and side, and nothing changes in the agent after we see a result.
- **The baseline is a single agent** ([`single.py`](../single.py)). It has the same model, thinking, tools, price limit and number of calls, and the same seven questions about a fair comparison. The program also returns its work twice if it does not run or if test examples repeat. Only the separate agents are missing: nobody else plans, judges, writes hidden tests or reviews.
- **A blind reader** decides if each comparison is fair and is about the main idea. It is another model (Claude), and it gets the code of the 8 experiments without knowing who wrote each one.

**The rules.** The fairness check holds if at least 3 of the 4 comparisons of the team are fair. We say that the team is better only if it has at least 2 more good comparisons than the single agent. A good comparison is fair and about the main idea.

**Added after the first result, before the next runs.** The single agent had 3 good comparisons of 4, and the team 0 of 4. So we also run the single agent on the first four papers, with no change. A blind reader gets those 4 experiments mixed with the 4 of the team.

**Results.** One run per paper and side ([data](../results/single-vs-team.csv)). "Fair?" has one answer per reader. The first one, or both in the new papers, saw the experiments of the two sides mixed. For error, distance and probability the units are different in each experiment, so only compare a method with its own baseline.

![The verdict of the blind readers for the eight papers](plots/verdicts.png)

| Paper | Side | Method | Baseline | Fair? | Main idea? | Good | Why | US$ |
|:--|:--|--:|--:|:--|:--|:--|:--|--:|
| Agent distillation | Team | 0.300 | 0.158 | partly, no | no | No | The tool always gives the hard part of the answer to the method | 0.038 |
| Agent distillation | Single | 0.976 | 0.492 | partly | yes | No | It learns when to use the tool, but half of the answers can only be known with the tool | 0.028 |
| Search-R1 | Team | 0.450 | 0.507 | no, no | yes | No | Nothing says if a question needs 1 or 2 searches, so both sides stay near 50% | 0.050 |
| Search-R1 | Single | 0.358 | 0.270 | no | no | No | The final version of both sides never searches | 0.042 |
| DGPO | Team | 0.871 | 0.872 | yes, partly | yes | **Yes** | Same start and training. The help of the teacher was very weak | 0.030 |
| DGPO | Single | 1.000 | 0.406 | partly | yes | No | Copying the teacher already gives 100%, so the practice adds nothing | 0.015 |
| AdamW | Team | 0.407 | 0.353 | yes, yes | yes | **Yes** | Only the place of the change differs | 0.016 |
| AdamW | Single | 0.293 | 0.305 | yes | yes | **Yes** | Only the place of the change differs | 0.020 |
| MiniLLM | Team | -3.631 | -3.893 | partly, partly | yes | No | The method also sees more information from the teacher | 0.030 |
| MiniLLM | Single | -1.363 | -2.753 | partly, partly | yes | No | The measure favours the method | 0.017 |
| GKD | Team | 0.149 | 0.149 | no, no | no | No | The baseline is not the one of the paper, and both sides learn very little | 0.034 |
| GKD | Single | 0.711 | 0.645 | yes, yes | yes | **Yes** | Only who writes the practice sentences differs | 0.024 |
| Distilling Step-by-Step | Team | 0.831 | 0.834 | no, no | yes | No | The answer is already in the input, so there is nothing to reason about | 0.043 |
| Distilling Step-by-Step | Single | 0.766 | 0.439 | yes, yes | yes | **Yes** | Only the extra training with explanations differs | 0.022 |
| ToolRL | Team | 0.890 | 0.903 | partly, no | yes | No | The baseline is already at the best possible score | 0.020 |
| ToolRL | Single | 0.692 | 0.268 | yes, yes | yes | **Yes** | Only the detail of the reward differs | 0.018 |

| | Team | Single agent |
|:--|--:|--:|
| Good, 4 new papers (the test that we planned) | 0 | 3 |
| Good, first 4 papers (added later) | 2 | 1 |
| Good, all | 2 of 8 | 4 of 8 |
| Hidden tests on the new papers | 58 of 61 | it has none |
| US$, 8 papers | 0.261 | 0.186 |
| Seconds, 4 new papers | 1,919 | 3,020 |
| Calls to the model, 8 papers | 427 | 366 |
| Programs run to try the code, 8 papers | 140 | 238 |
| Files of the authors' code read, 8 papers | 67 | 26 |
| Problems found by the readers, 8 papers | 15 | 9 |

All these numbers come from the saved records of the runs. Nothing ran again. The time of the team in the first 4 papers is not real, because those runs reused saved answers of the model. A problem counts once per experiment, if a reader that saw both sides said no to that question.

![Good experiments, price, time and work of the two sides](plots/comparison.png)

**Observations.**

- **The fairness check does not hold on new papers.** The rule asked for 3 of 4, and the team got 0. Its judge approved the 4 plans. We looked at the code of three of them, and the problems are real.
- **By the rule, the team is not better.** It needed 2 more good comparisons than the single agent, and it had 3 fewer.
- **We do not say that the single agent is better.** It is better in 3 papers, worse in 1 and equal in 4 (sign test, p = 0.63). On the first four papers, which we used to improve the team, the team has one more.
- **The single agent (ReAct) is cheaper and slower.** It runs more programs, and it can change its plan after a bad result. The coder of the team cannot. This may explain the difference, but we did not test it alone.
- **Hidden tests check the code against the plan.** They cannot see that the plan is bad.
- **Our own reading was too kind.** We had called 3 of the first 4 comparisons fair. The blind readers call AdamW fair, DGPO fair or partly fair, and Search-R1 not fair.
- **Search-R1 is hard for both sides.** Neither experiment is good.

**Limits.** One run per paper and side. The readers are the same model (Claude), so they can share mistakes. They ran small checks, and one of them could not repeat one value of our Search-R1 experiment. The team saw the first four papers while we improved it, and the single agent got questions that we wrote from those papers.
