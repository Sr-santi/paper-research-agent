# What accuracy does the FluxoRAG-9000 method report on HotpotQA?

The sources do not answer this question: no paper or repository in my searches mentions a method called "FluxoRAG-9000," so no HotpotQA accuracy is reported for it. The only HotpotQA figures available belong to unrelated systems, such as FAIR-RAG, which reports an F1-score of 0.453.

## Evidence

- FAIR-RAG, an unrelated RAG framework, reports an F1-score of 0.453 on HotpotQA. ("On HotpotQA, it achieves an F1-score of 0.453 -- an absolute improvement of 8.3 points over the strongest iterative baseline") [source](https://arxiv.org/abs/2510.22344)
- FAIR-RAG positions itself as strongest among iterative RAG baselines on these multi-hop benchmarks. ("we conducted experiments on challenging multi-hop QA benchmarks, including HotpotQA, 2WikiMultiHopQA, and MusiQue") [source](https://arxiv.org/abs/2510.22344)

## Checks

- 2 claims have an exact quote, checked by code. 0 were removed because their quote was not in the source.

## Setup and cost

- task: research, model: deepseek, search: parallel, coder: loop, thinking: code, context: summary, checker: hidden_tests, send_back: 2, language: English, budget_usd: 0.6
- US$0.001, 6 calls to the model, 74 seconds

| Stage | US$ | Seconds |
|:--|--:|--:|
| search | 0.0010 | 74 |
