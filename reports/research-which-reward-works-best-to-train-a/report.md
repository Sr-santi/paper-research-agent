# Which reward works best to train a search agent with less than 1 billion parameters?

For a search agent below one billion parameters, a dense token-F1 reward works best, and the sparse exact-match outcome reward used by Search-R1 is the worst option. Training Qwen3.5-0.8B with GRPO on MuSiQue, the study found the exact-match-only reward ranked last among three reward shapes at every seed, even on exact match, while the best run reached 0.352 held-out average exact match against a 0.092 untrained floor. Between the two dense shapes, F1+format (F1 with a 0.1 format floor) gave the tightest seed range and F1-only the highest ceiling, so the authors recommend F1+format for low-variance behaviour and F1-only for the best attainable endpoint.

## Evidence

- Exact-match-only reward was the worst of three reward shapes at every seed for Qwen3.5-0.8B ("The Search-R1-faithful exact-match-only reward is the worst of the three at every seed at the matched training horizon") [source](https://arxiv.org/abs/2609.28765)
- Exact-match-only also performed worst on exact match, the metric it optimises ("and it is worst even on exact match, the metric it directly optimises") [source](https://arxiv.org/abs/2609.28765)
- The sparse exact-match reward is the wrong starting point for models of this size ("the sparse exact-match reward, RLVR's default in mathematics and code, is the wrong starting point for models of this size") [source](https://arxiv.org/abs/2609.28765)
- The best run reached 0.352 average exact match versus a 0.092 untrained floor ("the best run reaches 0.352 average exact match against a 0.092 untrained floor, a 3.8-fold gain") [source](https://arxiv.org/abs/2609.28765)
- F1+format had the tightest seed range while F1-only had the highest ceiling ("F1+format has the tightest seed range and F1-only the highest ceiling") [source](https://arxiv.org/abs/2609.28765)
- The practical trade-off is a recommendation to prefer F1+format for low variance ("prefer F1+format for low-variance behaviour across seeds, F1-only for the best attainable endpoint") [source](https://arxiv.org/abs/2609.28765)
- Exact matches are rare at this scale so a sparse 0/1 reward zeroes the group advantage ("At this scale exact matches are rare, so a sparse 0/1 reward gives most of a group's G rollouts the same score of 0") [source](https://arxiv.org/abs/2609.28765)
- A dense token-F1 reward keeps the within-group reward spread informative ("A dense token-F1 reward separates those same rollouts by partial overlap and keeps the spread informative") [source](https://arxiv.org/abs/2609.28765)
- The setup was Qwen3.5-0.8B trained with GRPO on MuSiQue with an interleaved Wikipedia search tool ("We train Qwen3.5-0.8B with Group Relative Policy Optimization (GRPO) and an interleaved Wikipedia-search tool on MuSiQue") [source](https://arxiv.org/abs/2609.28765)
- The format floor is a 0.1 reward replacing F1 for well-formed wrong answers ("The 0.1 is a floor that replaces F1, not an additive bonus") [source](https://arxiv.org/abs/2609.28765)

## Checks

- 10 claims have an exact quote, checked by code. 0 were removed because their quote was not in the source.

## Setup and cost

- task: research, model: deepseek, search: parallel, coder: loop, checker: hidden_tests, send_back: 2, language: English, budget_usd: 0.6
- US$0.002, 9 calls to the model, 47 seconds

| Stage | US$ | Seconds |
|:--|--:|--:|
| search | 0.0022 | 46 |
