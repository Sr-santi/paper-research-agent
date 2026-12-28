# Which methods train small language models to use a search tool with reinforcement learning, and what does each one reward?

The clearest small-model case trains a sub-1B model with GRPO over an interleaved Wikipedia-search tool and varies only the reward: Qwen3.5-0.8B on MuSiQue is trained under three reward shapes — a Search-R1-faithful exact-match-only reward where a match against the reference answer supplies the reward, a dense token-F1 reward giving partial credit for word overlap, and a version adding a 0.1 format floor — and exact-match-only proves worst at every seed while token-F1 carries the gains. Stratified GRPO trains Qwen2.5-3B search agents with exact match as the training reward but changes credit assignment instead, using Stratified Advantage Normalization to compute advantages locally within strata of structurally homogeneous trajectories, gaining up to 11.3 points over GRPO. The underlying reward designs come from larger reference recipes — Search-R1 rewards only exact match on the final answer, ReSearch uses token-F1 with a small format floor — but such results are reported almost exclusively at 3B to 32B parameters.

## Evidence

- The study trains Qwen3.5-0.8B with GRPO and an interleaved Wikipedia-search tool on MuSiQue ("We train Qwen3.5-0.8B with Group Relative Policy Optimization (GRPO) and an interleaved Wikipedia-search tool on MuSiQue") [source](https://arxiv.org/abs/2609.28765)
- The reward is supplied by a match against the reference answer ("where retrieval grounds the answer and a match against the reference supplies the reward") [source](https://arxiv.org/abs/2609.28765)
- Three reward shapes are ablated over three seeds each ("varying only the reward across three shapes over three seeds each") [source](https://arxiv.org/abs/2609.28765)
- The Search-R1-faithful exact-match-only reward is worst of the three at every seed ("The Search-R1-faithful exact-match-only reward is the worst of the three at every seed at the matched training horizon") [source](https://arxiv.org/abs/2609.28765)
- Exact-match-only is worst even on exact match, the metric it optimises ("and it is worst even on exact match, the metric it directly optimises") [source](https://arxiv.org/abs/2609.28765)
- The sparse exact-match reward is the wrong starting point for models of this size ("the sparse exact-match reward, RLVR’s default in mathematics and code, is the wrong starting point for models of this size") [source](https://arxiv.org/abs/2609.28765)
- Reason-over-search results are reported almost exclusively at 3B to 32B parameters ("Its results are reported almost exclusively at 3B to 32B parameters, on previous model generations") [source](https://arxiv.org/abs/2609.28765)
- One reward shape is F1 with a 0.1 format floor ("the reward node branches into the three ablated shapes (F1 with a 0.1 format floor, F1-only, and sparse EM-only)") [source](https://arxiv.org/abs/2609.28765)
- Token-F1 gives partial credit for word overlap ("Token-F1 gives partial credit for word overlap") [source](https://arxiv.org/abs/2609.28765)
- In the ablation, token-F1 carries the gains ("the dense token-F1 reward carries the gains") [source](https://arxiv.org/abs/2609.28765)
- Stratified GRPO trains Qwen-2.5-3B models with exact match as the training reward ("We conduct experiments on the Qwen-2.5-3B Base and Instruct models") [source](https://arxiv.org/abs/2510.06214)
- Stratified GRPO uses exact match as the training reward ("We use Exact Match (EM) as the training reward") [source](https://arxiv.org/abs/2510.06214)
- SAN partitions trajectories into homogeneous strata and computes advantages locally ("partitions trajectories into homogeneous strata based on their structural properties and computes advantages locally within each stratum") [source](https://arxiv.org/abs/2510.06214)
- Stratified GRPO outperforms GRPO by up to 11.3 points ("Stratified GRPO consistently and substantially outperforms GRPO by up to 11.3 points") [source](https://arxiv.org/abs/2510.06214)
- ReSearch uses a token-F1 reward with a small format floor ("ReSearch [3] trains the same behaviour with GRPO and a token-F1 reward carrying a small partial-credit format floor") [source](https://arxiv.org/abs/2609.28765)
- Search-R1 rewards only exact match on the final answer ("masking retrieved tokens from the policy-gradient loss and rewarding only exact match on the final answer") [source](https://arxiv.org/abs/2609.28765)

## Checks

- 16 claims have an exact quote, checked by code. 0 were removed because their quote was not in the source.

## Setup and cost

- task: research, model: deepseek, search: parallel, coder: loop, checker: hidden_tests, send_back: 2, language: English, budget_usd: 0.1
- US$0.004, 15 calls to the model, 13 seconds

| Stage | US$ | Seconds |
|:--|--:|--:|
| search | 0.0038 | 13 |
