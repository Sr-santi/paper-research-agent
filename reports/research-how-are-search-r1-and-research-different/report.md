# How are Search-R1 and ReSearch different in how they train a model to search?

Both methods train purely with RL over interleaved multi-turn search, but Search-R1 defaults to PPO (also supporting GRPO) and stabilizes training with loss masking that excludes retrieved tokens from the policy-gradient objective, while ReSearch uses GRPO and instead treats search as an explicit part of the reasoning chain via &lt;search>/&lt;result> tags. Their rewards differ most: Search-R1 uses a purely outcome-based rule reward (exact match) and deliberately omits format rewards, whereas ReSearch combines an F1 answer reward with a format reward giving 0.1 credit for correct format when the answer is wrong. Their data and scale also differ: Search-R1 trains on merged NQ+HotpotQA with top-3 E5-retrieved passages and 3B/7B Qwen2.5 models, while ReSearch trains on MuSiQue only (5 rollouts, KL coefficient 0.001) on 7B/32B Qwen2.5 models.

> **Note by the authors of this repository, after reading the report.** One difference is wrong: ReSearch also ignores the retrieved text when it trains ([its paper](https://arxiv.org/abs/2503.19470), "Retrieval Result Masking").

## Evidence

- Search-R1 applies loss masking so the policy gradient is computed only over LLM-generated tokens, excluding retrieved content. ("loss masking for retrieved tokens, ensuring the policy gradient objective is computed only over LLM-generated tokens, excluding retrieved content from the optimization process") [source](https://arxiv.org/abs/2503.09516)
- Search-R1 is compatible with PPO and GRPO, with PPO as the default method. ("Unless stated otherwise, PPO is used as the default RL method, and a detailed comparison between PPO and GRPO is provided in Section 5.1") [source](https://arxiv.org/abs/2503.09516)
- Search-R1 uses a rule-based reward consisting solely of final outcome rewards without format rewards. ("we adopt a rule-based reward system that consists solely of final outcome rewards, which assess the correctness of the model’s response") [source](https://arxiv.org/abs/2503.09516)
- Search-R1 does not incorporate format rewards, unlike DeepSeek-R1. ("Unlike Guo et al. (2025), we do not incorporate format rewards, as our learned model already demonstrates strong structural adherence.") [source](https://arxiv.org/abs/2503.09516)
- Search-R1 trains on the merged training sets of NQ and HotpotQA and retrieves 3 passages. ("we merge the training sets of NQ and HotpotQA to form a unified dataset for Search-R1 and other fine-tuning based baselines") [source](https://arxiv.org/abs/2503.09516)
- Search-R1 experiments use Qwen-2.5-3B and Qwen-2.5-7B base/instruct models with E5 retrieval. ("For retrieval, we use the 2018 Wikipedia dump (Karpukhin et al., 2020) as the knowledge source and E5 (Wang et al., 2022) as the retriever") [source](https://arxiv.org/abs/2503.09516)
- ReSearch uses GRPO as its learning algorithm, estimating baselines from a group of rollouts. ("we use Group Relative Policy Optimization (GRPO) as the learning algorithm, which estimate the baseline from a group of rollouts instead of training a separate critic model in Proximal Policy Optimization (PPO)") [source](https://arxiv.org/abs/2503.19470)
- ReSearch treats search operations as part of the reasoning chain, with search results influencing subsequent thinking. ("We treat the search operation as part of the chain-like reasoning process, and the search operation will interact with text-based thinking") [source](https://arxiv.org/abs/2503.19470)
- ReSearch's reward has two parts: an answer reward via F1 and a format reward checking tags and the boxed answer. ("Our reward function considers following two parts: answer reward and format reward.") [source](https://arxiv.org/abs/2503.19470)
- ReSearch gives a 0.1 reward when the F1 score is zero but the format is correct. ("0.1,&\text{if f1 score is 0 and format is correct}") [source](https://arxiv.org/abs/2503.19470)
- ReSearch trains only on the MuSiQue training set, evaluating on multi-hop benchmarks. ("we only use the data from training set of MuSiQue [32], since it has various types of multi-hop questions and constructed via fine-grained quality control") [source](https://arxiv.org/abs/2503.19470)
- ReSearch uses 5 rollouts, KL coefficient 0.001, and trains Qwen2.5-7B(-Instruct) and Qwen2.5-32B(-Instruct). ("We train ReSearch on Qwen2.5-7B(-Instruct) and Qwen2.5-32B(-Instruct) models and conduct extensive experiments.") [source](https://arxiv.org/abs/2503.19470)
- ReSearch's implementation details list 5 rollouts and KL loss coefficient 0.001. ("Number of Rollout | 5 | Rollout Temperature | 1.0 | KL Loss Coefficient | 0.001 | Clip Ratio | 0.2") [source](https://arxiv.org/abs/2503.19470)
- Both methods avoid supervised reasoning data and use RL over search rollouts. ("we don’t provide any supervised data on reasoning steps for LLMs to imitate, instead, we leverage reinforcement learning") [source](https://arxiv.org/abs/2503.19470)

## Checks

- 14 claims have an exact quote, checked by code. 0 were removed because their quote was not in the source.

## Setup and cost

- task: research, model: deepseek, search: parallel, coder: loop, thinking: code, context: summary, checker: hidden_tests, send_back: 2, language: English, budget_usd: 0.6
- US$0.002, 6 calls to the model, 25 seconds

| Stage | US$ | Seconds |
|:--|--:|--:|
| search | 0.0018 | 25 |
