# Which paper introduced GRPO, and how does it avoid the value model of PPO?

GRPO was introduced in the DeepSeekMath paper (arXiv:2402.03300), which presents it as a variant of PPO for improving mathematical reasoning while reducing memory usage. Rather than learning a value function, GRPO drops the value model entirely and estimates the baseline from group scores: for each question it samples a group of outputs from the old policy, scores them with a reward model, and normalizes the rewards by subtracting the group mean and dividing by the group standard deviation, using that normalized reward as the advantage for the tokens of the output. This removes the memory and computational burden of PPO's value model, which is typically a model of comparable size to the policy model and is hard to train accurately when only the last token receives a reward.

## Evidence

- GRPO was introduced in DeepSeekMath as a variant of PPO. ("we introduce Group Relative Policy Optimization (GRPO), a variant of Proximal Policy Optimization (PPO), that enhances mathematical reasoning abilities") [source](https://arxiv.org/abs/2402.03300)
- GRPO optimizes memory usage compared to PPO. ("while concurrently optimizing the memory usage of PPO") [source](https://arxiv.org/abs/2402.03300)
- GRPO foregoes the value model and estimates the baseline from group scores. ("GRPO foregoes the value model, instead estimating the baseline from group scores, significantly reducing training resources.") [source](https://arxiv.org/abs/2402.03300)
- PPO's value function is typically another model of comparable size, bringing substantial memory and computational burden. ("the value function employed in PPO is typically another model of comparable size as the policy model, it brings a substantial memory and computational burden") [source](https://arxiv.org/abs/2402.03300)
- In the LLM context only the last token is usually assigned a reward, complicating value function training. ("usually only the last token is assigned a reward score by the reward model, which may complicate the training of a value function") [source](https://arxiv.org/abs/2402.03300)
- GRPO uses the average reward of multiple sampled outputs for the same question as the baseline. ("instead uses the average reward of multiple sampled outputs, produced in response to the same question, as the baseline") [source](https://arxiv.org/abs/2402.03300)
- Rewards are normalized by subtracting the group average and dividing by the group standard deviation. ("these rewards are normalized by subtracting the group average and dividing by the group standard deviation") [source](https://arxiv.org/abs/2402.03300)
- Outcome supervision provides the normalized reward at the end of each output and uses it for the advantages of the output's tokens. ("Outcome supervision provides the normalized reward at the end of each output") [source](https://arxiv.org/abs/2402.03300)

## Checks

- 8 claims have an exact quote, checked by code. 0 were removed because their quote was not in the source.

## Setup and cost

- task: research, model: deepseek, search: parallel, coder: loop, thinking: code, context: summary, checker: hidden_tests, send_back: 2, language: English, budget_usd: 0.6
- US$0.001, 5 calls to the model, 40 seconds

| Stage | US$ | Seconds |
|:--|--:|--:|
| search | 0.0011 | 39 |
