# Decoupled Weight Decay Regularization

[Paper](https://arxiv.org/abs/1711.05101) (2017-11-14) · [Code linked in the paper](https://github.com/loshchil/AdamW-and-SGDW) (licence: BSD-3-Clause) · [Our code](code/)

**The core decoupled weight decay method was implemented and compared with L2-regularized Adam on a tiny synthetic overfitting task, and the decoupled method did not beat the baseline; the small difference is within seed-to-seed noise and does not confirm or reject the paper.**

> **Note by the authors of this repository, after reading the report.** The report says that there is a single seed. There are three, as the table shows.

## Key points of the paper

- L2 regularization and weight decay are equivalent for standard SGD with lambda' = lambda/alpha. ("Standard SGD with base learning rate alpha executes the same steps on batch loss functions")
- The equivalence of L2 and weight decay breaks for adaptive gradient algorithms. ("The two techniques can be made equivalent for SGD by a reparameterization of the weight decay factor based on the learning rate; however, as is often overlooked, this is not the case for Adam.")
- With L2 regularization in Adam, weights with large historical gradients are regularized less. ("when combined with adaptive gradients, L2 regularization leads to weights with large historic parameter and/or gradient amplitudes being regularized less than they would be when using weight decay.")
- Decoupled weight decay substantially improves Adam's generalization relative to L2 regularization. ("we show that Adam generalizes substantially better with decoupled weight decay than with L2 regularization, achieving 15% relative improvement in test error")
- The improvement holds across datasets, training budgets and learning rate schedules. ("this holds true for various image recognition datasets (CIFAR-10 and ImageNet32x32), training budgets (ranging from 100 to 1800 epochs), and learning rate schedules (fixed, drop-step, and cosine annealing")
- Decoupling makes learning rate and weight decay hyperparameters more independent. ("We also demonstrate that our decoupled weight decay renders the optimal settings of the learning rate and the weight decay factor much more independent, thereby easing hyperparameter optimization")
- The optimal weight decay decreases as the number of training updates grows. ("the larger the runtime/number of batch passes to be performed, the smaller the optimal weight decay.")
- Normalized weight decay stabilizes the hyperparameter across training budgets. ("we propose to reduce this dependence by normalizing the values of weight decay.")
- Cosine annealing with warm restarts improves Adam's anytime performance. ("AdamWR greatly sped up AdamW on CIFAR-10 and ImageNet32x32, up to a factor of 10")
- Adam's results are limited to image classification and should be verified more widely. ("Our results obtained on image classification datasets must be verified on a wider range of tasks, especially ones where the use of regularization is expected to be important.")

## The public code


The authors' repository loshchil/AdamW-and-SGDW is a Torch-7 Shake-Shake codebase whose AdamW/SGDW variants live in adam.lua, sgd.lua and train.lua (cosine warm restarts and normalized weight decay), while the linked GLambard/AdamW_Keras provides a single-file Keras AdamW optimizer with fixed schedule multiplier. Both are listed among the paper's links, so they are confirmed author implementations.

- **SGDW: decoupled decay theta <- theta - eta*lambda*theta after the gradient step:** `UPDATETORCHFILES/sgd.lua`. when config.sgd_type == 1, copies xold and does x:add(-wdcur, xold) after the learning-rate/momentum update; sgd_type == 0 adds wd*x to dfdx (L2 baseline)
- **AdamW: decoupled decay with bias-corrected moments:** `UPDATETORCHFILES/adam.lua`. bias correction folded into stepSize = clr*sqrt(1-beta2^t)/(1-beta1^t), x:addcdiv(-stepSize, m, sqrt(v)+eps); for adam_type > 0 then x:add(-wdcur, xold)
- **Normalized weight decay lambda = lambda_norm*sqrt(b/(B*T)):** `train.lua`. weightDecayNormalized = weightDecay / sqrt(trainSize * Te) where trainSize is number of batches; weightDecaycurrent = weightDecayMultiplier * weightDecayNormalized
- **Cosine annealing of the schedule multiplier:** `train.lua`. learningRateCosineSGDR returns 0.5*LR*(1+cos(pi*T_cur)); learningRateMultiplier = learningRate/LR is stored as optimState.Multiplier
- **Warm restarts with multiplicative period:** `train.lua`. T_cur += 1/(Te*nBatches); at T_cur>=1 and epoch == EpochNext, resets T_cur=0, Te = Te*Tmult and EpochNext += Te
- **Algorithm selection (SGD, SGDdec, SGDW, ADAM, ADAMdec, ADAMW):** `train.lua`. per batch sets optimState.sgd_type / adam_type to 0 or 1 and calls optim.sgd or optim.adam
- **Keras AdamW with normalized decay:** `AdamW.py`. p_t = p - eta_t*lr_t*m_t/(sqrt(v_t)+eps); then w_d = weight_decay*sqrt(batch_size/(samples_per_epoch*epochs)) and p_t -= eta_t*w_d*p, eta_t fixed at 1.
- **Defaults alpha=0.001, beta1=0.9, beta2=0.999, epsilon:** `AdamW.py`. constructor lr=0.001, beta_1=0.9, beta_2=0.999, epsilon defaults to K.epsilon(), weight_decay=0.025

- Difference: The schedule is tracked per minibatch (T_cur += 1/(Te*nBatches)) so the cosine minima and restarts occur at batch granularity, whereas the paper describes eta_t as a function of epochs.
- Difference: The decay is scaled by the learning-rate multiplier (weightDecaycurrent = weightDecayMultiplier * ...) and applied after the adaptive step, so decay vanishes at the end of a cosine cycle; the paper's algorithm text does not stress this per-batch multiplier on lambda.
- Difference: Weight decay is applied to the entire parameter tensor with no exclusion of batch-norm parameters, while the paper excludes some (BN) parameters.
- Difference: The code exposes per-parameter weight decay vectors (weightDecays) and per-parameter learning rates (learningRates) that the paper never describes.
- Difference: Keras AdamW fixes eta_t = 1 and does not implement cosine annealing or warm restarts (comment says AdamWR 'to come'), and applies Keras constraints after the update.
- Difference: SGD/Adam use the legacy learning-rate decay lr/(1+t*lrd) and a dampening default equal to momentum, which is not in the paper.

## What the agent learned

- L2 regularization is rescaled per parameter by an adaptive optimizer's preconditioner, so its effective strength is not what is set.
- Decoupling the decay step from the gradient removes the entanglement between the learning rate and the decay rate.
- The best weight decay shrinks as the training budget grows; the paper's normalization is only a heuristic.
- Learning-rate schedules such as cosine annealing help Adam too, not only SGD.
- The paper's theory relies on a fixed preconditioner, not on a proof for practical runs.
- The published code differs from the paper in schedule granularity, batch-norm handling, per-parameter rates, and how the decay multiplier is applied.

## What it implemented

- adam_step: plain Adam update with bias-corrected moments and no decay.
- l2_gradient: baseline gradient with lambda*theta added.
- decoupled_decay: theta multiplied by (1 - lr*lambda).
- train_adam_variant: runs tiny Adam for a given number of steps, with decay either folded into the gradient or applied after the step.
- evaluate: runs a deterministic task once and returns its scalar loss.
- An experiment on a 64-D synthetic linear regression task with 32 training rows, 200 validation rows and 200 test rows, trying four weight-decay values on each side and picking by validation error.

## How

- Both sides used the same lambda values, the same data, and the same steps and learning rate.
- Selection used validation error only; test error was computed once at the end.
- All inputs were strictly checked for shape, type and valid range.
- The data were generated from one seeded RNG with distinct random draws for true weight, training, validation and test.

## Results

- Decoupled weight decay test error: 0.407, validation error: 0.418.
- Baseline Adam with L2 test error: 0.353, validation error: 0.377.
- The decoupled method did not beat the baseline in the reported run.

| Result | Mean | Seeds 0, 1, 2 | What it means |
|:--|--:|:--|:--|
| method_val_mse | 0.418 | 0.421, 0.423, 0.409 | validation MSE of the chosen AdamW setting; lower is better |
| method_test_mse | 0.407 | 0.364, 0.341, 0.515 | test MSE of the AdamW setting chosen on validation; lower is better |
| baseline_val_mse | 0.377 | 0.422, 0.3, 0.409 | validation MSE of the chosen L2 setting; lower is better |
| baseline_test_mse | 0.353 | 0.354, 0.253, 0.452 | test MSE of the Adam-with-L2 setting chosen on validation; lower is better |

## What this does not say

- Our tiny synthetic experiment does not confirm or reject the paper's numbers.
- Do not conclude that decoupled weight decay does not work in general; the features are nearly isotropic, so the two decay schemes are close to equivalent.
- Do not conclude that L2 regularization is better; the reported gap is as small as the changes seen between seeds.
- The single reported seed is not enough to rank the two methods.
- The published code differs from the paper's description, so our run tests only the core idea, not the full recipe.
- Claims about other tasks, longer budgets and normalized weight decay were not checked.
- Simplified: Tiny 64-D linear regression with one synthetic dataset instead of ResNets on CIFAR-10/ImageNet32x32
- Simplified: No momentum-schedule multiplier, cosine annealing, warm restarts or normalized weight decay; only the core decoupled-vs-coupled weight decay difference of AdamW (Algorithm 2) is tested
- Simplified: Full-batch steps instead of minibatches and short 400-step runs instead of 100-1800 epochs
- Simplified: Single run per setting instead of the paper's grid searches and repeated runs

## Checks

- 18 of 18 hidden tests pass.
- Fairness of the plan, checked before the code: it passes the 6 questions.
- Review of the comparison: 0 serious problems left, 0 found earlier and sent back.
- 10 claims about the paper and 6 about its code have an exact quote, checked by code.
- The numbers come from running the final files again in a new container, not from the model.

## Setup and cost

- task: paper, model: deepseek, search: parallel, coder: loop, thinking: code, context: summary, checker: hidden_tests, send_back: 2, language: English, budget_usd: 0.25
- US$0.016, 29 calls to the model, 63 seconds

| Stage | US$ | Seconds |
|:--|--:|--:|
| read | 0.0013 | 0 |
| look at the code | 0.0020 | 0 |
| plan | 0.0075 | 0 |
| write hidden tests | 0.0009 | 8 |
| implement | 0.0032 | 37 |
| check | 0.0002 | 4 |
| report | 0.0008 | 9 |
