# Decoupled Weight Decay Regularization

[Paper](https://arxiv.org/abs/1711.05101) (2017-11-14) · [Code linked in the paper](https://github.com/GLambard/AdamW_Keras) (licence: unknown) · [Our code](code/)

**In our tiny synthetic linear-regression test, decoupled AdamW shrank the parameter norm more than the L2-coupled Adam baseline but had much worse training MSE, so this experiment does not confirm the paper's advantage.**

> **Note by the authors of this repository, after reading the report.** Three things are wrong or misleading:
>
> - The comparison is not fair. Both sides use the same decay value (0.05), but AdamW takes it directly from the weights in every step, so it pulls much harder. The paper searches the best value for each side. The automatic review did not see this.
> - The code of the authors is public: [adam.lua](https://github.com/loshchil/AdamW-and-SGDW/blob/master/UPDATETORCHFILES/adam.lua). Our tool did not show `.lua` files, and the agent said that the file was not there. This is corrected now.
> - It says that only one seed was used. There are three, as the table shows.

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


The linked author repository loshchil/AdamW-and-SGDW appears as a copy of the Shake-Shake code and contains only README, a datasets README and a readme telling users to copy adam.lua and sgd.lua from UPDATETORCHFILES into Torch's optim directory, but those optimizer files are not retrievable, so the authors' implementation itself is not inspectable. The actual method code comes from third-party ports: a Keras AdamW and a Caffe AdamW/AdamWR solver.

- **AdamW update with decoupled weight decay (Algorithm 2):** `GLambard/AdamW_Keras/AdamW.py`. Bias-corrected Adam step p_t = p - eta_t*(lr_t*m_t/(sqrt(v_t)+eps)) followed by a separate subtraction of eta_t*w_d*p, i.e. decay applied outside the gradient and not inside v_t
- **Bias correction folded into the learning rate:** `GLambard/AdamW_Keras/AdamW.py`. lr_t = lr * sqrt(1-beta2^t)/(1-beta1^t) is computed once and multiplied by uncorrected m_t, instead of forming mhat_t and vhat_t separately
- **Normalized weight decay lambda = lambda_norm*sqrt(b/(B*T)):** `GLambard/AdamW_Keras/AdamW.py`. w_d = weight_decay*sqrt(batch_size/(samples_per_epoch*epochs)) is recomputed at every update from three constructor arguments rather than being passed pre-normalized
- **Schedule multiplier eta_t (SetScheduleMultiplier):** `GLambard/AdamW_Keras/AdamW.py`. Hard-coded eta_t = 1. for simple AdamW; the docstring notes it could be fixed, decayed or used for warm restarts (AdamWR 'to come'), which is not implemented
- **Learning-rate decay option:** `GLambard/AdamW_Keras/AdamW.py`. A Keras-style inverse-time decay lr*(1/(1+decay*iterations)) is applied in addition to the paper's eta_t scheme
- **AdamWR cosine schedule with warm restarts (eta_t = 0.5+0.5cos(pi*T_cur/T_i), T_i *= T_mult):** `Yagami123/Caffe-AdamW-AdamWR/adamwr_solver.cpp`. Computes index = floor(log(floor(iter_/cosine_decay_steps)+1)/log(cosine_decay_mult)), sums T_pre = T_i-1 steps of the geometric restart lengths, then T_cur = iter_ - T_pre, T_i = mult^index * cosine_decay_steps, yita = 0.5+0.5*cos(pi*T_cur/T_i)
- **AdamW with eta_t applied to both the adaptive term and the decay term:** `Yagami123/Caffe-AdamW-AdamWR/adamwr_solver.cpp`. CPU path forms diff = eta*(lr*correction*m/(sqrt(v)+delta) + local_decay*theta) via caffe_cpu_scale, caffe_axpy, caffe_cpu_scale; the CUDA kernel does the same per element
- **AdamW without restarts (fixed eta_t=1):** `Yagami123/Caffe-AdamW-AdamWR/adamwr_solver.cpp`. with_restart=false leaves yita = 1, so weight_decay is applied directly without the paper's sqrt(b/(B*T)) normalization

- Difference: The linked author repo does not ship adam.lua/sgd.lua in the retrievable tree, so the paper's exact SGDW/AdamW code and its SGDW-with-zeroth-power normalization cannot be checked against it.
- Difference: GLambard/AdamW_Keras applies eta_t=1 always: no cosine annealing and no warm restarts (AdamWR/SGDWR are not implemented), whereas the paper describes AdamWR as part of the method.
- Difference: GLambard/AdamW_Keras stores and multiplies the bias correction into the learning rate (lr_t*uncorrected m_t/(sqrt(v_t)+eps)) and never divides v_t by (1-beta2^t), unlike the paper's mhat_t/sqrt(vhat_t) formulation.
- Difference: GLambard/AdamW_Keras adds an extra Keras inverse-time 'decay' on the learning rate, a mechanism absent from the paper.
- Difference: GLambard/AdamW_Keras passes batch_size, samples_per_epoch and epochs as optimizer constructor arguments and re-derives the normalized weight decay inside get_updates, an interface choice not described in the paper.
- Difference: Yagami123/Caffe-AdamW-AdamWR implements only AdamW/AdamWR, not SGDW, and offers no normalization of weight decay by batch size and epochs.
- Difference: Yagami123/Caffe-AdamW-AdamWR counts restarts in iterations (cosine_decay_steps as iteration count, 'cosine_decay_mult' as T_mult) where the paper describes T_cur and T_i in epochs.
- Difference: sgugger/Adam-experiments does not implement the optimizer; it relies on fastai's TrainingPhase with wd_loss=False for decoupled decay.

## What the agent learned

- For adaptive optimizers, L2 regularization in the gradient is rescaled per parameter, so it is not equivalent to direct weight decay as in plain SGD.
- Decoupling weight decay from the learning rate makes the two hyperparameters more independent.
- Optimal weight decay shrinks with training budget, so a normalized weight decay is proposed to transfer across budgets.
- Cosine annealing with warm restarts helps Adam as well as SGD.
- Comparing at equal training loss separates convergence speed from generalization.

## What it implemented

- adamw_step: Adam with decoupled weight decay as a direct parameter update.
- adam_l2_step: the same update, but with weight decay folded into the gradient only.
- train_model: a minibatch linear-regression trainer with per-step reshuffling.
- cosine_eta: the cosine-annealing learning-rate multiplier.

## How

- Built a synthetic noisy linear dataset with 64 points and two parameters, using a fixed seed.
- Trained both optimizers for 300 full-batch steps with identical settings.
- Measured final training MSE over all points and the Euclidean norm of the final parameters.

## Results

- Decoupled AdamW final MSE: 1.56; L2-coupled baseline MSE: 0.00476.
- Decoupled AdamW parameter norm: 1.19; baseline parameter norm: 2.19.
- Decoupled decay gave the smaller parameter norm, as expected, but the baseline had much lower MSE, so the method did not beat the baseline on loss.

| Result | Mean | Seeds 0, 1, 2 | What it means |
|:--|--:|:--|:--|
| mse | 1.56 | 1.67, 1.59, 1.4 | final training mean squared error of the decoupled AdamW run; lower is better |
| theta_norm | 1.19 | 1.19, 1.2, 1.19 | Euclidean norm of the final theta from the decoupled AdamW run; smaller means stronger effective shrinkage at the same loss |
| baseline_mse | 0.00476 | 0.0048, 0.00459, 0.0049 | final training mean squared error of the L2-coupled Adam baseline; lower is better |
| baseline_theta_norm | 2.19 | 2.2, 2.19, 2.19 | Euclidean norm of the final theta from the L2-coupled Adam baseline |

## What this does not say

- Do not conclude that decoupled weight decay generalizes worse than L2 in general; this is a tiny synthetic 1-D linear regression, not image classification.
- Do not conclude that the paper's numbers are confirmed or rejected; our experiment is too small and too synthetic.
- Do not conclude anything about SGDW, which was not implemented.
- Do not conclude that cosine annealing, warm restarts, or normalized weight decay were tested; they were coded but not used in the comparison.
- Only one seed and full-batch training were used, so the large MSE gap may come from the fixed settings rather than from the method itself.
- The contract's train_model example prose about the final parameters does not match the stated update formula; we followed the formula.
- Simplified: Tiny synthetic 1-D linear regression instead of ResNet on CIFAR-10/ImageNet32x32
- Simplified: Two parameters instead of 11.6M-25.6M
- Simplified: Fixed schedule multiplier eta_t = 1; cosine annealing and warm restarts are implemented but not used in the comparison
- Simplified: No normalized weight decay by sqrt(b/(B*T))
- Simplified: Full batch of 64 points instead of batch size 128 over 1800 epochs

## Checks

- 14 of 14 hidden tests pass.
- Review of the comparison: 0 serious problems left, 0 found earlier and sent back.
- 10 claims about the paper and 6 about its code have an exact quote, checked by code.
- The numbers come from running the final files again in a new container, not from the model.

## Setup and cost

- task: paper, model: deepseek, search: parallel, coder: loop, thinking: code, context: summary, checker: hidden_tests, send_back: 2, language: English, budget_usd: 0.15
- US$0.015, 28 calls to the model, 174 seconds

| Stage | US$ | Seconds |
|:--|--:|--:|
| read | 0.0013 | 11 |
| look at the code | 0.0021 | 35 |
| plan | 0.0071 | 81 |
| write hidden tests | 0.0009 | 7 |
| implement | 0.0024 | 27 |
| check | 0.0002 | 4 |
| report | 0.0006 | 5 |
