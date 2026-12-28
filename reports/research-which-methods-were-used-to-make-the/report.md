# Which methods were used to make the first image of the black hole M87*?

The first M87* image was produced by the Event Horizon Telescope from April 2017 1.3 mm observations using a two-stage, blind imaging procedure. In stage one, four independent teams that could not communicate produced images with both an established deconvolution method (CLEAN, implemented in DIFMAP) and regularized maximum likelihood (RML) methods, using the eht-imaging and SMILI libraries with regularizers such as maximum entropy, sparsity, total variation and total squared variation. In stage two, scripted pipelines were run over large parameter surveys on synthetic data and compared to ground-truth images to select parameters objectively, and the ring diameter and asymmetry proved stable and insensitive to the choice of imaging technique.

## Evidence

- The first EHT images of M87 used April 2017 observations at 1.3 mm wavelength. ("We present the first Event Horizon Telescope (EHT) images of M87, using observations from April 2017 at 1.3 mm wavelength.") [source](https://arxiv.org/abs/1906.11241)
- The collaboration used a two-stage imaging procedure. ("To assess the reliability of these results, we implemented a two-stage imaging procedure.") [source](https://arxiv.org/abs/1906.11241)
- Four blind teams produced images using CLEAN and regularized maximum likelihood. ("four teams, each blind to the others' work, produced images of M87 using both an established method (CLEAN) and a newer technique (regularized maximum likelihood)") [source](https://arxiv.org/abs/1906.11241)
- Imaging was done in four independent teams that did not communicate. ("we separately imaged M87 in four imaging teams. These imaging teams did not communicate about their methods or findings while analyzing the M87 data.") [source](https://arxiv.org/abs/1906.11241)
- The second stage used synthetic data and ground-truth comparison to select parameters objectively. ("we reconstructed synthetic data from a large survey of imaging parameters and then compared the results with the corresponding ground truth images.") [source](https://arxiv.org/abs/1906.11241)
- CLEAN imaging for the Letter used the DIFMAP software. ("For the CLEAN imaging in this Letter, we used the DIFMAP software (Shepherd 1997, 2011).") [source](https://arxiv.org/abs/1906.11241)
- Scripted pipelines were built for one established and two EHT-tailored libraries. ("we developed scripted imaging pipelines for one established (DIFMAP) and two EHT-tailored imaging libraries (eht-imaging and SMILI)") [source](https://arxiv.org/abs/1906.11241)
- The eht-imaging pipeline used four regularization terms: maximum entropy, the l1 norm, total variation and total squared variation. ("the relative weights of four regularization terms: MEM") [source](https://arxiv.org/abs/1906.11241)
- SMILI reconstructed images from low-band EHT data using weighted-l1, TV and TSV regularizers. ("we reconstructed images using low-band EHT data and utilized weighted") [source](https://arxiv.org/abs/1906.11241)
- SMILI's weighted-l1 regularizer favors sparsity using a circular Gaussian prior image as a soft mask. ("using a circular Gaussian prior image as a "soft mask," which increasingly penalizes pixel intensities farther from the image center") [source](https://arxiv.org/abs/1906.11241)
- TV favors sparsity in the gradient domain while TSV favors overall image smoothness. ("TV favors sparsity in the gradient domain (leading to piecewise-smooth images), and TSV favors overall image smoothness") [source](https://arxiv.org/abs/1906.11241)
- Ring diameter and asymmetry were insensitive to imaging technique. ("the ring diameter and asymmetry remained stable, insensitive to the choice of imaging technique") [source](https://arxiv.org/abs/1906.11241)
- A large parameter survey was conducted for each of the three pipelines. ("For each method, we conducted a parameter survey") [source](https://arxiv.org/abs/1906.11241)
- Scripted pipelines were designed in three software packages. ("we designed scripted imaging pipelines in three software packages: DIFMAP, eht-imaging, and SMILI") [source](https://arxiv.org/abs/1906.11241)

## Checks

- 14 claims have an exact quote, checked by code. 0 were removed because their quote was not in the source.

## Setup and cost

- task: research, model: deepseek, search: parallel, coder: loop, thinking: code, context: summary, checker: hidden_tests, send_back: 2, language: English, budget_usd: 0.6
- US$0.003, 16 calls to the model, 125 seconds

| Stage | US$ | Seconds |
|:--|--:|--:|
| search | 0.0033 | 125 |
