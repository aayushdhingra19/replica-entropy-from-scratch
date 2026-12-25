# Requirements and acceptance criteria

Written before the implementation. If a criterion changes later, the change and the
reason are recorded under "Changes" at the bottom.

## Goal

Implement the method of Gabrié et al., [*Entropy and mutual information in models of deep
neural networks*](https://arxiv.org/abs/1805.09785) (NeurIPS 2018), and repeat its main
numerical experiments:

1. the replica formula for the entropy of a hidden layer (Claim 1),
2. the comparison with sample-based estimators (Figure 2),
3. training with USV layers on a linear task, where the answer is known exactly (Figure 3),
4. training with USV layers on a nonlinear classification task (Figure 4).

## Sources

| Source | Use |
|---|---|
| [Paper and supplement](https://arxiv.org/abs/1805.09785), v2 | The only specification. Equation numbers refer to it. |
| [dnner](https://github.com/sphinxteam/dnner) at `1845716` | The authors' solver. Used only to compare numbers. It has no licence, so no code is taken from it. |
| [learning-synthetic-data](https://github.com/marylou-gabrie/learning-synthetic-data) at `d341744` | The authors' training code. Read for settings the paper does not state. |

## What has to be built

| Piece | Where in the paper |
|---|---|
| Replica potential | Eq. 3, with F from Eq. 6 |
| Scalar channels for linear, ReLU and hardtanh | Eqs. 4 and 5 |
| Fixed-point solver, two starting points, lowest value wins | Supplement, "Solving saddle-point equations" (ML-VAMP state evolution) |
| Mutual information from entropy | Supplement, "Mutual information from entropy" |
| Exact entropy of a linear network | Supplement, "Equivalence in linear case" |
| Kolchinsky and Kraskov entropy estimators | Section 3.1 |
| USV layers: W = U S V, only the diagonal S is trained | Section 2, Eq. 7 |
| Teacher-student and generative-recognition data | Section 2 |

## Settings the paper leaves open

| Setting | Choice | Why |
|---|---|---|
| "min" over θ in Eq. 6 | Stationary point | For Gaussian matrices F(x) = αx is known. It is reached at θ = x, which is a maximum in θ. A literal minimum does not exist: the expression falls without limit as θ → −∞. |
| Learning rate, batch size | 0.01; 50 for regression, 100 for classification | Defaults in the authors' example scripts. The supplement states 0.01 and 50 for its regression task. |
| Kernel width in the Kolchinsky estimator | Leave-one-out maximum likelihood | The paper only says the mixture is "fitted". |
| Distance in the Kraskov estimator | Largest coordinate difference, k = 3 | In Figure 2 the hardtanh curve levels off at log 4 = 1.386. That is what this distance gives when every coordinate is ±1. |
| Units | Nats, divided by the number of inputs of the chain | Eq. 2. In the classification task the chain starts at the 100-dimensional code. |

## Acceptance criteria

### The formula

- **F1** Linear networks: replica and exact entropy differ by less than 0.005 nats per input unit, for 1 to 3 layers of width 1000, both widening and narrowing.
- **F2** The simplified potential used in the code equals Eq. 3 with Eq. 6, evaluated literally, within 1e-8.
- **F3** Every solution is a stationary point of Eq. 3: all partial derivatives, taken numerically, vanish.
- **F4** Scalar channels agree with brute-force numerical integration within 1e-6.
- **F5** Entropies agree with the authors' dnner within 1e-3 on random linear, ReLU and hardtanh networks.
- **F6** One nonlinear layer agrees with a direct Monte Carlo estimate of the entropy that does not use the replica method.

### The experiments

- **E1** Figure 2 at full size (n = 1000, 1000 samples). Both sample-based estimators lie above the replica value for the linear network; hardtanh entropy rises and then falls with the weight scale; the ReLU slope is half the linear slope.
- **E2** Figure 3. The test loss approaches 0.01, the variance of the label noise and the lowest
  mean squared error possible. (The paper reports 0.0048 with the same noise. A plain mean cannot go that low, so its
  loss must be scaled differently or its noise smaller.) Mutual information increases during training, and the replica error falls as the width grows.
- **E3** Figure 4. Test accuracy of at least 0.98 for both activations, with the direction of mutual information in all four layers compared with the paper's.

Any experiment run at reduced size is labelled as such next to its result.

### Reproducibility

- **R1** From a fresh clone, the README commands install, test and run a quick version.
- **R2** Every number and figure in the README traces to a file in `results/`.
- **R3** Planted bugs in the core code are caught by the tests.

## Outcomes

| | Met? | Evidence |
|---|---|---|
| F1 | yes | `test_linear_networks_match_the_exact_answer` |
| F2, F3 | yes | `test_solution_is_a_stationary_point_of_the_papers_potential` |
| F4 | yes | `tests/test_channels.py` |
| F5 | **no** | 21 of 24 networks. Explained under "Changes". |
| F6 | mostly | 7 of 8 cases within 1.5 standard errors; the simulation has not converged in the other one ([output](results/checks/monte_carlo.txt)) |
| E1 | yes | [Data](results/figure2/figure2.json) |
| E2 | partly | Mutual information rises and the error falls with the width. The final test loss is 0.011 to 0.012 at widths 400 and 800, but up to 0.018 at width 100, which 150 epochs do not finish training ([data](results/figure3)). |
| E3 | yes | 0.990 for ReLU and 0.996 for hardtanh. I(X; T) falls in all layers, as in the paper ([data](results/figure4)). |
| R1 | yes | Commands run in a fresh clone with a new environment |
| R2 | mostly | Not in `results/`: running times, numbers read from the paper, the 0.984 limit for noisy inputs, and the comparison of starting points |
| R3 | yes | [List](results/checks/planted_bugs.txt) |

## Reduced or different settings

| Experiment | Here | Paper |
|---|---|---|
| Figure 3, widths | 100, 200, 400, 800 | 100 to 1500 |
| Figure 3, epochs | 150 at learning rate 0.01 | about 500; its curves suggest 0.001 |
| Figure 3, samples per input | 100 | "a few hundreds"; 100 in the authors' example |
| Figure 3, error | mean over 24 logged epochs | mean and maximum over all epochs |
| Figure 4, hardtanh | 250 epochs at 0.01 | 2500 epochs, probably at 0.001 |
| Training loss | measured after each epoch | running average during the epoch (Keras) |

## Changes

- **F5 is not met as worded.** 21 of 24 networks agree within 1e-3, most of them within 1e-8. In two others dnner's
  integral for observed hardtanh units is slightly off, which a brute-force calculation confirms. In the last one
  dnner diverges ([output](results/checks/dnner.txt)).
- **Reason for the choice about Eq. 6.** The first version of the settings table said that the true minimum gives a wrong value.
  There is no minimum. The choice itself is unchanged.
- **More starting points than the paper.** Its two starting points miss the lowest solution in some networks
  with three hardtanh layers. The solver now also starts from every state in between, which makes L + 1 starts for L layers. It made no difference in the paper's experiments.

- **Training noise in Figure 4.** The paper adds noise of variance 0.01 to the inputs X. A perfect
  classifier could then reach an accuracy of only 0.984, but the paper reports 0.991 and 0.996. In the authors'
  code the noise is a Keras `GaussianNoise` layer, which does nothing when `predict` generates
  the data. The main runs here therefore train without it, and one run with it is reported for comparison. The entropy
  calculation keeps the noise, as in the paper.
- **The paper's loss in Figure 3**, 0.0048, has the same explanation. The labels here do have the noise described
  in the paper, so the limit is 0.01, as E2 says. E2's own two guesses about the difference are left as written.
- **Learning rate for hardtanh in Figure 4.** At 0.01, everything happens ten times earlier than in the paper:
  I(X; T₂) peaks near epoch 23 instead of 230. The paper's run must have used 0.001. This project keeps 0.01 and
  trains for 250 epochs instead of 2500. The ReLU run matches the paper's at 0.01.

## Not included

The proof of Theorem 1, the MNIST experiment, activations other than piecewise linear ones,
and the 10-layer regression experiment in the supplement.
