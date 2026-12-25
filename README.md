# Replica entropy from scratch

How much does a hidden layer of a neural network know about its input? Measuring this from
samples fails for wide layers. Gabrié et al. compute it from the weights instead, with a formula
from statistical physics: [*Entropy and mutual information in models of deep neural
networks*](https://arxiv.org/abs/1805.09785) (NeurIPS 2018).

This is an independent implementation of that formula and of the paper's three main experiments,
with checks against exact answers.

## Results

### Sample-based estimators are far off (Figure 2)

Entropy of the two layers of a random network with 1000 units per layer, as the weights grow.
For the linear network the exact answer is known.

![Entropy of random networks](results/figure2/entropy.png)

- The replica formula is within 0.0011 nats per input of the exact entropy. The two estimators that only see
  samples are 0.65 to 1.63 too high.
- For ReLU the entropy grows half as fast as for a linear network, because half of the units are off. The sample-based
  estimators miss this.
- For hardtanh the entropy rises and then falls: large weights push the units to ±1.

This is the full size used in the paper, averaged over 3 random networks.

### The formula stays right during training (Figure 3)

The formula assumes random weights, and training could break that. The paper's answer is the *USV layer*:
W = U S V, where U and V stay random and only the diagonal S is trained. A linear network shows whether it works,
since the exact value can be computed after every epoch.

![Training a linear network](results/figure3/linear.png)

The formula follows the exact value. Its mean squared error falls about 90 times from width 100 to
width 800 (5 runs each). Mutual information *rises* here while the network learns, so a network can generalise
without compression. The paper goes up to width 1500 and trains for more epochs, probably with a smaller learning rate.

### Compression in a deep network (Figure 4)

A network with layers 500-1000-500-250-100-2 learns to classify correlated inputs. The width and the
250,000 training samples are the paper's.

![Training two deep networks](results/figure4/training.png)

| | Test accuracy | Paper | Test loss | Paper |
|---|---|---|---|---|
| ReLU | 0.990 | 0.991 | 0.023 | 0.020 |
| Hardtanh | 0.996 | 0.996 | 0.011 | 0.011 |

The paper's numbers are the best during training, and its losses come from comments in its LaTeX source on arXiv. The numbers here are
from the last epoch.

In all four layers of both networks, I(X; T) ends lower than it started. Two hardtanh layers first gain information, as in the paper. When
layer 2 starts to compress, the test accuracy is already 0.96, so compression is not what makes the network
generalise at first. Like the paper, this shows no clear link between the two. Each network was trained once.

## What the paper leaves out

Reproducing the results needed some detective work. Details are in [REQUIREMENTS.md](REQUIREMENTS.md).

- **The "min" in Eq. 6 is not a minimum.** The expression has none. The right value is a stationary point, and in cases
  with a known answer it is a maximum.
- **The inputs in Figure 4 cannot have had the noise the text describes.** With it, no classifier can exceed an accuracy of
  0.984, below what the paper reports. In the authors' code the noise layer is inactive when data is generated. With the noise added,
  the hardtanh network here [stops at 0.980](results/figure4_noisy/training.png).
- **The hardtanh network was trained with a learning rate of 0.001**, judging by its curves. The paper does not give one. Here it is
  0.01, so 250 epochs correspond to the paper's 2500.
- **Two starting points are not always enough.** The equations can have several solutions, and the lowest is right. The paper's
  two starting points miss it in some three-layer networks. This solver also starts from every state in between. The paper's experiments are not affected.

## Run it

Tested with Python 3.13 on Linux, CPU only. On Linux, pip installs PyTorch with GPU support, which takes several gigabytes.

```bash
git clone https://github.com/aayushdhingra19/replica-entropy-from-scratch.git
cd replica-entropy-from-scratch
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
```

The entropy of your own network takes a few lines:

```python
import numpy as np
from replica.channels import HARDTANH, RELU
from replica.entropy import Layer, all_layers
from replica.spectrum import Spectrum

rng = np.random.default_rng(0)
W1 = rng.normal(size=(300, 200)) / np.sqrt(200)
W2 = rng.normal(size=(100, 300)) / np.sqrt(300)
layers = [Layer(Spectrum.of_matrix(W1), RELU), Layer(Spectrum.of_matrix(W2), HARDTANH)]
for result in all_layers(layers):
    print(result.entropy, result.mutual_info)  # nats per input
```

**Quick versions** with narrower networks. Each takes from a few seconds to several minutes:

```bash
python -m experiments.figure2 --quick
python -m experiments.figure3 --width 100 --seeds 1
python -m experiments.figure4 train hardtanh --quick
python -m experiments.figure4 info hardtanh --quick
python -m experiments.plot --folder runs
```

The quick networks are too narrow to show everything the full ones do.

**Full versions.** On 4 CPU cores, Figure 2 takes about 15 minutes. Figures 3 and 4 take several hours. If interrupted, the
same command continues the training of Figure 4, or the next unfinished network of Figure 3.

```bash
python -m experiments.figure2
python -m experiments.figure3
python -m experiments.figure4 train relu
python -m experiments.figure4 info relu
python -m experiments.figure4 train hardtanh          # add --noisy for the comparison run
python -m experiments.figure4 info hardtanh
```

New results go to `runs/`. The files in `results/` are copies from the runs reported here.

## How it works

1. **Only the spectrum matters.** If W = U S V with random U and V, the entropy depends on the weights only
   through their singular values ([`replica/spectrum.py`](replica/spectrum.py)).
2. **One unit stands for all.** Each layer is replaced by a single unit with a random input, whose entropy is an
   integral over one or two variables ([`replica/channels.py`](replica/channels.py)).
3. **The layers have to agree.** What the layers before and after a weight matrix say about its inputs and outputs is
   passed back and forth until nothing changes ([`replica/entropy.py`](replica/entropy.py)). The entropy follows from the result.

A tiny noise (variance 1e-5) is added inside the measured layer. Without it the mutual information would be
infinite, because a layer without noise determines its input too precisely.

| File | Purpose |
|---|---|
| `replica/` | The formula, the two sample-based estimators, USV networks |
| `experiments/` | Figures 2, 3 and 4, and the plots |
| `tests/`, `checks/` | Correctness evidence, described below |

## Why trust it

- **Exact answers.** For linear networks of width 1000 the formula agrees with the exact entropy within 0.005, through three layers.
- **The paper's equations, taken literally.** The code uses a simplified form of the potential. The tests evaluate the
  original Eq. 3 and Eq. 6 with separate, slow code. The values agree within 1e-8, and all derivatives vanish at the solution.
- **A method without replicas.** For one ReLU or hardtanh layer, the entropy can be estimated by direct simulation.
  In seven of eight cases the two agree within 0.008, or 1.5 standard errors. In the eighth, hardtanh with large weights, the
  simulation has not converged: it is 0.013 above the formula and still falling ([output](results/checks/monte_carlo.txt)).
- **The authors' solver.** 19 of 24 random networks agree with [dnner](https://github.com/sphinxteam/dnner) within 1e-8. In four, dnner is
  slightly off (by up to 0.007) in one integral, which a brute-force calculation settles. In one, dnner diverges ([output](results/checks/dnner.txt)).
- **The tests catch bugs.** 59 bugs were planted one at a time, such as a wrong sign or a missing factor, and the tests catch all 59
  ([list](results/checks/planted_bugs.txt)). Earlier versions of the tests missed some, so this shows what is covered, not that nothing else can slip through.

The checks can be repeated with `python -m checks.monte_carlo`, `checks.planted_bugs` and `checks.compare_with_dnner`
(needs a compiled clone of dnner, see the file).

## Limits

- The formula is exact only for infinitely wide networks with random, independent weights. For trained nonlinear networks it is an
  assumption, in the paper too. It does not apply to ordinary networks, where all weights are trained.
- Networks with several nonlinear layers were only checked against the authors' solver and the paper's figures.
- Only linear, ReLU and hardtanh activations, and no biases.
- With many ReLU layers and very large weights the solver can be slow. It reports when it has not converged.
- The proof in the paper, its MNIST experiment and its other training experiments are not included.

## Credits

The method, the experiments and all equations are from Marylou Gabrié, Andre Manoel, Clément Luneau, Jean Barbier, Nicolas
Macris, Florent Krzakala and Lenka Zdeborová. Their packages [dnner](https://github.com/sphinxteam/dnner) and
[learning-synthetic-data](https://github.com/marylou-gabrie/learning-synthetic-data) were used to compare numbers and to find settings the
paper does not state. No code was copied from them. The estimators are from [Kolchinsky and Tracey](https://arxiv.org/abs/1706.02419) and
[Kraskov et al.](https://arxiv.org/abs/cond-mat/0305641)

## License

The code is released under the [MIT License](LICENSE).
