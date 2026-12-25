"""Compare with dnner, the authors' own solver (criterion F5).

Needs a compiled clone of https://github.com/sphinxteam/dnner (commit 1845716):

    pip install cython setuptools
    git clone https://github.com/sphinxteam/dnner && cd dnner
    python setup.py build_ext --inplace
    cd - && python -m checks.compare_with_dnner path/to/dnner
"""

import sys
import warnings

import numpy as np

from replica.channels import HARDTANH, LINEAR, RELU
from replica.entropy import Layer, layer_entropy
from replica.spectrum import Spectrum
from tests import reference as reference_formulas

NOISE = 1e-5


def main(folder):
    sys.path.insert(0, folder)
    if not hasattr(np, "asfarray"):  # dnner predates NumPy 2
        np.asfarray = lambda a: np.asarray(a, dtype=float)
    from dnner import compute_entropy
    from dnner.activations import HardTanh, Linear, ReLU
    from dnner.priors import Normal

    pairs = {"linear": (LINEAR, Linear), "relu": (RELU, ReLU), "hardtanh": (HARDTANH, HardTanh)}
    rng = np.random.default_rng(0)
    networks = [
        ((400, 400), ["relu"]), ((400, 400), ["hardtanh"]),
        ((400, 400, 400), ["linear", "linear"]), ((400, 400, 400), ["relu", "relu"]),
        ((400, 400, 400), ["hardtanh", "hardtanh"]), ((400, 600, 300), ["linear", "relu"]),
        ((400, 200, 500), ["hardtanh", "relu"]), ((400, 300, 300, 200), ["relu", "linear", "hardtanh"]),
    ]
    print(f"{'network':38}{'scale':>6}{'entropy':>12}{'dnner':>12}{'difference':>12}")
    worst = 0.0
    for sizes, names in networks:
        for scale in (0.5, 1.0, 3.0):
            weights = [scale * rng.normal(size=(m, n)) / np.sqrt(n) for n, m in zip(sizes, sizes[1:])]
            ours = layer_entropy(
                [Layer(Spectrum.of_matrix(W), pairs[name][0]) for W, name in zip(weights, names)], NOISE
            ).entropy
            theirs = [pairs[name][1](0) for name in names[:-1]] + [pairs[names[-1]][1](NOISE)]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                reference = compute_entropy([Normal(0, 1)] + theirs, weights, use_vamp=True,
                                            max_iter=1000, tol=1e-8)
            worst = max(worst, abs(ours - reference))
            label = "-".join(map(str, sizes)) + " " + "/".join(names)
            print(f"{label:38}{scale:6}{ours:12.6f}{reference:12.6f}{ours - reference:12.1e}", flush=True)
    print(f"largest difference: {worst:.1e}")

    # Networks that end in hardtanh can differ by up to 0.01, because of one integral: the
    # entropy of an observed unit. A third, brute-force calculation tells which side is right.
    # (Differences in the thousands are a different matter: there dnner has diverged.)
    print(f"\nentropy of an observed hardtanh unit, noise {NOISE}")
    print(f"{'V':>8}{'rho':>6}{'here':>12}{'brute force':>13}{'dnner':>12}")
    for V, rho in ((1e-4, 0.25), (5e-5, 0.5), (1e-4, 1.0), (1e-2, 1.0), (0.5, 1.0)):
        here = HARDTANH.output(V, rho, NOISE)[0]
        brute = reference_formulas.output_entropy("hardtanh", V, rho, NOISE)
        theirs = -HardTanh(NOISE).set_mode(True).eval_i(V, rho)
        print(f"{V:8}{rho:6}{here:12.6f}{brute:13.6f}{theirs:12.6f}")


if __name__ == "__main__":
    main(sys.argv[1])
