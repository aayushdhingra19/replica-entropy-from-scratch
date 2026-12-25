"""Figure 2: entropy of the two layers of a random network, by four methods.

X -> T1 = f(W1 X) -> T2 = f(W2 T1), with weights of increasing size sigma.

    python -m experiments.figure2            (about 10 minutes on 4 cores)
    python -m experiments.figure2 --quick    (a narrower network)
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from replica.channels import ACTIVATIONS
from replica.entropy import Layer, all_layers
from replica.estimators import kolchinsky, kraskov
from replica.linear import exact_entropy
from replica.spectrum import Spectrum

NOISE = 1e-5
SIGMAS = np.logspace(-1, 1, 10)


def one_point(task):
    name, sigma, seed, n, samples = task
    rng = np.random.default_rng([seed, 0])  # the same weights for every sigma and activation
    weights = [sigma * rng.normal(size=(n, n)) / np.sqrt(n) for _ in range(2)]
    channel = ACTIVATIONS[name]
    rng = np.random.default_rng([seed, 1])
    hidden = rng.normal(size=(samples, n))

    results = all_layers([Layer(Spectrum.of_matrix(W), channel) for W in weights], NOISE)
    point = {
        "network": name, "sigma": sigma, "seed": seed,
        "replica": [r.entropy for r in results],
        "mutual_info": [r.mutual_info for r in results],
        "converged": all(r.converged for r in results),
        "kolchinsky": [], "kraskov": [],
    }
    for W in weights:
        z = hidden @ W.T
        noisy = channel(z + np.sqrt(NOISE) * rng.normal(size=z.shape))
        point["kolchinsky"].append(kolchinsky(noisy) / n)
        point["kraskov"].append(kraskov(noisy) / n)
        hidden = channel(z)
    if name == "linear":
        product = weights[1] @ weights[0]
        point["exact"] = [exact_entropy(weights[0], NOISE), exact_entropy(product, NOISE)]
    return point


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="width 200, one trial")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    n, samples, trials = (200, 500, 1) if args.quick else (1000, 1000, 3)

    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
    tasks = [(name, float(sigma), seed, n, samples)
             for seed in range(trials) for name in ACTIVATIONS for sigma in SIGMAS]
    points = []
    with ProcessPoolExecutor(args.workers, get_context("spawn")) as pool:
        for point in pool.map(one_point, tasks):
            points.append(point)
            print(f"{len(points)}/{len(tasks)}  {point['network']:9} sigma {point['sigma']:6.3f}  "
                  f"replica {point['replica'][0]:7.3f} {point['replica'][1]:7.3f}", flush=True)
    folder = Path("runs/figure2_quick" if args.quick else "runs/figure2")
    folder.mkdir(parents=True, exist_ok=True)
    config = {"width": n, "samples": samples, "trials": trials, "noise": NOISE,
              "unit": "nats per input"}
    (folder / "figure2.json").write_text(json.dumps({"config": config, "points": points}, indent=1) + "\n")


if __name__ == "__main__":
    main()
