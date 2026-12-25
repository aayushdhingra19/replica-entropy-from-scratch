"""Entropy of one nonlinear layer without the replica method (criterion F6).

For T = f(W X + noise) with Gaussian X, the pre-activation is Gaussian with covariance
C = W W^T + noise. The probability of an observed T is therefore a Gaussian density for the
units on the slope of f, times the probability that the others lie beyond their kinks.
The second factor is estimated by drawing those units one after the other from truncated
Gaussians (the GHK method). With few draws the entropy comes out too high, because the
logarithm of a noisy average is too low on average. It converges as the number of draws grows.

To reduce the sampling error, each sample is compared with the pre-activation behind it, whose
entropy is known exactly (a control variate).

    python -m checks.monte_carlo
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.special import log_ndtr, logsumexp, ndtr, ndtri

from replica.channels import ACTIVATIONS
from replica.entropy import Layer, layer_entropy
from replica.spectrum import Spectrum

NOISE = 0.01


def log_orthant(mean, covariance, draws, rng):
    """log P(z < 0 in every entry) for z ~ N(mean, covariance)."""
    if len(mean) == 0:
        return 0.0
    L = cholesky(covariance, lower=True)
    e = np.zeros((len(mean), draws))
    log_weight = np.zeros(draws)
    for i in range(len(mean)):
        limit = (-mean[i] - L[i, :i] @ e[:i]) / L[i, i]
        log_weight += log_ndtr(limit)
        e[i] = ndtri(np.clip(rng.uniform(size=draws) * ndtr(limit), 1e-300, 1 - 1e-16))
    return logsumexp(log_weight) - np.log(draws)


def log_probability(z, name, C, draws, rng):
    """log P(f(z)): a density for units on the slope, a probability for the others."""
    flat = {"relu": z < 0, "hardtanh": np.abs(z) > 1}[name]
    kink = {"relu": 0.0, "hardtanh": 1.0}[name]
    sign = np.where(z < 0, 1.0, -1.0)[flat] if name == "hardtanh" else np.ones(flat.sum())
    on = ~flat
    if on.any():
        chol = cholesky(C[np.ix_(on, on)], lower=True)
        half = solve_triangular(chol, z[on], lower=True)
        log_density = -0.5 * half @ half - np.log(np.diag(chol)).sum() - on.sum() / 2 * np.log(2 * np.pi)
        gain = cho_solve((chol, True), C[np.ix_(on, flat)]).T
        mean, covariance = gain @ z[on], C[np.ix_(flat, flat)] - gain @ C[np.ix_(on, flat)]
    else:
        log_density, mean, covariance = 0.0, np.zeros(len(z)), C
    # Mirror and shift, so that every condition reads "below 0".
    return log_density + log_orthant(sign * mean + kink, covariance * np.outer(sign, sign), draws, rng)


def one_sample(task):
    """-log P(T) per input for one random T, with every number of draws, and how far
    -log P(pre-activation) is from its known mean."""
    W, name, all_draws, seed = task
    rng = np.random.default_rng(seed)
    C = W @ W.T + NOISE * np.eye(len(W))
    e = rng.normal(size=len(W))
    z = cholesky(C, lower=True) @ e
    values = [-log_probability(z, name, C, draws, rng) / W.shape[1] for draws in all_draws]
    return values + [(e @ e - len(e)) / 2 / W.shape[1]]


def main(samples=200, all_draws=(300, 3000, 30000)):
    print(f"noise {NOISE}, {samples} samples; columns: number of draws per sample")
    print(f"{'activation':12}{'inputs':>7}{'outputs':>8}{'scale':>6}"
          + "".join(f"{draws:>9}" for draws in all_draws)
          + f"{'+-':>8}{'replica':>9}{'units independent':>19}")
    cases = [(100, 100, 1.0), (100, 100, 3.0), (100, 50, 1.0), (60, 120, 1.0)]
    with ProcessPoolExecutor(4, get_context("spawn")) as pool:
        for row, (name, case) in enumerate(product(("relu", "hardtanh"), cases)):
            n, m, scale = case
            seeds = range(row * samples, (row + 1) * samples)
            W = scale * np.random.default_rng(0).normal(size=(m, n)) / np.sqrt(n)
            channel = ACTIVATIONS[name]
            replica = layer_entropy([Layer(Spectrum.of_matrix(W), channel)], NOISE).entropy
            tasks = [(W, name, all_draws, seed) for seed in seeds]
            values = np.array(list(pool.map(one_sample, tasks)))
            values, control = values[:, :-1], values[:, -1]
            slope = np.cov(values[:, -1], control)[0, 1] / control.var(ddof=1)
            values = values - slope * control[:, None]  # its mean is exactly 0
            error = values[:, -1].std(ddof=1) / np.sqrt(samples)
            # For contrast: treating the units as independent of each other.
            variance = (W**2).sum() / m
            alone = m / n * channel.output(variance, variance, NOISE)[0]
            print(f"{name:12}{n:7}{m:8}{scale:6}"
                  + "".join(f"{mean:9.4f}" for mean in values.mean(0))
                  + f"{error:8.4f}{replica:9.4f}{alone:19.4f}", flush=True)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:2]))
