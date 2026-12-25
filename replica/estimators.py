"""Entropy estimators that only see samples, for comparison with the replica formula.

`samples` has one row per sample. Results are in nats, for the whole vector.
"""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import pdist, squareform
from scipy.special import digamma, logsumexp


def _squared_distances(samples):
    square = (samples**2).sum(1)
    distances = square[:, None] + square[None] - 2 * samples @ samples.T
    np.fill_diagonal(distances, 0)
    return np.maximum(distances, 0)


def _fitted_variance(distances, d):
    """Kernel variance with the highest leave-one-out likelihood. (Without leaving a sample
    out, the likelihood is infinite at variance 0.)"""
    others = distances + np.diag(np.full(len(distances), np.inf))
    nearest = others.min(1)
    if nearest.max() == 0:
        raise ValueError("every sample has an identical copy, so no kernel width can be fitted")

    def loss(log_variance):
        v = np.exp(log_variance)
        return -logsumexp(-others / (2 * v), axis=1).mean() + d / 2 * log_variance

    centre = np.log(np.mean(nearest) / d)
    best = minimize_scalar(loss, bounds=(centre - 8, centre + 20), method="bounded",
                           options={"xatol": 1e-6})
    return float(np.exp(best.x))


def kolchinsky(samples, noise=0.0):
    """Upper bound on the entropy of a mixture of Gaussians centred on the samples
    (Kolchinsky and Tracey, 2017). `noise` is added to the fitted variance, for samples
    taken before the noise was added."""
    N, d = samples.shape
    distances = _squared_distances(samples)
    variance = _fitted_variance(distances, d) + noise
    overlap = logsumexp(-distances / (2 * variance), axis=1) - np.log(N)
    return float(d / 2 * np.log(2 * np.pi * np.e * variance) - overlap.mean())


def kraskov(samples, k=3):
    """Nearest-neighbour estimate (Kraskov et al., 2004, Eq. 20) with the largest
    coordinate difference as distance."""
    N, d = samples.shape
    distances = squareform(pdist(samples, "chebyshev"))
    radius = np.partition(distances, k, axis=1)[:, k]  # index 0 is the sample itself
    if (radius == 0).any():
        raise ValueError(f"a sample has {k} identical copies, so the estimate is -infinity")
    return float(digamma(N) - digamma(k) + d * np.log(2 * radius).mean())
