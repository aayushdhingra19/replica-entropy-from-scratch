"""Exact answers for linear networks, where every layer is Gaussian."""

import numpy as np


def exact_entropy(W, noise, inputs=None):
    """Entropy of W x + N(0, noise), x ~ N(0, 1), divided by the number of inputs.
    For a chain of linear layers, W is the product of their weights."""
    outputs = W.shape[0]
    inputs = W.shape[1] if inputs is None else inputs
    s = np.linalg.svd(W, compute_uv=False)
    logs = np.log(s**2 + noise).sum() + (outputs - len(s)) * np.log(noise)
    return 0.5 * (outputs * np.log(2 * np.pi * np.e) + logs) / inputs


def exact_mutual_info(W, noise):
    """I(x; W x + N(0, noise)), divided by the number of inputs."""
    s = np.linalg.svd(W, compute_uv=False)
    return 0.5 * np.log1p(s**2 / noise).sum() / W.shape[1]
