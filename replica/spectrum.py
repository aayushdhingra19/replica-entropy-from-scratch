"""Spectra of weight matrices, the only thing the replica formula keeps of them.

Weights are written W (outputs x inputs) and act as z = W t. What matters is the
distribution of the eigenvalues of W^T W, and the ratio alpha = outputs / inputs.
"""

import numpy as np


class Spectrum:
    """Nonzero eigenvalues of W^T W, each standing for a fraction `weights` of the inputs.
    The remaining inputs, if any, are in the null space of W."""

    def __init__(self, eigenvalues, weights, alpha):
        self.eigenvalues = np.asarray(eigenvalues, dtype=float)
        self.weights = np.asarray(weights, dtype=float)
        self.alpha = float(alpha)
        self.rank = float(self.weights.sum())
        # Fractions of inputs and outputs that W ignores or never reaches. Full rank must give
        # exactly 0: with tiny noise, a rounding error here would act like extra information.
        self.unused_inputs = self._fraction(1 - self.rank)
        self.unused_outputs = self._fraction(1 - self.rank / self.alpha)
        if (self.eigenvalues < 0).any():
            raise ValueError("eigenvalues of W^T W cannot be negative")
        if self.rank > min(1.0, self.alpha) + 1e-9:
            raise ValueError("more nonzero eigenvalues than the shape of W allows")
        self.mean = float(self.weights @ self.eigenvalues)

    @staticmethod
    def _fraction(value):
        return value if value > 1e-12 else 0.0

    @classmethod
    def of_matrix(cls, W):
        return cls.of_singular_values(np.linalg.svd(W, compute_uv=False), *W.shape)

    @classmethod
    def of_singular_values(cls, s, outputs, inputs):
        s = np.asarray(s, dtype=float)
        if s.shape != (min(outputs, inputs),):
            raise ValueError(f"expected {min(outputs, inputs)} singular values, got {s.shape}")
        return cls(s**2, np.full(len(s), 1 / inputs), outputs / inputs)

    @classmethod
    def gaussian(cls, alpha, scale=1.0, points=4000):
        """Infinitely large matrix with entries N(0, scale^2 / inputs): Marchenko-Pastur law."""
        low, high = (1 - np.sqrt(alpha)) ** 2, (1 + np.sqrt(alpha)) ** 2
        # lam = middle + radius * cos(angle) turns the square-root edges into a smooth integrand.
        angle = (np.arange(points) + 0.5) * np.pi / points
        radius = (high - low) / 2
        lam = (high + low) / 2 + radius * np.cos(angle)
        weights = (radius * np.sin(angle)) ** 2 / (2 * np.pi * lam) * np.pi / points
        return cls(scale**2 * lam, weights * min(1.0, alpha) / weights.sum(), alpha)

    def moment(self, power):
        return float(self.weights @ self.eigenvalues**power)

    def split(self, from_left, from_right):
        """Linear estimation. The inputs t are known with precision `from_left` and the
        outputs z = W t with precision `from_right`. Returns

        V        remaining variance per input
        V_out    remaining variance per output
        share    alpha * theta: fraction of the inputs' precision that comes from the right
        rest     1 - theta: fraction of the outputs' precision that comes from the left
        """
        left, right = from_left, from_right * self.eigenvalues
        V = self.weights @ (1 / (left + right)) + self.unused_inputs / left
        V_out = self.weights @ (self.eigenvalues / (left + right)) / self.alpha
        share = self.weights @ (right / (left + right))
        rest = self.unused_outputs + self.weights @ (left / (left + right)) / self.alpha
        return float(V), float(V_out), float(share), float(rest)

    def log_average(self, left, right):
        """E log(left + right * eigenvalue), including the null space."""
        logs = self.weights @ np.log(left + right * self.eigenvalues)
        return float(logs + self.unused_inputs * np.log(left))
