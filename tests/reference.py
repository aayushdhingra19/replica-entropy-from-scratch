"""Slow, literal versions of the paper's formulas, sharing no code with the package."""

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

FUNCTIONS = {
    "linear": lambda z: z,
    "relu": lambda z: np.maximum(z, 0),
    "hardtanh": lambda z: np.clip(z, -1, 1),
}


def _grid(points, low, high):
    """Midpoint rule."""
    step = (high - low) / points
    return low + step * (np.arange(points) + 0.5), step


def hidden_channel(name, A, V, rho, noise=0.0):
    """Direct integration over w, z and u. Returns the same triple as Activation.hidden."""
    f = FUNCTIONS[name]
    s, tau = np.sqrt(V + noise), 1 / np.sqrt(A)
    x, dx = np.polynomial.legendre.leggauss(100)
    w, dw = _grid(max(60, int(40 * np.sqrt(rho / s**2))), -9, 9)
    pw = norm.pdf(w) * dw
    entropy = info = variance = 0.0
    for wi, p in zip(w * np.sqrt(rho - V), pw):
        # Split z at the kinks at -1, 0 and 1, so that every part is smooth.
        ends = np.unique(np.clip([-np.inf, -1, 0, 1, np.inf], wi - 9 * s, wi + 9 * s))
        half = np.diff(ends) / 2
        z = (ends[:-1] + half + half * (x[:, None])).ravel()
        pz = (half * dx[:, None]).ravel() * norm.pdf(z, wi, s)
        t = f(z)
        u, du = _grid(500, t.min() - 9 * tau, t.max() + 9 * tau)
        joint = np.exp(-0.5 * ((u[:, None] - t) / tau) ** 2) / tau / np.sqrt(2 * np.pi) * pz
        density = joint.sum(1)
        good = density > 1e-290
        joint, density = joint[good], density[good]
        mean = joint @ t / density
        entropy -= p * (density * np.log(density)).sum() * du
        variance += p * ((joint @ t**2 / density - mean**2) * density).sum() * du
        info += p * ((joint @ (z - wi) / density / s**2) ** 2 * density).sum() * du
    return entropy - 0.5 * np.log(2 * np.pi * np.e / A), info, variance


def output_entropy(name, V, rho, noise, points=4000):
    """H(t | w) for t = f(z), z ~ N(w, V + noise)."""
    s = np.sqrt(V + noise)
    # Substitute z-space for w-space near the kinks by using a very fine grid for w.
    w, dw = _grid(points, -8, 8)
    pw, w = norm.pdf(w) * dw, w * np.sqrt(rho - V)
    if name == "linear":
        return 0.5 * np.log(2 * np.pi * np.e * s**2)
    low, high = {"relu": (0, np.inf), "hardtanh": (-1, 1)}[name]
    total = 0.0
    for edge, sign in ((low, 1), (high, -1)):
        if np.isfinite(edge):
            log_mass = norm.logcdf(sign * (edge - w) / s)
            total -= pw @ (np.exp(log_mass) * log_mass)
    q, dq = _grid(points, 0, 1)
    top, bottom = np.minimum(high, w + 9 * s), np.maximum(low, w - 9 * s)
    length = np.maximum(top - bottom, 0)
    z = bottom[:, None] + length[:, None] * q
    log_density = norm.logpdf(z, w[:, None], s)
    total -= pw @ ((np.exp(log_density) * log_density).sum(1) * dq * length)
    return total


def F(x, eigenvalues, alpha, guess):
    """Eq. 6 at the stationary point in theta next to `guess`. A finite matrix can have
    several, so a value of x alone does not say which one is meant."""

    def slope(theta):
        # Derivative of Eq. 6 with its trivial zero, theta = (1 + alpha) / (2 alpha), removed
        gap = (1 - theta) * (1 - alpha * theta)
        return (1 - theta) * np.mean(1 / (x * eigenvalues + gap)) - 1

    width = 1e-3 * min(guess, 1 - guess, 1 / alpha - guess)
    theta = brentq(slope, guess - width, guess + width, xtol=1e-15)
    value = 2 * alpha * theta + (alpha - 1) * np.log(1 - theta)
    value += np.mean(np.log(x * eigenvalues + (1 - theta) * (1 - alpha * theta)))
    return value


def potential(A, V, A_t, V_t, weights, hidden_info, output, theta):
    """Eq. 3. `hidden_info(l, A, V)` is H(t_l | xi) - log(2 pi e / A) / 2 for layer l, and
    `output(V)` is H(t_L | xi). `theta` says which stationary point of Eq. 6 to use."""
    L = len(weights)
    alpha = [W.shape[0] / W.shape[1] for W in weights]
    total = np.cumprod([1.0] + alpha)
    phi = 0.5 * np.log(1 + A_t[0])  # I(t0; t0 + xi / sqrt(A~)) for a standard normal t0
    for l, W in enumerate(weights):
        eigenvalues = np.clip(np.linalg.eigvalsh(W.T @ W), 0, None)
        phi -= total[l] / 2 * (
            A_t[l] * V[l]
            + alpha[l] * A[l] * V_t[l]
            - F(A[l] * V[l], eigenvalues, alpha[l], guess=theta[l])
        )
        if l < L - 1:
            phi += total[l + 1] * hidden_info(l, A_t[l + 1], V_t[l])
    return phi + total[L] * output(V_t[-1])
