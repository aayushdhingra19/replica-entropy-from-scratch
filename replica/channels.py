"""Scalar channels: everything the replica formula needs to know about an activation.

The formula replaces a layer of many units by one scalar problem (Eqs. 4 and 5):

    w ~ N(0, rho - V)        what is already known about the pre-activation
    z ~ N(w, V)              the pre-activation itself
    t = f(z + noise)         the unit, with noise of variance `noise`

An *output* unit t is observed directly. A *hidden* unit is only seen by the layer above,
as u = t + N(0, 1/A). For each case three numbers are needed: an entropy (or mutual
information), how much the observation says about z, and how uncertain t remains.

Activations are piecewise linear. On each piece every integral over z is a truncated
Gaussian with a closed form, which leaves at most two integrals to do numerically.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

REACH = 9.0  # Gaussians are integrated out to this many standard deviations
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(5)  # relative errors of about 1e-7
_STEPS = np.array([0, 0.5, 1, 1.75, 2.75, 4, 5.5, 7, REACH])


@dataclass(frozen=True)
class Piece:
    """f(z) = slope * z + offset for low < z < high."""

    low: float
    high: float
    slope: float
    offset: float


def _pdf(x):
    return np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi)


def _truncated(low, high):
    """Integrals of the standard normal over [low, high], times 1, x and x^2."""
    low, high = np.clip(low, -40, 40), np.clip(high, -40, 40)
    # In the right tail, 1 - tiny loses all digits. Use the mirrored left tail there.
    mass = np.where(low > 0, ndtr(-low) - ndtr(-high), ndtr(high) - ndtr(low))
    first = _pdf(low) - _pdf(high)
    second = mass + low * _pdf(low) - high * _pdf(high)
    return mass, first, second


def _panels(edges):
    """Gauss-Legendre nodes and weights on consecutive intervals of the last axis."""
    left, right = edges[..., :-1], edges[..., 1:]
    half = (right - left)[..., None] / 2
    nodes = left[..., None] + half * (_NODES + 1)
    weights = half * _WEIGHTS
    shape = edges.shape[:-1] + (-1,)
    return nodes.reshape(shape), weights.reshape(shape)


class Activation:
    """A piecewise linear activation, given by its pieces from left to right."""

    def __init__(self, name, pieces):
        self.name = name
        self.pieces = pieces
        self.kinks = np.array([p.low for p in pieces[1:]])

    def __repr__(self):
        return self.name

    def __call__(self, z):
        z = np.asarray(z, dtype=float)
        out = np.empty_like(z)
        for p in self.pieces:
            inside = (z >= p.low) & (z <= p.high)
            out[inside] = p.slope * z[inside] + p.offset
        return out

    def second_moment(self, variance):
        """E f(z)^2 for z ~ N(0, variance)."""
        s, total = np.sqrt(variance), 0.0
        for p in self.pieces:
            m0, m1, m2 = _truncated(p.low / s, p.high / s)
            total += (p.slope * s) ** 2 * m2 + 2 * p.slope * s * p.offset * m1 + p.offset**2 * m0
        return float(total)

    def _outer(self, rho, V, s):
        """Quadrature over w ~ N(0, rho - V). Results change over a distance s around
        each kink, which can be far narrower than the Gaussian itself."""
        sd = np.sqrt(max(rho - V, 0.0))
        if sd == 0.0:
            return np.zeros(1), np.ones(1)
        edges = [sd * np.linspace(-REACH, REACH, 19)]
        if len(self.kinks):
            near = s * np.concatenate([_STEPS, REACH * 2.0 ** np.arange(1, 40)])
            near = near[near < 2 * REACH * sd]
            for k in self.kinks:
                edges += [k - near, k + near]
        edges = np.unique(np.clip(np.concatenate(edges), -REACH * sd, REACH * sd))
        w, weight = _panels(edges)
        weight = weight * _pdf(w / sd) / sd
        return w, weight / weight.sum()

    def output(self, V, rho, noise):
        """An observed unit t = f(z + noise). Returns

        entropy      H(t | w). Values that f takes with positive probability, such as 0
                     for ReLU, count as a discrete part.
        information  A = E (d/dw log P(t | w))^2
        """
        s = np.sqrt(V + noise)
        w, weight = self._outer(rho, V, s)
        entropy = np.zeros_like(w)
        info = np.zeros_like(w)
        for p in self.pieces:
            m0, m1, m2 = _truncated((p.low - w) / s, (p.high - w) / s)
            if p.slope == 0:
                some = m0 > 0
                entropy[some] -= m0[some] * np.log(m0[some])
                info[some] += m1[some] ** 2 / m0[some] / s**2
            else:
                entropy += m0 * np.log(np.sqrt(2 * np.pi) * s * abs(p.slope)) + m2 / 2
                info += m2 / s**2
        return float(weight @ entropy), float(weight @ info)

    def hidden(self, A, V, rho, noise=0.0):
        """A hidden unit, seen by the next layer as u = t + N(0, 1/A). Returns

        mutual_info  I(t; u | w), which is H(u | w) - log(2 pi e / A) / 2
        information  E (d/dw log P(u | w))^2
        variance     E Var(t | u, w), the uncertainty left about t
        """
        s2 = V + noise
        if not len(self.kinks):  # everything is Gaussian
            v = self.pieces[0].slope ** 2 * s2
            c2 = self.pieces[0].slope ** 2
            return 0.5 * np.log1p(A * v), c2 * A / (1 + A * v), v / (1 + A * v)
        if A <= 0:
            return 0.0, 0.0, self._spread(s2, V, rho)

        s, tau = np.sqrt(s2), 1 / np.sqrt(A)
        w, weight = self._outer(rho, V, s)
        u, du = _panels(self._inner_edges(w, s, tau))
        w = w[:, None]

        density = np.zeros_like(u)
        moments = []
        for p in self.pieces:
            # Given u and this piece, z is Gaussian with these parameters, cut off at the kinks.
            wide = np.sqrt((p.slope * s) ** 2 + tau**2)
            miss = u - p.slope * w - p.offset
            sd = s * tau / wide
            shift = p.slope * s2 * miss / wide**2  # its mean, relative to w
            m0, m1, m2 = _truncated((p.low - w - shift) / sd, (p.high - w - shift) / sd)
            height = _pdf(miss / wide) / wide
            density += height * m0
            moments.append((p, shift, sd, height, m0, m1, m2))

        density = np.maximum(density, 1e-300)
        mean_t = np.zeros_like(u)
        mean_z = np.zeros_like(u)  # relative to w
        for p, shift, sd, height, m0, m1, m2 in moments:
            z = height * (shift * m0 + sd * m1)
            mean_z += z
            mean_t += p.slope * (z + w * height * m0) + p.offset * height * m0
        mean_t /= density
        mean_z /= density

        # Var(t | u, w) as a sum of squares, so that nothing cancels.
        spread = np.zeros_like(u)
        for p, shift, sd, height, m0, m1, m2 in moments:
            centre = p.slope * (w + shift) + p.offset - mean_t
            c = p.slope * sd
            spread += height * (centre**2 * m0 + 2 * centre * c * m1 + c**2 * m2)

        def average(values):
            return float(weight @ (du * values).sum(1))

        # Dividing by the integrated density removes most of the quadrature error.
        total = average(density)
        entropy = average(-density * np.log(density)) / total
        mutual = entropy - 0.5 * np.log(2 * np.pi * np.e / A)
        return mutual, average(density * mean_z**2) / total / s2**2, average(spread) / total

    def _spread(self, s2, V, rho):
        """E Var(t | w) when nothing is observed."""
        s = np.sqrt(s2)
        w, weight = self._outer(rho, V, s)
        mean, square = np.zeros_like(w), np.zeros_like(w)
        for p in self.pieces:
            m0, m1, m2 = _truncated((p.low - w) / s, (p.high - w) / s)
            level = p.slope * w + p.offset
            mean += level * m0 + p.slope * s * m1
            square += level**2 * m0 + 2 * level * p.slope * s * m1 + (p.slope * s) ** 2 * m2
        return float(weight @ np.maximum(square - mean**2, 0))

    def _inner_edges(self, w, s, tau):
        """Interval ends for the integral over u, one row for each w. They are dense where the
        density of u can change quickly: around the kinks and around each piece's centre."""
        steps = np.concatenate([-_STEPS[:0:-1], _STEPS])
        rows = [np.broadcast_to(self(k) + tau * steps, (len(w), len(steps))) for k in self.kinks]
        for p in self.pieces:
            if p.slope == 0:
                continue
            wide = np.sqrt((p.slope * s) ** 2 + tau**2)
            ends = np.sort([p.slope * p.low + p.offset, p.slope * p.high + p.offset])
            centre = p.slope * w[:, None] + p.offset + wide * steps
            rows.append(np.clip(centre, ends[0] - REACH * tau, ends[1] + REACH * tau))
        return np.sort(np.concatenate(rows, axis=1), axis=1)


_INF = np.inf
LINEAR = Activation("linear", [Piece(-_INF, _INF, 1.0, 0.0)])
RELU = Activation("relu", [Piece(-_INF, 0, 0.0, 0.0), Piece(0, _INF, 1.0, 0.0)])
HARDTANH = Activation(
    "hardtanh", [Piece(-_INF, -1, 0.0, -1.0), Piece(-1, 1, 1.0, 0.0), Piece(1, _INF, 0.0, 1.0)]
)
ACTIVATIONS = {a.name: a for a in (LINEAR, RELU, HARDTANH)}
