"""Entropy and mutual information of the layers of a network, from the replica formula.

Claim 1 of the paper: the entropy of the last layer, per input unit, is the smallest
stationary value of a potential phi. For every weight matrix W_l the potential has four
parameters, V, A, V~ and A~ (Eq. 3).

The stationary points are found by passing two precisions back and forth along the chain
until they stop changing (ML-VAMP state evolution, in the supplement):

    left[l]    how precisely the layers before W_l determine its inputs
    right[l]   how precisely the layers after W_l determine its outputs

They fix the paper's parameters. With theta the stationary point of Eq. 6:

    V  = E 1 / (left + right * eigenvalue)      A~ = alpha * theta / V
    V~ = V_out / (1 - theta)                    A  = theta / V~

Inserting them in Eq. 6 cancels the terms A~ V and A V~, and what is left of W_l in phi is

    1/2 * [alpha * log(1 - theta) + log V + E log(left + right * eigenvalue)].
"""

from dataclasses import dataclass, field

import numpy as np

from replica.channels import Activation
from replica.spectrum import Spectrum


@dataclass(frozen=True)
class Layer:
    """t = activation(W t_previous + noise). `noise` is a variance. It is part of the model,
    unlike the small noise that `layer_entropy` adds to the last layer."""

    spectrum: Spectrum
    activation: Activation
    noise: float = 0.0


@dataclass
class Result:
    entropy: float  # H(T) per input unit of the chain, in nats
    mutual_info: float  # I(T; previous layer), same units
    left: np.ndarray = field(repr=False)
    right: np.ndarray = field(repr=False)
    iterations: int
    converged: bool


def _variances(layers, input_variance):
    """Second moment of the pre-activations of every layer."""
    rho, moment = [], input_variance
    for layer in layers:
        rho.append(layer.spectrum.mean * moment / layer.spectrum.alpha)
        moment = layer.activation.second_moment(rho[-1] + layer.noise)
    return rho


def _channel_updates(layers, l, from_above, V_in, rho):
    """Mutual information and new precisions from the units of layer l."""
    mutual, info, variance = layers[l].activation.hidden(from_above, V_in, rho[l], layers[l].noise)
    # Extrinsic precisions: what the units add to what was already known. The remaining
    # variance never exceeds that of a Gaussian, which bounds the first one from below.
    floor = 1 / layers[l].activation.second_moment(rho[l] + layers[l].noise)
    to_next = max(1 / max(variance, 1e-300) - from_above, floor)
    to_previous = info / max(1 - V_in * info, 1e-15)
    return mutual, to_next, to_previous


def _solve(layers, input_variance, noise, left, right, tolerance, max_iterations):
    """Iterate from the given precisions. Returns phi and the final state."""
    L = len(layers)
    alpha_total = np.cumprod([1.0] + [layer.spectrum.alpha for layer in layers])
    rho = _variances(layers, input_variance)
    noise = noise + layers[-1].noise
    left, right = np.array(left, dtype=float), np.array(right, dtype=float)
    left[0] = 1 / input_variance  # Gaussian inputs

    def message_down(l):  # A~ for W_l: what the layers after it say about its inputs
        V, _, share, _ = layers[l].spectrum.split(left[l], right[l])
        return share / V

    def message_up(l):  # V~ for W_l: how uncertain the layers before it leave its outputs
        _, V_out, _, rest = layers[l].spectrum.split(left[l], right[l])
        return min(V_out / rest, rho[l])

    def sweep():
        for l in reversed(range(L)):
            V_in = message_up(l)
            if l == L - 1:
                _, info = layers[l].activation.output(V_in, rho[l], noise)
                right[l] = info / max(1 - V_in * info, 1e-15)
            else:
                right[l] = _channel_updates(layers, l, message_down(l + 1), V_in, rho)[2]
        for l in range(L - 1):
            left[l + 1] = _channel_updates(layers, l, message_down(l + 1), message_up(l), rho)[1]

    converged = False
    previous = None
    for iteration in range(1, max_iterations + 1):
        before = np.log(np.concatenate([left, right]))
        sweep()
        step = np.log(np.concatenate([left, right])) - before
        if np.abs(step).max() < tolerance:
            converged = True
            break
        # Convergence can be slow but regular: each step a fixed fraction of the last one.
        # Then jump to where that geometric series ends. The test above still decides.
        if previous is not None:
            ratio = step @ previous / (previous @ previous)
            regular = np.linalg.norm(step - ratio * previous) < 0.05 * np.linalg.norm(step)
            if regular and 0.3 < ratio < 0.999:
                jump = np.clip(step * ratio / (1 - ratio), -1, 1)
                left, right = np.split(np.exp(before + step + jump), 2)
                left[0] = 1 / input_variance
                step = None
        previous = step

    phi = 0.5 * np.log1p(input_variance * message_down(0))  # I(t0; t0 + noise), Gaussian input
    for l, layer in enumerate(layers):
        V, _, _, rest = layer.spectrum.split(left[l], right[l])
        logs = layer.spectrum.alpha * np.log(rest) + np.log(V)
        phi += alpha_total[l] / 2 * (logs + layer.spectrum.log_average(left[l], right[l]))
        if l < L - 1:
            mutual = layer.activation.hidden(message_down(l + 1), message_up(l), rho[l], layer.noise)[0]
            phi += alpha_total[l + 1] * mutual
        else:
            phi += alpha_total[L] * layer.activation.output(message_up(l), rho[l], noise)[0]
    return phi, left, right, iteration, converged


def layer_entropy(layers, noise=1e-5, input_variance=1.0, tolerance=1e-6, max_iterations=1000):
    """Entropy of the last of `layers`, and its mutual information with the layer before.

    The chain starts from independent N(0, input_variance) inputs. A Gaussian noise of
    variance `noise` is added inside the last activation. If everything between X and the
    previous layer is deterministic, the mutual information is also I(T; X).

    The iteration can end in different solutions, and the one with the lowest potential is
    right. The paper starts from "nothing known" and from "almost everything known". With three
    or more layers that can miss the lowest one, so this also starts from every state in between,
    where only the layers after some point are known.

    `converged` is False if the best run was still moving after `max_iterations`. This happens
    with many ReLU layers and very large weights. The entropy is then usually still accurate,
    because small errors in the state cancel at a stationary point.
    """
    if not layers:
        raise ValueError("at least one layer is needed")
    if noise <= 0:
        raise ValueError("the entropy is infinite without noise")
    if any(layer.spectrum.mean == 0 for layer in layers):
        raise ValueError("a weight matrix is zero")
    L = len(layers)
    rho = _variances(layers, input_variance)
    units = [input_variance] + [
        layer.activation.second_moment(r + layer.noise) for layer, r in zip(layers, rho)
    ]
    nothing_known = 1 / np.array(units[:L]), 1e-6 / np.array(rho)
    starts = [
        [np.where(np.arange(L) >= cut, 1e8, precision) for precision in nothing_known]
        for cut in range(L + 1)
    ]
    runs = [
        _solve(layers, input_variance, noise, left, right, tolerance, max_iterations)
        for left, right in starts
    ]
    phi, left, right, iterations, converged = min(runs, key=lambda run: run[0])

    # H(T | previous layer): the same channel with a known pre-activation, V = 0.
    outputs = np.prod([layer.spectrum.alpha for layer in layers])
    conditional = outputs * layers[-1].activation.output(0.0, rho[-1], noise + layers[-1].noise)[0]
    return Result(float(phi), float(phi - conditional), left, right, iterations, converged)


def all_layers(layers, noise=1e-5, input_variance=1.0, first=1, **options):
    """`layer_entropy` for layer `first`, `first` + 1, ... up to the last one."""
    return [
        layer_entropy(layers[:end], noise, input_variance, **options)
        for end in range(first, len(layers) + 1)
    ]
