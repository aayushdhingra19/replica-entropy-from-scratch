import numpy as np
import pytest

from replica.channels import ACTIVATIONS, HARDTANH, LINEAR, RELU, Activation, Piece
from tests import reference

CASES = [  # A, V, rho, noise
    (2.0, 0.5, 1.0, 0.0),
    (0.05, 0.9, 1.0, 0.0),
    (30.0, 0.1, 4.0, 0.0),
    (3.0, 0.3, 0.5, 0.2),
]


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("name", ["relu", "hardtanh", "linear"])
def test_hidden_channel_matches_direct_integration(name, case):
    fast = ACTIVATIONS[name].hidden(*case)
    assert fast == pytest.approx(reference.hidden_channel(name, *case), rel=1e-7, abs=1e-6)


@pytest.mark.parametrize("name", ["linear", "relu", "hardtanh"])
@pytest.mark.parametrize("V, rho, noise", [(0.5, 1, 0.1), (0.01, 9, 0.001), (0.0, 1, 0.01)])
def test_output_entropy_matches_direct_integration(name, V, rho, noise):
    entropy, _ = ACTIVATIONS[name].output(V, rho, noise)
    assert entropy == pytest.approx(reference.output_entropy(name, V, rho, noise), abs=1e-6)


@pytest.mark.parametrize("name", ["relu", "hardtanh", "linear"])
@pytest.mark.parametrize("A, V, rho", [(2, 0.5, 1), (1e4, 1e-3, 1), (50, 2, 30), (0.01, 1, 2)])
def test_derivatives_of_the_mutual_information(name, A, V, rho):
    # dI/dA = Var / 2, and dI/dV = information / 2. The solver relies on both: they are what
    # makes its fixed points stationary points of the potential.
    channel = ACTIVATIONS[name]
    _, info, variance = channel.hidden(A, V, rho)
    h = 1e-3
    slope_A = (channel.hidden(A * (1 + h), V, rho)[0] - channel.hidden(A * (1 - h), V, rho)[0]) / (2 * h * A)
    slope_V = (channel.hidden(A, V * (1 + h), rho)[0] - channel.hidden(A, V * (1 - h), rho)[0]) / (2 * h * V)
    assert slope_A == pytest.approx(variance / 2, rel=1e-4)
    assert slope_V == pytest.approx(info / 2, rel=1e-4)


@pytest.mark.parametrize("name", ["relu", "hardtanh", "linear"])
@pytest.mark.parametrize("V, rho, noise", [(0.5, 1, 1e-5), (1e-4, 1, 1e-5), (3, 100, 1e-5)])
def test_derivative_of_the_output_entropy(name, V, rho, noise):
    channel, h = ACTIVATIONS[name], 1e-3
    slope = (channel.output(V * (1 + h), rho, noise)[0] - channel.output(V * (1 - h), rho, noise)[0]) / (2 * h * V)
    assert slope == pytest.approx(channel.output(V, rho, noise)[1] / 2, rel=1e-4)


def test_kinked_code_agrees_with_the_linear_shortcut():
    # A "kink" where the slope does not change must change nothing.
    split = Activation("split", [Piece(-np.inf, 0.3, 1, 0), Piece(0.3, np.inf, 1, 0)])
    for case in CASES + [(1e5, 1e-4, 1.0, 0.0)]:
        assert split.hidden(*case) == pytest.approx(LINEAR.hidden(*case), rel=1e-6)
    assert split.output(0.2, 1, 0.01) == pytest.approx(LINEAR.output(0.2, 1, 0.01), rel=1e-6)


def test_nothing_observed():
    for channel in (RELU, HARDTANH):
        at_zero, nearly = channel.hidden(0.0, 0.4, 1.3), channel.hidden(1e-7, 0.4, 1.3)
        assert at_zero == pytest.approx(nearly, abs=1e-6)


def test_activations_and_second_moments():
    z = np.random.default_rng(0).normal(0, 1.7, 2_000_000)
    for name, channel in ACTIVATIONS.items():
        expected = reference.FUNCTIONS[name](z)
        assert np.array_equal(channel(z), expected)
        assert channel.second_moment(1.7**2) == pytest.approx((expected**2).mean(), rel=5e-3)
