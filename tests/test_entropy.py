import numpy as np
import pytest

from replica import entropy as entropy_module
from replica.channels import ACTIVATIONS, HARDTANH, LINEAR, RELU
from replica.entropy import Layer, layer_entropy
from replica.linear import exact_entropy, exact_mutual_info
from replica.spectrum import Spectrum
from tests import reference


def random_weights(sizes, seed=0, scale=1.0):
    rng = np.random.default_rng(seed)
    return [scale * rng.normal(size=(m, n)) / np.sqrt(n) for n, m in zip(sizes, sizes[1:])]


def chain(weights, activations, noise=0.0):
    return [Layer(Spectrum.of_matrix(W), f, noise) for W, f in zip(weights, activations)]


@pytest.mark.parametrize("sizes", [(1000, 1000), (1000, 1400, 600), (1000, 500, 900, 1000)])
def test_linear_networks_match_the_exact_answer(sizes):  # criterion F1
    weights = random_weights(sizes)
    product = np.eye(sizes[0])
    for depth, W in enumerate(weights, 1):
        product = W @ product
        result = layer_entropy(chain(weights[:depth], [LINEAR] * depth))
        assert result.converged
        assert result.entropy == pytest.approx(exact_entropy(product, 1e-5), abs=0.005)
        assert result.mutual_info == pytest.approx(exact_mutual_info(product, 1e-5), abs=0.005)


def test_noise_inside_the_chain():
    # x = W1 y + noise, t = W2 x: the setting of the classification experiment.
    W1, W2 = random_weights((300, 1200, 900))
    layers = [Layer(Spectrum.of_matrix(W1), LINEAR, 0.2), Layer(Spectrum.of_matrix(W2), LINEAR)]
    covariance = W2 @ (W1 @ W1.T + 0.2 * np.eye(1200)) @ W2.T + 1e-3 * np.eye(900)
    entropy = 0.5 * np.linalg.slogdet(2 * np.pi * np.e * covariance)[1] / 300
    result = layer_entropy(layers, noise=1e-3)
    assert result.entropy == pytest.approx(entropy, abs=0.01)
    # I(T; X), not I(T; Y): the noise in X belongs to X.
    given_x = 0.5 * 3 * np.log(2 * np.pi * np.e * 1e-3)
    assert result.mutual_info == pytest.approx(entropy - given_x, abs=0.01)


NETWORKS = [
    ((60, 90, 45), ("relu", "relu"), 0.01),
    ((60, 40, 80), ("hardtanh", "relu"), 0.01),
    ((60, 60, 30, 50), ("linear", "hardtanh", "relu"), 0.05),
]


def paper_parameters(layers, result):
    """The paper's A, V, A~, V~ from the two precisions."""
    A, V, A_t, V_t = [], [], [], []
    for layer, left, right in zip(layers, result.left, result.right):
        v, v_out, share, rest = layer.spectrum.split(left, right)
        V.append(v)
        A_t.append(share / v)
        V_t.append(v_out / rest)
        A.append(right * rest)
    return [np.array(p) for p in (A, V, A_t, V_t)]


def literal_potential(weights, names, noise, theta):
    rho, moment = [], 1.0
    for W, name in zip(weights, names):
        rho.append(np.sum(W**2) / W.shape[0] * moment)
        moment = ACTIVATIONS[name].second_moment(rho[-1])
    return lambda *parameters: reference.potential(
        *parameters, weights,
        lambda l, A, V: ACTIVATIONS[names[l]].hidden(A, V, rho[l])[0],
        lambda V: ACTIVATIONS[names[-1]].output(V, rho[-1], noise)[0],
        theta,
    )


@pytest.mark.parametrize("sizes, names, noise", NETWORKS)
def test_solution_is_a_stationary_point_of_the_papers_potential(sizes, names, noise):
    # Criteria F2 and F3
    weights = random_weights(sizes, seed=3)
    layers = chain(weights, [ACTIVATIONS[n] for n in names])
    result = layer_entropy(layers, noise, tolerance=1e-10)
    parameters = paper_parameters(layers, result)
    phi = literal_potential(weights, names, noise, theta=parameters[0] * parameters[3])
    assert result.converged
    assert result.entropy == pytest.approx(phi(*parameters), abs=1e-8)

    h = 1e-4
    for kind in range(4):
        for l in range(len(weights)):
            up, down = [p.copy() for p in parameters], [p.copy() for p in parameters]
            up[kind][l] *= 1 + h
            down[kind][l] *= 1 - h
            assert (phi(*up) - phi(*down)) / (2 * h) == pytest.approx(0, abs=2e-6)


def test_lowest_of_several_solutions_is_returned(monkeypatch):
    # In this network the starting points end in different solutions.
    found = []
    solve = entropy_module._solve
    monkeypatch.setattr(entropy_module, "_solve", lambda *a: found.append(solve(*a)) or found[-1])
    layers = [Layer(Spectrum.gaussian(2, 3), HARDTANH), Layer(Spectrum.gaussian(1, 3), HARDTANH)]
    result = layer_entropy(layers)
    values = [run[0] for run in found]
    assert all(run[4] for run in found)
    assert max(values) - min(values) > 0.01
    assert result.entropy == min(values)


@pytest.mark.parametrize("alphas, lowest", [((1, 0.8, 1.15), 0.51045), ((1, 0.9, 1.2), 0.56176)])
def test_solution_that_needs_a_mixed_starting_point(alphas, lowest):
    # The paper's two starting points both miss the lowest solution here, in which the second
    # layer is known almost exactly and the first is not.
    layers = [Layer(Spectrum.gaussian(a, 100), HARDTANH) for a in alphas]
    result = layer_entropy(layers, noise=1e-2)
    assert result.converged and result.entropy == pytest.approx(lowest, abs=1e-4)


def test_noise_of_the_last_layer_counts():
    W = random_weights((100, 150))[0]
    result = layer_entropy([Layer(Spectrum.of_matrix(W), LINEAR, 0.2)], noise=1e-5)
    assert result.entropy == pytest.approx(exact_entropy(W, 0.2 + 1e-5), abs=1e-9)
    assert result.mutual_info == pytest.approx(exact_mutual_info(W, 0.2 + 1e-5), abs=1e-9)


@pytest.mark.parametrize("activation", [RELU, HARDTANH])
def test_nonlinear_layer_after_a_noisy_one(activation):
    # W2 (W1 y + noise) has the same distribution as one matrix times independent inputs.
    W1, W2 = random_weights((200, 600, 400))
    W2 = 1.5 * W2
    eigenvalues, vectors = np.linalg.eigh(W1 @ W1.T + 0.5 * np.eye(600))
    single = W2 @ (vectors * np.sqrt(eigenvalues)) @ vectors.T
    two = layer_entropy(
        [Layer(Spectrum.of_matrix(W1), LINEAR, 0.5), Layer(Spectrum.of_matrix(W2), activation)], 1e-3
    )
    one = layer_entropy([Layer(Spectrum.of_matrix(single), activation)], 1e-3)
    assert two.entropy == pytest.approx(one.entropy * 600 / 200, abs=0.01)


@pytest.mark.parametrize("sizes", [(70, 30), (30, 70), (49, 49)])
def test_tiny_noise(sizes):
    W = random_weights(sizes)[0]
    result = layer_entropy([Layer(Spectrum.of_matrix(W), LINEAR)], noise=1e-14)
    assert result.converged
    assert result.mutual_info == pytest.approx(exact_mutual_info(W, 1e-14), rel=1e-4)


def test_input_variance_is_a_rescaling_of_the_first_layer():
    W = random_weights((200, 300, 150))
    scaled = [2 * W[0], W[1]]
    a = layer_entropy(chain(W, [RELU, HARDTANH]), input_variance=4.0)
    b = layer_entropy(chain(scaled, [RELU, HARDTANH]))
    assert a.entropy == pytest.approx(b.entropy, abs=1e-7)


def test_small_hardtanh_network_is_linear():
    layers = chain(random_weights((300, 300, 300), scale=0.1), [HARDTANH] * 2)
    linear = chain(random_weights((300, 300, 300), scale=0.1), [LINEAR] * 2)
    assert layer_entropy(layers).entropy == pytest.approx(layer_entropy(linear).entropy, abs=1e-6)


def test_bad_input_is_rejected():
    layer = chain(random_weights((20, 20)), [RELU])
    with pytest.raises(ValueError):
        layer_entropy([])
    with pytest.raises(ValueError):
        layer_entropy(layer, noise=0)
    with pytest.raises(ValueError):
        layer_entropy(chain([np.zeros((20, 20))], [RELU]))
