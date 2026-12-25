import numpy as np
import pytest
import torch
from torch.nn import functional as F

from replica import usv

SIZES = [12, 20, 9, 9, 3]
ACTIVATIONS = ["linear", "relu", "hardtanh"]


def make(seed=0, **kwargs):
    generator = torch.Generator().manual_seed(seed)
    return usv.USVNetwork(SIZES, ACTIVATIONS, generator, dtype=torch.float64, **kwargs), generator


def dense_forward(network, x, weights):
    for W, name in zip(weights, ACTIVATIONS):
        x = {"linear": lambda h: h, "relu": F.relu, "hardtanh": F.hardtanh}[name](x @ W.T)
    return x @ network.last.T


def test_forward_equals_a_plain_network_with_the_same_weights():
    network, generator = make()
    x = torch.randn(30, 12, generator=generator, dtype=torch.float64)
    weights = [network.weight(l) for l in range(3)]
    expected = dense_forward(network, x, weights)
    assert torch.allclose(network.forward(network.rotate(x)), expected, atol=1e-12)


def test_gradient_is_the_projection_of_the_dense_gradient():
    # dL/ds_i = u_i^T (dL/dW) v_i
    network, generator = make()
    x = torch.randn(30, 12, generator=generator, dtype=torch.float64)
    y = torch.randint(3, (30,), generator=generator)
    grads = torch.autograd.grad(
        usv.loss_of(network.forward(network.rotate(x)), y), network.parameters
    )
    weights = [network.weight(l).requires_grad_() for l in range(3)]
    dense = torch.autograd.grad(F.cross_entropy(dense_forward(network, x, weights), y), weights)
    for l in range(3):
        projected = ((network.U[l].T @ dense[l]) * network.V[l]).sum(1)
        assert torch.allclose(grads[l], projected, atol=1e-12)


def test_factors_are_orthogonal_and_stay_fixed():
    network, generator = make()
    before = [m.clone() for m in network.U + network.V]
    x = torch.randn(200, 12, generator=generator, dtype=torch.float64)
    y = torch.randint(3, (200,), generator=generator)
    s_before = [s.detach().clone() for s in network.s]
    usv.train_epoch(network, network.rotate(x), y, 0.1, 20, generator)
    assert all(torch.equal(a, b) for a, b in zip(before, network.U + network.V))
    assert all(not torch.equal(a, b) for a, b in zip(s_before, network.s))
    for U, V in zip(network.U, network.V):
        rank = U.shape[1]
        assert torch.allclose(U.T @ U, torch.eye(rank, dtype=torch.float64), atol=1e-12)
        assert torch.allclose(V @ V.T, torch.eye(rank, dtype=torch.float64), atol=1e-12)


def test_initial_weights_have_the_requested_variance():
    generator = torch.Generator().manual_seed(0)
    network = usv.USVNetwork([300, 400, 2], ["relu"], generator, scale=2.0)
    assert network.weight(0).var().item() == pytest.approx(4 / 300, rel=0.03)
    assert network.weight(0).mean().item() == pytest.approx(0, abs=1e-3)


def test_one_sgd_step_by_hand():
    network, generator = make()
    x = torch.randn(10, 12, generator=generator, dtype=torch.float64)
    y = torch.randint(3, (10,), generator=generator)
    rotated = network.rotate(x)
    grads = torch.autograd.grad(usv.loss_of(network.forward(rotated), y), network.parameters)
    expected = [p.detach() - 0.3 * g for p, g in zip(network.parameters, grads)]
    usv.train_epoch(network, rotated, y, 0.3, 10, generator)
    for p, e in zip(network.parameters, expected):
        assert torch.allclose(p, e, atol=1e-12)


def test_every_sample_is_used_once_per_epoch(monkeypatch):
    network, generator = make()
    x = torch.arange(25.0, dtype=torch.float64)[:, None].repeat(1, 9)
    seen = []

    def fake_loss(outputs, targets):
        seen.extend(targets.tolist())
        return outputs.sum()

    monkeypatch.setattr(usv, "loss_of", fake_loss)
    usv.train_epoch(network, network.rotate(torch.randn(25, 12)), x[:, 0], 0.0, 10, generator)
    assert sorted(seen) == list(range(25)) and seen != sorted(seen)


def test_data_statistics():
    generator = torch.Generator().manual_seed(0)
    decoder = usv.gaussian_weights(30, 10, generator)
    x, y = usv.classification_data(decoder, 200_000, 0.5, generator)
    covariance = (x.T @ x / len(x)).double()
    expected = decoder @ decoder.T + 0.5 * torch.eye(30)
    assert torch.allclose(covariance, expected, atol=0.02)
    assert y.double().mean().item() == pytest.approx(0.5, abs=0.01)
    # The class is the sign of the first code entry, so x leans along the decoder's first column.
    lean = x[y == 1].mean(0).double()
    assert torch.allclose(lean, decoder[:, 0] * (2 / np.pi) ** 0.5, atol=0.02)

    teacher = usv.gaussian_weights(4, 30, generator)
    x, y = usv.regression_data(teacher, 100_000, 0.01, generator)
    assert (y - x @ teacher.T.float()).var().item() == pytest.approx(0.01, rel=0.02)


def test_evaluate_does_not_depend_on_the_batch_size():
    network, generator = make()
    x = network.rotate(torch.randn(103, 12, generator=generator))
    y = torch.randint(3, (103,), generator=generator)
    loss, accuracy = usv.evaluate(network, x, y, batch_size=10)
    outputs = network.forward(x)
    assert loss == pytest.approx(F.cross_entropy(outputs, y).item())
    assert accuracy == pytest.approx((outputs.argmax(1) == y).double().mean().item())


def test_losses_are_means():
    # Over samples and outputs for regression, as in Keras, and over samples for classes.
    assert usv.loss_of(torch.tensor([[1.0, 3.0], [0, 0]]), torch.zeros(2, 2)).item() == 2.5
    assert usv.loss_of(torch.zeros(5, 2), torch.zeros(5).long()).item() == pytest.approx(np.log(2))


def test_last_layer_is_scaled_and_trained():
    generator = torch.Generator().manual_seed(0)
    network = usv.USVNetwork([30, 400, 50], ["relu"], generator, scale=2.0)
    assert network.last.var().item() == pytest.approx(4 / 400, rel=0.05)
    before = network.last.detach().clone()
    x = network.rotate(torch.randn(20, 30, generator=generator))
    usv.train_epoch(network, x, torch.randint(50, (20,), generator=generator), 0.1, 10, generator)
    assert not torch.equal(before, network.last)
