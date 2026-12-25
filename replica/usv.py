"""Networks with USV layers, and the synthetic data they are trained on.

A USV layer keeps U and V of W = U diag(s) V fixed and trains only s (Eq. 7). Its weights
therefore stay close to the random matrices that the replica formula assumes.
"""

import numpy as np
import torch
from torch.nn import functional as F

from replica.channels import ACTIVATIONS
from replica.entropy import Layer
from replica.spectrum import Spectrum

TORCH_ACTIVATIONS = {"linear": lambda x: x, "relu": F.relu, "hardtanh": F.hardtanh}


def gaussian_weights(outputs, inputs, generator, scale=1.0):
    return torch.randn(outputs, inputs, generator=generator, dtype=torch.float64) * (
        scale / inputs**0.5
    )


class USVNetwork:
    """USV layers of the given sizes, then one ordinary linear layer. No biases.

    `activations` has one name for each USV layer. `scale` multiplies the initial weights.
    """

    def __init__(self, sizes, activations, generator, scale=1.0, dtype=torch.float32):
        if len(activations) != len(sizes) - 2:
            raise ValueError("one activation per USV layer is needed")
        self.sizes = list(sizes)
        self.activations = list(activations)
        self.dtype = dtype
        self.U, self.V, self.s = [], [], []
        for inputs, outputs in zip(sizes[:-2], sizes[1:-1]):
            W = gaussian_weights(outputs, inputs, generator, scale)
            U, s, V = torch.linalg.svd(W, full_matrices=False)
            self.U.append(U.to(dtype))
            self.V.append(V.to(dtype))
            self.s.append(s.to(dtype).requires_grad_())
        last = gaussian_weights(sizes[-1], sizes[-2], generator, scale)
        self.last = last.to(dtype).requires_grad_()
        # Between two layers with nothing nonlinear in between, U and the next V are both
        # fixed. Multiplying them once in advance halves the work of a training step.
        self.bridges = [
            (self.V[l + 1] @ self.U[l]).T if name == "linear" else None
            for l, name in enumerate(self.activations[:-1])
        ] + [None]

    @property
    def parameters(self):
        return self.s + [self.last]

    def rotate(self, x):
        """V of the first layer applied to the inputs. It never changes, so a dataset
        needs this only once."""
        return x.to(self.dtype) @ self.V[0].T

    def forward(self, rotated):
        h = rotated
        for l, name in enumerate(self.activations):
            h = h * self.s[l]
            if self.bridges[l] is not None:
                h = h @ self.bridges[l]
                continue
            h = TORCH_ACTIVATIONS[name](h @ self.U[l].T)
            if l + 1 < len(self.U):
                h = h @ self.V[l + 1].T
        return h @ self.last.T

    def weight(self, l):
        return (self.U[l] * self.s[l].detach()) @ self.V[l]

    def singular_values(self):
        return [s.detach().double().numpy().copy() for s in self.s]


def network_layers(sizes, activations, singular_values):
    """The USV layers in the form `replica.entropy` works with."""
    return [
        Layer(Spectrum.of_singular_values(s, outputs, inputs), ACTIVATIONS[name])
        for inputs, outputs, name, s in zip(sizes[:-2], sizes[1:-1], activations, singular_values)
    ]


def regression_data(teacher, samples, noise, generator):
    """Independent N(0, 1) inputs, and targets teacher @ x + N(0, noise)."""
    x = torch.randn(samples, teacher.shape[1], generator=generator)
    y = x @ teacher.T.float()
    return x, y + noise**0.5 * torch.randn(y.shape, generator=generator)


def classification_data(decoder, samples, noise, generator):
    """Correlated inputs x = decoder @ code + N(0, noise). The class is the sign of the first
    entry of the code."""
    code = torch.randn(samples, decoder.shape[1], generator=generator)
    x = code @ decoder.T.float()
    x += noise**0.5 * torch.randn(x.shape, generator=generator)
    return x, (code[:, 0] > 0).long()


def loss_of(outputs, targets):
    if targets.is_floating_point():
        return F.mse_loss(outputs, targets)
    return F.cross_entropy(outputs, targets)


def train_epoch(network, x, y, lr, batch_size, generator):
    """One pass over the (rotated) data in random order, with plain SGD."""
    for batch in torch.randperm(len(x), generator=generator).split(batch_size):
        gradients = torch.autograd.grad(
            loss_of(network.forward(x[batch]), y[batch]), network.parameters
        )
        with torch.no_grad():
            for parameter, gradient in zip(network.parameters, gradients):
                parameter -= lr * gradient


@torch.no_grad()
def evaluate(network, x, y, batch_size=10000):
    """Mean loss, and accuracy for classification."""
    loss = correct = 0.0
    for start in range(0, len(x), batch_size):
        outputs, targets = network.forward(x[start : start + batch_size]), y[start : start + batch_size]
        loss += loss_of(outputs, targets).item() * len(targets)
        if not y.is_floating_point():
            correct += (outputs.argmax(1) == targets).sum().item()
    return loss / len(x), None if y.is_floating_point() else correct / len(x)
