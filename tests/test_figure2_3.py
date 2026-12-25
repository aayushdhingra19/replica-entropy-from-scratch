import numpy as np
import pytest
import torch

from experiments import figure2, figure3
from replica import usv


def test_exact_information_matches_the_full_weight_matrices():
    generator = torch.Generator().manual_seed(0)
    network = usv.USVNetwork([40] * 4 + [4], ["linear"] * 3, generator, dtype=torch.float64)
    with torch.no_grad():
        for s in network.s:  # training can change signs
            s += 0.5 * torch.randn(s.shape, generator=generator)
    product, exact = np.eye(40), []
    for l in range(3):
        product = network.weight(l).numpy() @ product
        covariance = product @ product.T / figure3.MI_NOISE + np.eye(40)
        exact.append(np.linalg.slogdet(covariance)[1] / 2 / 40)
    assert figure3.exact_mutual_info(network) == pytest.approx(exact, abs=1e-8)


def test_linear_training_run():
    config = figure3.CONFIG | {"epochs": 12}
    epochs = figure3.run(30, 0, config)["epochs"]
    assert epochs[0]["epoch"] == 0 and epochs[-1]["epoch"] == 12
    assert epochs[-1]["test_loss"] < 0.5 * epochs[0]["test_loss"]
    for e in epochs:
        assert e["replica"][0] == pytest.approx(e["exact"][0], abs=1e-9)
        assert e["replica"] == pytest.approx(e["exact"], abs=0.1)


def test_figure2_point(monkeypatch):
    seen = []
    monkeypatch.setattr(figure2, "kraskov", lambda samples: seen.append(samples) or 0.0)
    monkeypatch.setattr(figure2, "NOISE", 1e-4)
    point = figure2.one_point(("linear", 0.5, 3, 60, 80))
    assert point["replica"] == pytest.approx(point["exact"], abs=0.05)
    # Noise is added to the layer being measured only. T2 comes from a noise-free T1, so with
    # the noise-free T2 subtracted, what is left has exactly the measurement noise.
    rng = np.random.default_rng([3, 0])
    W1, W2 = [0.5 * rng.normal(size=(60, 60)) / np.sqrt(60) for _ in range(2)]
    x = np.random.default_rng([3, 1]).normal(size=(80, 60))
    for samples, W in zip(seen, (W1, W2 @ W1)):
        assert (samples - x @ W.T).std() == pytest.approx(1e-2, rel=0.05)
    # Another activation or scale sees the same random weights.
    other = figure2.one_point(("linear", 1.0, 3, 60, 80))
    assert other["exact"][0] - point["exact"][0] == pytest.approx(np.log(2), abs=0.02)
