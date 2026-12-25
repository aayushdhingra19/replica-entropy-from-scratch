import numpy as np
import pytest

from replica.estimators import _fitted_variance, kolchinsky, kraskov


def gaussian_entropy(variances):
    return 0.5 * np.log(2 * np.pi * np.e * np.asarray(variances)).sum()


def test_low_dimension():
    # With enough samples, kraskov is accurate. The kolchinsky bound is not tight: it exceeds
    # the entropy by d / 2, because it compares kernels by their KL divergence.
    rng = np.random.default_rng(0)
    variances = np.array([1.0, 4.0])
    x = rng.normal(size=(3000, 2)) * np.sqrt(variances)
    assert kraskov(x) == pytest.approx(gaussian_entropy(variances), abs=0.1)
    assert kolchinsky(x) == pytest.approx(gaussian_entropy(variances) + 2 / 2, abs=0.1)


def test_kernel_width_in_one_dimension():
    # The best width is far larger than the distance between neighbours here.
    x = np.random.default_rng(0).normal(size=(3000, 1))
    distances = (x - x.T) ** 2
    others = distances[~np.eye(3000, dtype=bool)].reshape(3000, 2999)

    def likelihood(v):
        return np.log(np.exp(-others / (2 * v)).mean(1)).mean() - np.log(v) / 2

    fitted = _fitted_variance(distances, 1)
    assert likelihood(fitted) > max(likelihood(0.8 * fitted), likelihood(1.25 * fitted))


def test_scaling_shifts_the_entropy():
    x = np.random.default_rng(1).normal(size=(200, 5))
    for estimate in (kolchinsky, kraskov):
        assert estimate(3 * x) - estimate(x) == pytest.approx(5 * np.log(3), abs=1e-4)


def test_equidistant_samples():
    # If all squared distances equal D, the best kernel variance is D / d.
    N, d = 60, 80
    x = 3 * np.eye(N, d)
    D = 18
    overlap = np.log((1 + (N - 1) * np.exp(-d / 2)) / N)
    assert kolchinsky(x) == pytest.approx(gaussian_entropy([D / d] * d) - overlap, abs=1e-6)


def test_saturated_units_give_log_4():
    x = np.sign(np.random.default_rng(3).normal(size=(300, 1000)))
    assert kraskov(x) / 1000 == pytest.approx(np.log(4), abs=0.01)


def test_noise_is_added_to_the_kernel():
    # Samples this far apart have isolated kernels, so H = log N + the entropy of one kernel.
    x = np.random.default_rng(4).normal(size=(50, 300)) * 10
    a, b = kolchinsky(x), kolchinsky(x, noise=50.0)
    variance = np.exp(2 * (a - np.log(50)) / 300) / (2 * np.pi * np.e)
    assert b - a == pytest.approx(150 * np.log((variance + 50) / variance), rel=1e-3)


def test_identical_samples_are_rejected():
    for estimate in (kolchinsky, kraskov):
        with pytest.raises(ValueError):
            estimate(np.zeros((10, 3)))
