import numpy as np
import pytest

from replica.spectrum import Spectrum


@pytest.mark.parametrize("shape", [(40, 60), (60, 40), (50, 50)])
def test_split_matches_the_posterior_covariance(shape):
    W = np.random.default_rng(0).normal(size=shape)
    left, right = 0.7, 2.3
    covariance = np.linalg.inv(left * np.eye(shape[1]) + right * W.T @ W)
    V, V_out, share, rest = Spectrum.of_matrix(W).split(left, right)
    assert V == pytest.approx(np.trace(covariance) / shape[1])
    assert V_out == pytest.approx(np.trace(W @ covariance @ W.T) / shape[0])
    assert share == pytest.approx(1 - left * V)
    assert rest == pytest.approx(1 - right * V_out)


@pytest.mark.parametrize("shape", [(40, 60), (60, 40)])
def test_log_average_is_a_determinant(shape):
    W = np.random.default_rng(1).normal(size=shape)
    _, logdet = np.linalg.slogdet(0.4 * np.eye(shape[1]) + 1.7 * W.T @ W)
    assert Spectrum.of_matrix(W).log_average(0.4, 1.7) == pytest.approx(logdet / shape[1])


@pytest.mark.parametrize("alpha", [0.4, 1.0, 2.5])
def test_gaussian_spectrum(alpha):
    limit = Spectrum.gaussian(alpha, scale=1.5)
    assert limit.rank == pytest.approx(min(1, alpha))
    assert limit.mean == pytest.approx(alpha * 1.5**2, rel=1e-6)
    assert limit.moment(2) == pytest.approx(alpha * (1 + alpha) * 1.5**4, rel=1e-6)
    n = 1500
    W = 1.5 * np.random.default_rng(2).normal(size=(int(alpha * n), n)) / np.sqrt(n)
    assert Spectrum.of_matrix(W).split(1, 5) == pytest.approx(limit.split(1, 5), rel=0.01)


def test_bad_input_is_rejected():
    with pytest.raises(ValueError):
        Spectrum.of_singular_values(np.ones(5), 10, 6)
    with pytest.raises(ValueError):
        Spectrum([1.0, 2.0], [0.5, 0.5], alpha=0.5)
    with pytest.raises(ValueError):
        Spectrum([-1.0], [0.5], alpha=1)
