
import numpy as np
from mlfs.linear_regression import fit_ols, fit_gd


def make_data(seed=0, n=200, d=3):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = X @ np.array([2.0, -1.0, 0.5]) + 3.0 + 0.1 * rng.normal(size=n)
    return X, y


def test_gd_matches_ols():
    X, y = make_data()
    theta_ols = fit_ols(X, y)
    theta_gd, losses = fit_gd(X, y, lr=0.1, n_iters=2000)
    assert np.allclose(theta_gd, theta_ols, atol=1e-3)


def test_loss_decreases():
    X, y = make_data()
    _, losses = fit_gd(X, y, lr=0.1, n_iters=100)
    assert len(losses) == 100
    assert losses[-1] < losses[0]
    assert np.all(np.diff(losses) <= 1e-12)