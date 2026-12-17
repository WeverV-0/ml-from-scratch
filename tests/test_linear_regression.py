import random

import numpy as np
from mlfs.linear_regression import fit_ols, predict, add_bias

np.random.seed(37)

def test_fit_ols_recovers_exact_line():
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = 3 * X[:, 0] + 2
    theta = fit_ols(X, y)
    assert np.allclose(theta, [2.0, 3.0])


def test_fit_ols_matches_numpy_lstsq():
    true_theta = np.array([2.0, 3.0, 4.0])
    x = np.random.randn(100, 3)
    y = x @ true_theta +4+ 0.1*np.random.randn(100)
    theta = fit_ols(x, y)
    theta_ref = np.linalg.lstsq(add_bias(x), y, rcond=None)[0]
    assert np.allclose(theta_ref, theta)


def test_predict_shape():
    x = np.random.randn(100, 3)
    theta = np.array([2.0, 3.0, 4.0, 6.0])