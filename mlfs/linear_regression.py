import numpy as np
def add_bias(x):
    return np.hstack([np.ones((x.shape[0], 1)), x])


def fit_ols(X, y):
    xb = add_bias(X)
    a = xb.T @ xb
    b = xb.T @ y
    return np.linalg.solve(a, b)

def predict(x, theta):
    return add_bias(x) @ theta

X = np.array([[1.0], [2.0], [3.0]])
y = 3 * X[:, 0] + 2
print(fit_ols(X, y))  # має бути ≈ [2., 3.]