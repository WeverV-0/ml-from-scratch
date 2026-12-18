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

def fit_gd(X, y, lr, n_iters) -> tuple:
    losses = []
    xb = add_bias(X)
    theta = np.zeros(xb.shape[1])
    for _ in range(n_iters):
        grad = 2/xb.shape[0] *(xb.T@xb@theta - xb.T@y)
        theta = theta - lr * grad
        r = xb@theta-y
        j = 1/xb.shape[0]*(r.T@r)
        losses.append(j)
    return theta, losses