# ml-from-scratch

Classical machine learning algorithms implemented in NumPy, without scikit-learn or autograd. ┐(´ー｀)┌

I write this code while studying [MIT 6.390 Introduction to Machine Learning](https://introml.mit.edu/notes/). Each model is first derived on paper and then implemented.

## Implemented

- [x] Ordinary least squares (closed form)
- [x] Gradient descent
- [ ] Ridge regression with cross-validation for λ
- [ ] SGD and mini-batch gradient descent
- [ ] Logistic regression
- [ ] MLP with backpropagation
- [ ] k-means
- [ ] PCA

## Ordinary least squares

Let $X \in \mathbb{R}^{n \times d}$ and $y \in \mathbb{R}^n$. A column of ones is added to $X$, so the offset $\theta_0$ becomes part of $\theta \in \mathbb{R}^{d+1}$. The loss is

$$
J(\theta) = \frac{1}{n}\lVert X\theta - y \rVert^2 .
$$

$J$ is convex, so the minimum is where the gradient is zero:

$$
\nabla_\theta J = \frac{2}{n} X^\top (X\theta - y) = 0
\quad\Longrightarrow\quad
X^\top X \,\theta^\ast = X^\top y .
$$

This means the residual $X\theta^\ast - y$ is orthogonal to every column of $X$, so $X\theta^\ast$ is the projection of $y$ onto the column space of $X$.

The system is solved with `np.linalg.solve` instead of computing $(X^\top X)^{-1}$, because it is faster and more stable. If $X^\top X$ is singular, OLS has no unique solution, and ridge regression is needed.

## Gradient descent

The same loss $J$ is minimised step by step:

$$
\theta^{(t)} = \theta^{(t-1)} - \eta \, \frac{2}{n} X^\top \big(X\theta^{(t-1)} - y\big).
$$

`fit_gd` starts from $\theta^{(0)} = 0$, makes a fixed number of steps and saves $J$ after each step. For OLS the exact answer is known, so the test checks that gradient descent gives the same θ. Later models, such as logistic regression, have no closed form, and gradient descent will be the only way to train them.

For $f(x) = (x - c)^2$ each step multiplies the distance to the minimum by $r = 1 - 2\eta$:

| η | r | behaviour |
|---|---|---|
| very small | ≈ 1 | very slow convergence (－_－) zzZ |
| 0 < η < 0.5 | 0 < r < 1 | converges from one side |
| 0.5 | 0 | reaches the minimum in one step |
| 0.5 < η < 1 | −1 < r < 0 | jumps over the minimum, but converges |
| 1 | −1 | oscillates between two points |
| > 1 | \|r\| > 1 | diverges (╯°□°)╯︵ ┻━┻ |

## Usage

```python
import numpy as np
from mlfs.linear_regression import fit_ols, fit_gd, predict

X = np.array([[1.0], [2.0], [3.0]])
y = 3 * X[:, 0] + 2

theta = fit_ols(X, y)
theta_gd, losses = fit_gd(X, y, lr=0.1, n_iters=2000)
y_pred = predict(X, theta)
```

## Tests

```bash
pip install -r requirements.txt
pytest -q
```

OLS is tested on an exact line and against `np.linalg.lstsq`. Gradient descent is tested against OLS, and there is a test that the loss does not increase.

## Layout

```
mlfs/       models
tests/      pytest suite
notebooks/  plots and experiments
```
