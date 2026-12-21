"""Logistic regression from scratch with NumPy.

Model:  p = sigmoid(X @ w + b)
Loss:   mean binary cross-entropy + (lam / 2) * ||w||^2   (bias not penalised)
Fit:    batch gradient descent
"""
import numpy as np


def sigmoid(z):
    z = np.clip(z, -500, 500)            # stop exp() overflowing for huge |z|
    return 1.0 / (1.0 + np.exp(-z))


def bce_loss(y, p, w, lam):
    eps = 1e-12                          # stop log(0)
    p = np.clip(p, eps, 1 - eps)
    data_loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    l2 = 0.5 * lam * np.sum(w ** 2)
    return data_loss + l2


def gradients(X, y, p, w, lam):
    n = X.shape[0]
    error = p - y                        # dLoss/dz for each patient
    grad_w = X.T @ error / n + lam * w   # average over patients, plus L2 pull
    grad_b = np.mean(error)
    return grad_w, grad_b


class LogisticRegressionScratch:
    def __init__(self, lr=0.1, n_iter=20000, lam=0.0, tol=1e-9):
        self.lr = lr                     # step size
        self.n_iter = n_iter             # maximum number of steps
        self.lam = lam                   # L2 strength (0 = no penalty)
        self.tol = tol                   # stop when the loss barely changes

    def fit(self, X, y):
        n_features = X.shape[1]
        self.w = np.zeros(n_features)
        self.b = 0.0
        self.loss_history = []
        for _ in range(self.n_iter):
            p = sigmoid(X @ self.w + self.b)                 # forward pass
            loss = bce_loss(y, p, self.w, self.lam)
            self.loss_history.append(loss)
            grad_w, grad_b = gradients(X, y, p, self.w, self.lam)
            self.w -= self.lr * grad_w                       # step downhill
            self.b -= self.lr * grad_b
            if len(self.loss_history) > 1 and abs(self.loss_history[-2] - loss) < self.tol:
                break
        return self

    def predict_proba(self, X):
        return sigmoid(X @ self.w + self.b)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


def gradient_check(X, y, w, b, lam, h=1e-6):
    """Compare the analytic gradient with a numerical one (finite differences)."""
    p = sigmoid(X @ w + b)
    grad_w, _ = gradients(X, y, p, w, lam)
    numeric = np.zeros_like(w)
    for j in range(len(w)):
        w_up, w_down = w.copy(), w.copy()
        w_up[j] += h
        w_down[j] -= h
        loss_up = bce_loss(y, sigmoid(X @ w_up + b), w_up, lam)
        loss_down = bce_loss(y, sigmoid(X @ w_down + b), w_down, lam)
        numeric[j] = (loss_up - loss_down) / (2 * h)
    return np.max(np.abs(grad_w - numeric))
