import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
plt.rcParams.update({
    "font.size": 14,
    "figure.figsize": (14, 10),   # <- the actual lever
    "figure.dpi": 100,            # pixels = inches × dpi
    "savefig.dpi": 300,
})

REGULARIZERS = {
    "lasso": lambda w, lam: (lam * np.sum(np.abs(w)),  lam * np.sign(w)),
    "ridge": lambda w, lam: (lam * np.sum(w ** 2),     lam * 2 * w),
    "none":  lambda w, lam=0.0: (0.0, 0.0),
}

import json
from pathlib import Path

RESULTS = Path("01_training_loop/results")

def _to_json(o):
    """Fallback for json.dump: convert NumPy/torch values to plain Python."""
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):           # np.float64, np.int64, ...
        return o.item()
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().tolist()
    if isinstance(o, torch.dtype):
        return str(o)
    return str(o)                           # last resort: e.g. functions, None-like objects

def plotGapToSklearn(W, B, clf, every=1000):
    RESULTS.mkdir(parents=True, exist_ok=True)
    ref_w, ref_b = clf.coef_.ravel(), clf.intercept_[0]

    iters = np.arange(0, len(W), every)
    gap_w = [np.max(np.abs(W[i] - ref_w)) for i in iters]
    gap_b = [abs(B[i] - ref_b) for i in iters]

    plt.figure(figsize=(12, 7))
    plt.semilogy(iters, gap_w, label="max |w - sklearn coef|")
    plt.semilogy(iters, gap_b, label="|b - sklearn intercept|")
    plt.axhline(1e-4, color="k", linestyle="--", linewidth=0.8, label="1e-4 target")
    plt.xlabel("iteration")
    plt.ylabel("absolute gap (log scale)")
    plt.title("Convergence of hand-written GD to sklearn LogisticRegression")
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS / "gap_to_sklearn.png")
    plt.close()

    return float(gap_w[-1]), float(gap_b[-1])

def saveMetrics(metrics):
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=_to_json)

def normalizeFeatures(features):
    m_x = np.mean(features, axis=0)
    s_x = np.std(features, axis=0)
    return m_x, s_x, np.divide(features - m_x, s_x)

def forward(X, w, b):
    z = np.dot(X, w) + b
    return z, sigmoid(z)

def loss(y, z):
    N = y.shape[0]
    loss_i = -1/N * np.sum(y * -np.logaddexp(0, -z) + (1 - y) * -np.logaddexp(0, z))
    return loss_i

def gradients(X, y, p_hat):
    N = y.shape[0]
    gw = 1/N * X.T.dot(p_hat - y)
    gb = 1/N * np.sum(p_hat - y)
    return gw, gb

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def train(X_train, y_train, w, b, max_iter, alpha, rglr, lm_i):
    L, W, B = [], [w], [b]
    type_penalty = rglr.lower()
    for i in range(max_iter):
        # z, p_hat = forward(X_train, w, b) # using logaddexp for numerical stability
        penalty_val, penalty_grad = REGULARIZERS[type_penalty](w, lm_i)
        z = X_train @ w + b
        L.append(loss(y_train, z) + penalty_val)
        gw, gb = gradients(X_train, y_train, sigmoid(z))
        w = w - alpha * (gw + penalty_grad)
        b = b - alpha * gb
        W.append(w)
        B.append(b)
    return L, W, B


def plotCoeffs(weights, names):
    coefs = pd.Series(weights, index=names).sort_values()
    coefs.plot(kind="barh", figsize=(16, 20))
    plt.axvline(0, color="k", linewidth=0.8)
    plt.xlabel("weight (standardized features)")
    plt.title("Logistic regression weights")
    plt.show()

def plotTrainingLoss(losses):
    plt.figure(figsize=(16, 10))
    plt.plot(losses)
    plt.xlabel("iteration")
    plt.ylabel("cross-entropy loss")
    plt.title("Training loss")
    plt.yscale("log")  # optional but revealing
    plt.tight_layout()
    plt.show()

def plotWeights(weights):
    plt.figure(figsize=(16, 10))
    plt.plot(weights)
    plt.xlabel("iteration")
    plt.ylabel("weight value")
    plt.title("Weight trajectories (all features)")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    data = load_breast_cancer()
    X = data.data
    y = data.target
    # mX, sX, nX = normalizeFeatures(X)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    m_X, s_X, X_train = normalizeFeatures(X_train)
    X_test = np.divide(X_test - m_X, s_X)
    w, b = np.zeros(X_test.shape[1]), 0.0
    max_iter, alpha, lm = 100000, .1, [.5 / X_train.shape[0]]
    regularization = 'ridge'
    for lm_i in lm:
        L, W, B = train(X_train, y_train, w, b, max_iter, alpha, regularization, lm_i)
        names = data.feature_names
        z_test = X_test @ W[-1] + B[-1]
        z_prob = sigmoid(z_test)
        y_pred = (z_prob >= 0.5).astype(int)        # returns 1 if >= 0.5, 0 otherwise
        print("accuracy :", accuracy_score(y_test, y_pred))
        print("confusion:\n", confusion_matrix(y_test, y_pred))
        print("precision:", precision_score(y_test, y_pred))
        print("recall   :", recall_score(y_test, y_pred))
        plotTrainingLoss(L)
        plotWeights(np.abs(W))
        plotCoeffs(W[-1], names)
    clf = LogisticRegression(tol=1e-10, max_iter=10000)
    clf.fit(X_train, y_train)
    clf.predict(X_test)
    clf.predict_proba(X_test)
    gap_w, gap_b = plotGapToSklearn(W, B, clf)
    saveMetrics({
        "lambda": lm,
        "sklearn alpha": clf.alpha,
        "n_train": int(X_train.shape[0]),
        "alpha": alpha,
        "max_iter": max_iter,
        "max_abs_gap_weights": gap_w,
        "abs_gap_intercept": gap_b,
        "sklearn tol": clf.tol,
        "sklearn niter": clf.n_iter_[0],
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
    })

    print('sth')