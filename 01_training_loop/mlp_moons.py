import numpy as np
import torch.nn as nn
import torch
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from pathlib import Path
import matplotlib.pyplot as plt
import json

RESULTS = Path("01_training_loop/results")
DTYPE = torch.float64
tag = str(DTYPE).split(".")[-1]          # "float32" or "float64"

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
    return str(o)

def save_metrics(metrics, dtype):
    RESULTS.mkdir(parents=True, exist_ok=True)
    fname = f"torch_metrics_{str(dtype).split('.')[-1]}.json"   # torch_metrics_float64.json
    text = json.dumps(metrics, indent=2, default=_to_json)      # build fully first...
    with open(RESULTS / fname, "w") as f:                       # ...then write: no half-written files
        f.write(text)

def plot_boundary(model, X, y, fname, title, grid_n=300, pad=0.5):
    """Probability map + 0.5 contour of a model taking (N,2) standardized inputs.
    `model` is a callable: numpy (M,2) -> numpy (M,) probabilities."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    x0, x1 = X[:, 0].min() - pad, X[:, 0].max() + pad
    y0, y1 = X[:, 1].min() - pad, X[:, 1].max() + pad
    xx, yy = np.meshgrid(np.linspace(x0, x1, grid_n), np.linspace(y0, y1, grid_n))
    grid = np.c_[xx.ravel(), yy.ravel()]
    P = model(grid).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(7, 6))
    cf = ax.contourf(xx, yy, P, levels=20, cmap="RdBu_r", alpha=0.6, vmin=0, vmax=1)
    ax.contour(xx, yy, P, levels=[0.5], colors="k", linewidths=1.5)
    ax.scatter(X[y == 0, 0], X[y == 0, 1], s=12, c="#257de0", edgecolors="white", linewidths=0.4, label="class 0")
    ax.scatter(X[y == 1, 0], X[y == 1, 1], s=12, c="#f47230", edgecolors="white", linewidths=0.4, label="class 1")
    fig.colorbar(cf, ax=ax, label="P(class 1)")
    ax.set_title(title); ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout(); fig.savefig(RESULTS / fname); plt.close(fig)

class TorchLogReg(nn.Module):
    def __init__(self, nFeatures):
        super(TorchLogReg, self).__init__()
        self.linear = nn.Linear(nFeatures, 1)

    def forward(self, X):
        # X shape: (N, n_features)
        z = self.linear(X)
        return z

def normalizeFeatures(features):
    m_x = np.mean(features, axis=0)
    s_x = np.std(features, axis=0)
    return m_x, s_x, np.divide(features - m_x, s_x)

def closure():
    z = model(X_train_t)
    loss = loss_fn(z, y_train_col) + lam * (model.linear.weight ** 2).sum()
    optimizer.zero_grad()
    loss.backward()
    return loss

if __name__ == "__main__":
    torch.manual_seed(42)
    X, y = make_moons(n_samples=1000, noise=0.25, random_state=0)
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=0, stratify=y_temp)
    m_X, s_X, X_train = normalizeFeatures(X_train)
    X_test, X_val = np.divide(X_test - m_X, s_X), np.divide(X_val - m_X, s_X)
    '''
    X_train_t = torch.tensor(X_train, dtype=DTYPE)
    y_train_t = torch.tensor(y_train, dtype=DTYPE)
    y_train_col = y_train_t.reshape(-1, 1)
    X_test_t = torch.tensor(X_test, dtype=DTYPE)
    model = TorchLogReg(nFeatures=X_test_t.shape[1]).to(DTYPE)
    loss_fn = nn.BCEWithLogitsLoss()
    outer_iter, inner_iter, lam, learningRate = 100, 5, 0.5 / X_train.shape[0], 0.1
    # optimizer = torch.optim.SGD(model.parameters(), lr=learningRate) # lr is learning rate
    optimizer = torch.optim.LBFGS(model.parameters(), line_search_fn='strong_wolfe', max_iter=inner_iter,
                                  tolerance_grad=1e-10, tolerance_change=1e-15)
    '''
    clf = LogisticRegression(tol=1e-10, max_iter=10000)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_val)
    y_proba = clf.predict_proba(X_val)[:, 1]
    print("accuracy :", accuracy_score(y_val, y_pred))
    print("confusion:\n", confusion_matrix(y_val, y_pred))
    print("precision:", precision_score(y_val, y_pred))
    print("recall   :", recall_score(y_val, y_pred))
    plot_boundary(lambda G: clf.predict_proba(G)[:, 1], X_val, y_val, "moons_logreg_boundary.png",
                  "Logistic regression")

    '''
    save_metrics({
        "dtype": str(DTYPE),
        "optimizer": type(optimizer).__name__,
        "optimizer_settings": dict(optimizer.defaults),  # lr, max_iter, tolerances, line search, ...
        "outer_iter": outer_iter,
        "lambda": lam,
        "n_train": int(X_train_t.shape[0]),
        "final_loss": float(losses[-1]),
        "max_abs_gap_weights": final_gap_w,
        "abs_gap_intercept": final_gap_b,
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
        "sklearn": {
            "alpha": clf.alpha,
            "tol": clf.tol,
            "max_iter": clf.max_iter,
            "n_iter": int(clf.n_iter_[0]),
        },
    }, DTYPE)'''