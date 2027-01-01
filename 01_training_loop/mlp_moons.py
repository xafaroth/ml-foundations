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
DTYPE = torch.float32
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

def plotTrainingLoss(losses):
    plt.figure(figsize=(16, 10))
    plt.plot(losses)
    plt.xlabel("iteration")
    plt.ylabel("cross-entropy loss")
    plt.title("Training loss")
    plt.yscale("log")  # optional but revealing
    plt.tight_layout()
    plt.show()

def normalizeFeatures(features):
    m_x = np.mean(features, axis=0)
    s_x = np.std(features, axis=0)
    return m_x, s_x, np.divide(features - m_x, s_x)

def overfit_one_batch(X_b, y_b, bug=None, lr=1e-2, max_steps=2000, seed=0):
    torch.manual_seed(seed)          # same init for every variant, so only the bug differs
    model = nn.Sequential(
        nn.Linear(2, 32), nn.ReLU(),
        nn.Linear(32, 32), nn.ReLU(),
        nn.Linear(32, 1),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=.01)
    loss_fn = nn.BCEWithLogitsLoss()
    losses = []
    for step in range(max_steps):
        z = model(X_b)
        loss = loss_fn(z, y_train_col)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())                         # the normal loop, with `if bug == "...":` branches
    return losses

if __name__ == "__main__":
    torch.manual_seed(42)
    X, y = make_moons(n_samples=1000, noise=0.25, random_state=0)
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=0, stratify=y_temp)
    m_X, s_X, X_train = normalizeFeatures(X_train)
    X_test, X_val = np.divide(X_test - m_X, s_X), np.divide(X_val - m_X, s_X)
    X_train_t = torch.tensor(X_train, dtype=DTYPE)
    y_train_t = torch.tensor(y_train, dtype=DTYPE)
    y_train_col = y_train_t.reshape(-1, 1)
    X_b = X_train_t[:32]
    y_b = y_train_col[:32]
    losses = overfit_one_batch(X_b, y_b)
    model = nn.Sequential(
        nn.Linear(2, 32), nn.ReLU(),
        nn.Linear(32, 32), nn.ReLU(),
        nn.Linear(32, 1),
    )
    plotTrainingLoss(losses)
