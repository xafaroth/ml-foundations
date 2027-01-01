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

def save_json(data, fname):
    RESULTS.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, default=_to_json)   # keeps your _to_json helper
    with open(RESULTS / fname, "w") as f:
        f.write(text)

def plot_overfit_runs(runs, fname="moons_overfit_one_batch.png", threshold=1e-3):
    """runs: dict {label: list of losses}, e.g. {"clean": losses, "no_zero_grad": losses2, ...}"""
    RESULTS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    for label, losses in runs.items():
        ax.semilogy(losses, label=label, linewidth=1.5)
    ax.axhline(threshold, color="k", linestyle="--", linewidth=0.8, label=f"{threshold:g} target")
    ax.set_xlabel("step")
    ax.set_ylabel("training loss on one batch (log scale)")
    ax.set_title("Overfit-one-batch test: clean run vs planted bugs")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / fname)
    plt.close(fig)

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
    if bug == 'double_sigmoid':
        model.append(nn.Sigmoid())
    lr = 10 if bug == 'lr10' else lr
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    losses, steps = [], None
    for step in range(max_steps):
        z = model(X_b)
        if bug == "shape":
            loss = -1/X_b.shape[0] * torch.sum(y_b.ravel() * -torch.logaddexp(torch.zeros_like(z), -z) +
                                (1 - y_b.ravel()) * -torch.logaddexp(torch.zeros_like(z), z))
        else:
            loss = loss_fn(z, y_b)
        if not bug == "no_zero_grad":
            optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if losses[-1] < 1e-3:
            steps = step + 1
            break
    return losses, steps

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
    runs, summary = {}, {}
    for bug in [None, "no_zero_grad", "shape", "lr10", "double_sigmoid"]:
        label = bug or "clean"
        losses, steps = overfit_one_batch(X_b, y_b, bug=bug)
        runs[label] = losses
        summary[label] = {
            "steps_to_1e-3": steps,
            "final_loss": float(losses[-1]),
            "min_loss": float(min(losses)),
        }

    plot_overfit_runs(runs)
    save_json(summary, "moons_overfit_one_batch.json")