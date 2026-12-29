import numpy as np
import torch.nn as nn
import torch
from sklearn.datasets import load_breast_cancer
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

def plot_loss(losses, fname=f"torch_loss_{tag}.png", title="Training loss (BCE + L2)"):
    RESULTS.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 6))
    plt.semilogy(losses)
    plt.xlabel("iteration")
    plt.ylabel("loss (log scale)")
    plt.title(title)
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS / fname)
    plt.close()

def plot_weights(W_hist, fname=f"torch_weights_{tag}.png", names=None, top_k=None):
    """W_hist: list of (n_features,) arrays, one per iteration."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    W = np.stack(W_hist)                        # (n_iter, n_features)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # left: every weight's trajectory (optionally only the largest at the end)
    idx = np.arange(W.shape[1])
    if top_k is not None:
        idx = np.argsort(-np.abs(W[-1]))[:top_k]
    for j in idx:
        label = names[j] if (names is not None and top_k is not None) else None
        ax1.plot(W[:, j], label=label, linewidth=1)
    ax1.axhline(0, color="k", linewidth=0.8)
    ax1.set_xlabel("iteration")
    ax1.set_ylabel("weight value")
    ax1.set_title("Weight trajectories")
    if top_k is not None and names is not None:
        ax1.legend(fontsize=8)

    # right: overall weight norm, should flatten out once regularized
    ax2.plot(np.linalg.norm(W, axis=1))
    ax2.set_xlabel("iteration")
    ax2.set_ylabel("||w||")
    ax2.set_title("Weight norm")

    for ax in (ax1, ax2):
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / fname)
    plt.close(fig)

def plotGapToSklearn(W, B, clf, every=1000,
                     fname="torch_gap_to_sklearn.png",
                     title="Convergence of torch to sklearn LogisticRegression"):
    RESULTS.mkdir(parents=True, exist_ok=True)
    ref_w, ref_b = clf.coef_.ravel(), clf.intercept_[0]

    iters = np.arange(0, len(W), every)
    gap_w = [np.max(np.abs(W[i] - ref_w)) for i in iters]
    gap_b = [abs(B[i] - ref_b) for i in iters]

    plt.figure(figsize=(12, 7))
    plt.title(title)
    plt.semilogy(iters, gap_w, label="max |w - sklearn coef|")
    plt.semilogy(iters, gap_b, label="|b - sklearn intercept|")
    plt.axhline(1e-4, color="k", linestyle="--", linewidth=0.8, label="1e-4 target")
    plt.xlabel("iteration")
    plt.ylabel("absolute gap (log scale)")
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS / fname)
    plt.close()
    return float(gap_w[-1]), float(gap_b[-1])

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
    data = load_breast_cancer()
    X = data.data
    y = data.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    m_X, s_X, X_train = normalizeFeatures(X_train)
    X_test = np.divide(X_test - m_X, s_X)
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
    losses, W_hist, B_hist = [], [], []
    for i in range(outer_iter):
        loss = optimizer.step(closure)
        ''' #region: SGD
        z = model(X_train_t)
        loss = loss_fn(z, y_train_col) + lam * (model.linear.weight ** 2).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        #endregion '''
        losses.append(loss.item())
        W_hist.append(model.linear.weight.detach().cpu().numpy().ravel().copy())
        B_hist.append(model.linear.bias.item())

    model.eval()    # does nothing to log regression, but considered a good practice
    with torch.no_grad():
        proba = torch.sigmoid(model(X_test_t))
        y_pred = (proba >= 0.5)
    y_pred = y_pred.numpy().ravel()
    print("accuracy :", accuracy_score(y_test, y_pred))
    print("confusion:\n", confusion_matrix(y_test, y_pred))
    print("precision:", precision_score(y_test, y_pred))
    print("recall   :", recall_score(y_test, y_pred))

    # now with sklearn log regression
    clf = LogisticRegression(tol=1e-10, max_iter=10000)
    clf.fit(X_train, y_train)
    clf.predict(X_test)
    clf.predict_proba(X_test)
    gap_w, gap_b = plotGapToSklearn(W_hist, B_hist, clf, every=1, fname=f"torch_gap_to_sklearn_{tag}.png",
                                title=f"PyTorch L-BFGS ({tag}) vs sklearn")

    final_gap_w = float(np.max(np.abs(W_hist[-1] - clf.coef_.ravel())))
    final_gap_b = float(abs(B_hist[-1] - clf.intercept_[0]))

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
    }, DTYPE)
    plot_loss(losses)
    plot_weights(W_hist, names=data.feature_names, top_k=8)