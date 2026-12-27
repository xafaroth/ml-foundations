import numpy as np
import torch.nn as nn
import torch
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

class TorchLogReg(nn.Module):
    def __init__(self, nFeatures):
        super(TorchLogReg, self).__init__()
        self.linear = nn.Linear(nFeatures, 1)

    def forward(self, X):
        # X shape: (N, n_features)
        z = self.linear(X)              # (N, 1)
        return z                        # RAW scores — do NOT apply sigmoid here

def normalizeFeatures(features):
    m_x = np.mean(features, axis=0)
    s_x = np.std(features, axis=0)
    return m_x, s_x, np.divide(features - m_x, s_x)

if __name__ == "__main__":
    data = load_breast_cancer()
    X = data.data
    y = data.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    m_X, s_X, X_train = normalizeFeatures(X_train)
    X_test = np.divide(X_test - m_X, s_X)
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    y_train_col = y_train_t.reshape(-1, 1)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    model = TorchLogReg(nFeatures=X_test_t.shape[1])
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    max_iter = 100
    for i in range(max_iter):
        z = model(X_train_t)
        loss = loss_fn(z, y_train_col)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    proba = torch.sigmoid(model(X_test_t))  # sigmoid ONLY at inference
    y_pred = (proba >= 0.5)
