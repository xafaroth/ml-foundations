import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from matplotlib.pyplot import subplots
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
import pandas as pd
from sklearn.model_selection import train_test_split
plt.rcParams.update({
    "font.size": 14,
    "figure.figsize": (14, 10),   # <- the actual lever
    "figure.dpi": 100,            # pixels = inches × dpi
    "savefig.dpi": 300,
})

def normalizeFeatures(features):
    m_x = np.mean(features, axis=0)
    s_x = np.std(features, axis=0)
    return m_x, s_x, np.divide(features - m_x, s_x)

def forward(X, w, b):
    z = np.dot(X, w) + b
    return z, sigmoid(z)

def loss(y, p_hat):
    N = y.shape[0]
    L = -1/N * np.sum(y * np.log(p_hat) + (1 - y) * np.log(1 - p_hat))
    return L

def gradients(X, y, p_hat):
    N = y.shape[0]
    gw = 1/N * X.T.dot(p_hat - y)
    gb = 1/N * np.sum(p_hat - y)
    return gw, gb

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def train(X_train, y_train, w, b, max_iter, alpha):
    L, W, B = [], [], []
    for i in range(max_iter):
        W.append(w)
        B.append(b)
        z, p_hat = forward(X_train, w, b)
        L.append(loss(y_train, p_hat))
        gw, gb = gradients(X_train, y_train, p_hat)
        w = w - alpha * gw
        b = b - alpha * gb
    return L, W, B


def plotCoeffs(weights, names):
    coefs = pd.Series(weights, index=names).sort_values()
    coefs.plot(kind="barh", figsize=(16, 20))
    plt.axvline(0, color="k", linewidth=0.8)
    plt.xlabel("weight (standardized features)")
    plt.title("Logistic regression weights")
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
    max_iter, alpha = 100, .1
    L, W, B = train(X_train, y_train, w, b, max_iter, alpha)
    names = data.feature_names
    plotCoeffs(W[-1], names)
    z_test = X_test @ W[-1] + B[-1]
    z_prob = sigmoid(z_test)
    y_pred = (z_prob >= 0.5).astype(int)        # returns 1 if >= 0.5, 0 otherwise
    print("accuracy :", accuracy_score(y_test, y_pred))
    print("confusion:\n", confusion_matrix(y_test, y_pred))
    print("precision:", precision_score(y_test, y_pred))
    print("recall   :", recall_score(y_test, y_pred))

    # plt.plot(np.arange(0, max_iter), L)
    # plt.show()

    print('sth')