"""
model_utils.py
--------------
Shared helpers for data loading, model training, evaluation, and plotting.
Used by both app.py (Flask backend) and the documentation notebook.
"""

import io
import base64
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss, confusion_matrix

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_and_split_data():
    """Load Wine dataset, scale features, return split arrays + metadata."""
    wine = load_wine()
    X, y = wine.data, wine.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    return {
        "X_train":       X_train_scaled,
        "X_test":        X_test_scaled,
        "y_train":       y_train,
        "y_test":        y_test,
        "scaler":        scaler,
        "feature_names": list(wine.feature_names),
        "class_names":   wine.target_names.tolist(),
        "feature_min":   X.min(axis=0).tolist(),
        "feature_max":   X.max(axis=0).tolist(),
        "feature_mean":  X.mean(axis=0).tolist(),
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_model(y_true, y_pred, y_prob=None):
    """Return a dict of classification metrics."""
    metrics = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1":       round(float(f1_score(y_true, y_pred, average="weighted")), 4),
    }
    if y_prob is not None:
        metrics["log_loss"] = round(float(log_loss(y_true, y_prob)), 4)
    return metrics


# ---------------------------------------------------------------------------
# Confusion Matrix (returns base64 PNG)
# ---------------------------------------------------------------------------

def confusion_matrix_b64(y_true, y_pred, class_names, title):
    cm  = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))

    fig.patch.set_facecolor("#0d1321")
    ax.set_facecolor("#0d1321")

    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        ax=ax, linewidths=0.5, linecolor="#1e2d4a",
        cbar_kws={"shrink": 0.8}
    )
    ax.set_title(title, color="#e2e8f0", fontsize=13, pad=14, fontweight="bold")
    ax.set_xlabel("Predicted", color="#94a3b8", fontsize=11)
    ax.set_ylabel("Actual",    color="#94a3b8", fontsize=11)
    ax.tick_params(colors="#94a3b8")
    plt.setp(ax.get_xticklabels(), color="#94a3b8")
    plt.setp(ax.get_yticklabels(), color="#94a3b8", rotation=0)

    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(colors="#94a3b8")

    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png", dpi=120, facecolor=fig.get_facecolor())
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return b64


# ---------------------------------------------------------------------------
# PyTorch MLP
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    def __init__(self, input_size=13, hidden1=64, hidden2=32, n_classes=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden1),
            nn.BatchNorm1d(hidden1),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden1, hidden2),
            nn.BatchNorm1d(hidden2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden2, n_classes),
        )

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------
# Training Functions
# ---------------------------------------------------------------------------

def train_sklearn(data, n_estimators=100, max_depth=None, callback=None):
    """Train Random Forest, return (model, metrics, cm_b64, y_pred)."""
    t0 = time.time()

    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(data["X_train"], data["y_train"])

    train_time = round(time.time() - t0, 4)
    y_pred = rf.predict(data["X_test"])
    y_prob = rf.predict_proba(data["X_test"])

    metrics = evaluate_model(data["y_test"], y_pred, y_prob)
    metrics["train_time"] = train_time

    cm = confusion_matrix_b64(
        data["y_test"], y_pred, data["class_names"], "Random Forest – sklearn flavor"
    )

    if callback:
        callback("sklearn_done", metrics)

    return rf, metrics, cm, y_pred


def train_pytorch(data, epochs=50, lr=0.001, hidden1=64, hidden2=32, callback=None):
    """Train MLP, stream epoch events via callback, return (model, metrics, cm_b64, y_pred)."""
    X_tr = torch.FloatTensor(data["X_train"])
    y_tr = torch.LongTensor(data["y_train"])
    X_te = torch.FloatTensor(data["X_test"])

    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=32, shuffle=True)

    model     = MLP(hidden1=hidden1, hidden2=hidden2)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    criterion = nn.CrossEntropyLoss()

    loss_history = []
    t0 = time.time()

    model.train()
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        for X_b, y_b in loader:
            optimizer.zero_grad()
            loss = criterion(model(X_b), y_b)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg = round(epoch_loss / len(loader), 5)
        loss_history.append(avg)
        scheduler.step(avg)

        if callback:
            callback("pytorch_progress", {
                "epoch": epoch,
                "total": epochs,
                "loss":  avg,
                "pct":   int(epoch / epochs * 100),
            })

    train_time = round(time.time() - t0, 4)

    model.eval()
    with torch.no_grad():
        logits = model(X_te)
        probs  = torch.softmax(logits, dim=1).numpy()
        preds  = np.argmax(probs, axis=1)

    metrics = evaluate_model(data["y_test"], preds, probs)
    metrics["train_time"]   = train_time
    metrics["loss_history"] = loss_history

    cm = confusion_matrix_b64(
        data["y_test"], preds, data["class_names"], "MLP Classifier – pytorch flavor"
    )

    if callback:
        callback("pytorch_done", metrics)

    return model, metrics, cm, preds
