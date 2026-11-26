from __future__ import annotations

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report


def load_dataset(path: str) -> tuple[list[str], list[int]]:
    df = pd.read_csv(path)
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("CSV must contain 'text' and 'label' columns")
    texts = df["text"].astype(str).tolist()
    labels = df["label"].astype(int).tolist()
    return texts, labels


def save_metrics(path: str, y_true, y_pred, model_name: str) -> None:
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, digits=4)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"model: {model_name}\n")
        f.write(f"accuracy: {acc:.4f}\n\n")
        f.write(report)
