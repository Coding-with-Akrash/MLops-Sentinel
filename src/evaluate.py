"""Evaluation harness producing a benchmark table from a saved model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from data import load_config, load_csv, standardize, train_val_test_split
from model import MLP


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def macro_f1(cm: np.ndarray) -> float:
    n_classes = cm.shape[0]
    f1s = []
    for i in range(n_classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1s.append(f1)
    return float(np.mean(f1s))


def evaluate(model_path: str, data_path: str, config_path: str = "config.yaml") -> dict:
    config = load_config(config_path)
    model_cfg = config["model"]

    full = load_csv(data_path, config)
    train_ds, val_ds, test_ds = train_val_test_split(full, config)
    train_ds, val_ds, test_ds, _ = standardize(train_ds, val_ds, test_ds)

    model = MLP.load(model_path)
    probs, _, _ = model.forward(test_ds.X)
    preds = np.argmax(probs, axis=1)

    n_classes = int(model_cfg["output_dim"])
    cm = confusion_matrix(test_ds.y, preds, n_classes)
    acc = float(np.mean(preds == test_ds.y))
    f1 = macro_f1(cm)

    # Per-class precision / recall
    per_class = []
    for i in range(n_classes):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        per_class.append({"class": i, "precision": precision, "recall": recall})

    results = {
        "model_path": model_path,
        "data_path": data_path,
        "n_test_samples": int(len(test_ds.y)),
        "n_classes": n_classes,
        "accuracy": round(acc, 4),
        "f1_macro": round(f1, 4),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "feature_names": test_ds.feature_names,
        "target_names": test_ds.target_names,
    }

    print("=" * 40)
    print("MLOps Platform — Evaluation Benchmark")
    print("=" * 40)
    print(f"Model:      {model_path}")
    print(f"Test samples: {results['n_test_samples']}")
    print(f"Accuracy:   {acc:.4f}")
    print(f"F1 (macro): {f1:.4f}")
    print("-" * 40)
    print("Confusion matrix (rows=true, cols=pred):")
    print(cm)
    print("-" * 40)
    for pc in per_class:
        print(f"Class {pc['class']}: precision={pc['precision']:.4f} recall={pc['recall']:.4f}")
    print("=" * 40)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained model")
    parser.add_argument("--model", required=True, help="Path to model.npz")
    parser.add_argument("--data", default="data/sample.csv")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    evaluate(model_path=args.model, data_path=args.data, config_path=args.config)


if __name__ == "__main__":
    main()