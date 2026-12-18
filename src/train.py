"""Training loop with custom cross-entropy loss, early stopping, and checkpointing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from data import load_config, load_csv, standardize, train_val_test_split
from model import MLP


def cross_entropy_loss(probs: np.ndarray, y_true: np.ndarray, model: MLP) -> float:
    """Mean cross-entropy loss plus L2 regularization penalty."""
    n_samples = probs.shape[0]
    n_classes = probs.shape[1]
    y_one_hot = np.zeros((n_samples, n_classes))
    y_one_hot[np.arange(n_samples), y_true] = 1.0
    eps = 1e-12
    ce = -np.mean(np.sum(y_one_hot * np.log(probs + eps), axis=1))
    l2 = sum(np.sum(w ** 2) for w in [l.weights for l in model.layers])
    return float(ce + 0.5 * model.l2_lambda * l2)


def accuracy(probs: np.ndarray, y_true: np.ndarray) -> float:
    preds = np.argmax(probs, axis=1)
    return float(np.mean(preds == y_true))


def train(config_path: str = "config.yaml", data_path: str = "data/sample.csv", epochs: int | None = None, out: str = "artifacts") -> dict:
    config = load_config(config_path)
    seed = int(config.get("seed", 42))
    np.random.seed(seed)

    model_cfg = config["model"]
    train_cfg_epochs = int(model_cfg.get("epochs", 50))
    epochs = epochs if epochs is not None else train_cfg_epochs
    lr = float(model_cfg.get("learning_rate", 0.05))
    l2 = float(model_cfg.get("l2_lambda", 0.001))
    patience = int(model_cfg.get("early_stopping_patience", 5))
    batch_size = int(model_cfg.get("batch_size", 16))

    full = load_csv(data_path, config)
    train_ds, val_ds, test_ds = train_val_test_split(full, config)
    train_ds, val_ds, test_ds, stats = standardize(train_ds, val_ds, test_ds)

    layer_sizes = [
        int(model_cfg["input_dim"]),
        *map(int, model_cfg["hidden_dims"]),
        int(model_cfg["output_dim"]),
    ]
    model = MLP(layer_sizes=layer_sizes, learning_rate=lr, l2_lambda=l2)

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0

    n_train = len(train_ds.X)

    for epoch in range(epochs):
        # Mini-batch training
        perm = np.random.permutation(n_train)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = train_ds.X[idx]
            yb = train_ds.y[idx]

            probs, activations, pre_acts = model.forward(xb)
            grads = model.backward(xb, yb, activations, pre_acts)
            model.update(grads)

        # Epoch metrics
        train_probs, _, _ = model.forward(train_ds.X)
        val_probs, _, _ = model.forward(val_ds.X)

        train_loss = cross_entropy_loss(train_probs, train_ds.y, model)
        val_loss = cross_entropy_loss(val_probs, val_ds.y, model)
        train_acc = accuracy(train_probs, train_ds.y)
        val_acc = accuracy(val_probs, val_ds.y)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        # Early stopping checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = (model.layers[0].weights.copy(), model.layers[0].biases.copy(),
                          model.layers[1].weights.copy(), model.layers[1].biases.copy(),
                          model.layers[2].weights.copy(), model.layers[2].biases.copy())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    # Restore best checkpoint
    if best_state is not None:
        for layer, w, b in zip(model.layers, best_state[0::2], best_state[1::2]):
            layer.weights = w
            layer.biases = b

    # Final test evaluation
    test_probs, _, _ = model.forward(test_ds.X)
    test_loss = cross_entropy_loss(test_probs, test_ds.y, model)
    test_acc = accuracy(test_probs, test_ds.y)

    out_path = Path(out)
    out_path.mkdir(parents=True, exist_ok=True)

    model_path = out_path / "model.npz"
    model.save(model_path)

    metrics = {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "train_accuracy": float(history["train_acc"][-1]),
        "val_accuracy": float(history["val_acc"][-1]),
        "epochs_run": len(history["train_loss"]),
        "seed": seed,
        "layer_sizes": layer_sizes,
        "data_stats": stats,
    }
    with open(out_path / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    print(f"Training complete: test_accuracy={test_acc:.4f} test_loss={test_loss:.4f} epochs={len(history['train_loss'])}")
    print(f"Model saved to {model_path}")
    print(f"Metrics saved to {out_path / 'metrics.json'}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the custom MLP model")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--data", default="data/sample.csv")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--out", default="artifacts")
    args = parser.parse_args()

    train(config_path=args.config, data_path=args.data, epochs=args.epochs, out=args.out)


if __name__ == "__main__":
    main()