"""Unit and integration tests for the MLOps platform."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from data import load_config, load_csv, standardize, train_val_test_split
from drift import detect_drift, population_stability_index, kolmogorov_smirnov
from evaluate import confusion_matrix, macro_f1, evaluate
from model import MLP


def test_config_loads():
    config = load_config("config.yaml")
    assert config["seed"] == 42
    assert config["model"]["input_dim"] == 4
    assert config["model"]["output_dim"] == 3


def test_data_load_and_split():
    config = load_config("config.yaml")
    dataset = load_csv("data/sample.csv", config)
    assert dataset.X.shape[1] == 4
    assert len(dataset.y) == len(dataset.X)

    train_ds, val_ds, test_ds = train_val_test_split(dataset, config)
    assert len(train_ds.X) + len(val_ds.X) + len(test_ds.X) == len(dataset.X)
    assert train_ds.X.shape[1] == 4


def test_standardize_deterministic():
    config = load_config("config.yaml")
    dataset = load_csv("data/sample.csv", config)
    train_ds, val_ds, test_ds = train_val_test_split(dataset, config)
    train_s, val_s, test_s, stats = standardize(train_ds, val_ds, test_ds)

    # Train set should have mean ~0 and std ~1 after standardization
    assert abs(train_s.X.mean(axis=0).max()) < 1e-6
    assert np.allclose(train_s.X.std(axis=0), 1.0, atol=1e-6)
    assert "mean" in stats and "std" in stats


def test_mlp_forward_backward_shapes():
    model = MLP(layer_sizes=[4, 8, 3])
    x = np.random.randn(5, 4)
    probs, activations, pre_acts = model.forward(x)
    assert probs.shape == (5, 3)
    assert np.allclose(probs.sum(axis=1), 1.0)

    y = np.array([0, 1, 2, 0, 1])
    grads = model.backward(x, y, activations, pre_acts)
    assert len(grads) == len(model.layers)


def test_mlp_predict_shapes():
    model = MLP(layer_sizes=[4, 8, 3])
    x = np.random.randn(10, 4)
    preds = model.predict(x)
    proba = model.predict_proba(x)
    assert preds.shape == (10,)
    assert proba.shape == (10, 3)
    assert set(preds.tolist()) <= {0, 1, 2}


def test_save_load_roundtrip(tmp_path):
    model = MLP(layer_sizes=[4, 8, 3])
    x = np.random.randn(4, 4)
    before = model.predict_proba(x)

    path = tmp_path / "model.npz"
    model.save(path)

    loaded = MLP.load(path)
    after = loaded.predict_proba(x)
    assert np.allclose(before, after)


def test_early_stopping_reduces_epochs():
    config = load_config("config.yaml")
    dataset = load_csv("data/sample.csv", config)
    train_ds, val_ds, test_ds = train_val_test_split(dataset, config)
    train_ds, val_ds, test_ds, _ = standardize(train_ds, val_ds, test_ds)

    model = MLP(layer_sizes=[4, 8, 3], learning_rate=0.5, l2_lambda=0.0)
    n_train = len(train_ds.X)
    # Train with tiny patience; should stop early
    best_val = float("inf")
    patience = 1
    counter = 0
    epochs_run = 0
    for epoch in range(200):
        perm = np.random.permutation(n_train)
        for start in range(0, n_train, 8):
            idx = perm[start : start + 8]
            probs, acts, pre = model.forward(train_ds.X[idx])
            grads = model.backward(train_ds.X[idx], train_ds.y[idx], acts, pre)
            model.update(grads)
        val_probs, _, _ = model.forward(val_ds.X)
        from train import cross_entropy_loss

        vl = cross_entropy_loss(val_probs, val_ds.y, model)
        epochs_run = epoch + 1
        if vl < best_val:
            best_val = vl
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                break
    assert epochs_run < 200, "Early stopping did not terminate training"


def test_confusion_and_f1():
    cm = np.array([[5, 0, 0], [0, 3, 1], [0, 0, 6]])
    assert confusion_matrix(np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2]),
                            np.array([0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2]),
                            3).tolist() == cm.tolist()
    # class0 f1=1, class1: p=1 r=0.75 f1=6/7, class2: p=6/7 r=1 f1=12/13
    assert abs(macro_f1(cm) - (1.0 + 6.0 / 7.0 + 12.0 / 13.0) / 3.0) < 1e-6


def test_psi_no_drift_when_identical():
    ref = np.random.randn(100)
    psi = population_stability_index(ref, ref.copy())
    assert psi < 0.05, f"Identical distributions should have near-zero PSI, got {psi}"


def test_ks_identical_not_significant():
    ref = np.random.randn(100)
    stat, p, sig = kolmogorov_smirnov(ref, ref.copy())
    assert not sig
    assert stat < 0.1


def test_detect_drift_structure(tmp_path):
    ref_path = tmp_path / "ref.csv"
    cur_path = tmp_path / "cur.csv"
    ref_path.write_text("sepal_length,sepal_width,petal_length,petal_width,target\n" + "\n".join(
        f"{5+i*0.1},{3+i*0.05},{1+i*0.1},{0.2+i*0.02},{i%3}" for i in range(50)
    ))
    cur_path.write_text("sepal_length,sepal_width,petal_length,petal_width,target\n" + "\n".join(
        f"{5+i*0.1},{3+i*0.05},{1+i*0.1},{0.2+i*0.02},{i%3}" for i in range(50)
    ))

    report = detect_drift(
        reference_path=str(ref_path),
        current_path=str(cur_path),
        feature_columns=["sepal_length", "sepal_width", "petal_length", "petal_width"],
        psi_threshold=0.2,
        ks_alpha=0.05,
        buckets=10,
    )
    assert "overall_drift" in report
    assert "features" in report
    assert len(report["features"]) == 4
    assert report["overall_drift"] is False


def test_evaluate_runs_end_to_end(tmp_path):
    config = load_config("config.yaml")
    dataset = load_csv("data/sample.csv", config)
    train_ds, val_ds, test_ds = train_val_test_split(dataset, config)
    train_ds, val_ds, test_ds, _ = standardize(train_ds, val_ds, test_ds)

    model = MLP(layer_sizes=[4, 8, 3], learning_rate=0.1, l2_lambda=0.001)
    n_train = len(train_ds.X)
    for _ in range(10):
        perm = np.random.permutation(n_train)
        for start in range(0, n_train, 16):
            idx = perm[start : start + 16]
            probs, acts, pre = model.forward(train_ds.X[idx])
            grads = model.backward(train_ds.X[idx], train_ds.y[idx], acts, pre)
            model.update(grads)

    model_path = tmp_path / "model.npz"
    model.save(model_path)

    results = evaluate(model_path=str(model_path), data_path="data/sample.csv", config_path="config.yaml")
    assert 0.0 <= results["accuracy"] <= 1.0
    assert 0.0 <= results["f1_macro"] <= 1.0
    assert results["n_test_samples"] > 0
    assert len(results["confusion_matrix"]) == 3