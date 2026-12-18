"""Data loading and validation for the MLOps platform."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import yaml


@dataclass
class Dataset:
    """Container for features and targets."""

    X: np.ndarray
    y: np.ndarray
    feature_names: list[str]
    target_names: list[str]


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_csv(path: str | Path, config: dict) -> Dataset:
    """Load a CSV file into a validated Dataset.

    Validates that all configured feature columns and the target column are
    present and that there are no missing values in the training columns.
    """
    df = pd.read_csv(path)

    data_cfg = config["data"]
    feature_cols = data_cfg["feature_columns"]
    target_col = data_cfg["target_column"]

    missing = [c for c in feature_cols + [target_col] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {path}: {missing}")

    subset = df[feature_cols + [target_col]].dropna()
    if len(subset) != len(df):
        dropped = len(df) - len(subset)
        raise ValueError(f"{path}: dropped {dropped} rows with missing values")

    X = subset[feature_cols].to_numpy(dtype=np.float64)
    y = subset[target_col].to_numpy(dtype=np.int64)

    target_names = sorted(df[target_col].dropna().unique().tolist())

    return Dataset(
        X=X,
        y=y,
        feature_names=list(feature_cols),
        target_names=[str(t) for t in target_names],
    )


def train_val_test_split(
    dataset: Dataset, config: dict
) -> Tuple[Dataset, Dataset, Dataset]:
    """Split a dataset into train / validation / test sets deterministically."""

    seed = int(config.get("seed", 42))
    rng = np.random.default_rng(seed)

    n = len(dataset.X)
    perm = rng.permutation(n)

    data_cfg = config["data"]
    test_size = float(data_cfg.get("test_size", 0.2))
    val_size = float(data_cfg.get("val_size", 0.1))

    n_test = int(n * test_size)
    n_val = int(n * val_size)

    test_idx = perm[:n_test]
    val_idx = perm[n_test : n_test + n_val]
    train_idx = perm[n_test + n_val :]

    def subset(idxs: np.ndarray) -> Dataset:
        return Dataset(
            X=dataset.X[idxs],
            y=dataset.y[idxs],
            feature_names=list(dataset.feature_names),
            target_names=list(dataset.target_names),
        )

    return subset(train_idx), subset(val_idx), subset(test_idx)


def standardize(train: Dataset, val: Dataset, test: Dataset) -> Tuple[Dataset, Dataset, Dataset, dict]:
    """Standardize features using train-set mean/std; return stats for reproducibility."""

    mean = train.X.mean(axis=0)
    std = train.X.std(axis=0)
    std = np.where(std == 0, 1.0, std)

    def transform(ds: Dataset) -> Dataset:
        return Dataset(
            X=(ds.X - mean) / std,
            y=ds.y,
            feature_names=list(ds.feature_names),
            target_names=list(ds.target_names),
        )

    stats = {"mean": mean.tolist(), "std": std.tolist()}
    return transform(train), transform(val), transform(test), stats