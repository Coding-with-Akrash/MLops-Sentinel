"""Drift detection: Population Stability Index (PSI) and Kolmogorov-Smirnov test.

Compares a reference distribution against a current distribution per feature to
detect data/model drift. Produces a JSON report used by the retraining trigger.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def _expected_actual_percentages(
    reference: np.ndarray, current: np.ndarray, buckets: int = 10
) -> tuple[np.ndarray, np.ndarray]:
    """Compute bucket percentages for reference and current using reference breakpoints."""
    breakpoints = np.linspace(0, 100, buckets + 1)
    ref_percents = np.percentile(reference, breakpoints)
    ref_percents[0] = -np.inf
    ref_percents[-1] = np.inf

    ref_counts = np.histogram(reference, bins=ref_percents)[0]
    cur_counts = np.histogram(current, bins=ref_percents)[0]

    ref_pct = ref_counts / len(reference)
    cur_pct = cur_counts / len(current)

    # Avoid log(0)
    ref_pct = np.where(ref_pct == 0, 0.0001, ref_pct)
    cur_pct = np.where(cur_pct == 0, 0.0001, cur_pct)
    return ref_pct, cur_pct


def population_stability_index(reference: np.ndarray, current: np.ndarray, buckets: int = 10) -> float:
    """PSI per feature averaged. PSI > 0.2 indicates significant drift."""
    ref_pct, cur_pct = _expected_actual_percentages(reference, current, buckets)
    psi_values = (cur_pct - ref_pct) * np.log(cur_pct / ref_pct)
    return float(np.sum(psi_values))


def kolmogorov_smirnov(reference: np.ndarray, current: np.ndarray, alpha: float = 0.05) -> tuple[float, float, bool]:
    """Two-sample KS test. Returns (statistic, p_value, significant)."""
    statistic, p_value = ks_2samp(reference, current)
    significant = bool(p_value < alpha)
    return float(statistic), float(p_value), significant


def detect_drift(
    reference_path: str,
    current_path: str,
    feature_columns: list[str],
    psi_threshold: float = 0.2,
    ks_alpha: float = 0.05,
    buckets: int = 10,
) -> dict:
    ref_df = pd.read_csv(reference_path)
    cur_df = pd.read_csv(current_path)

    missing_ref = [c for c in feature_columns if c not in ref_df.columns]
    missing_cur = [c for c in feature_columns if c not in cur_df.columns]
    if missing_ref or missing_cur:
        raise ValueError(f"Missing columns — reference: {missing_ref}, current: {missing_cur}")

    feature_reports = []
    overall_drift = False

    for col in feature_columns:
        ref_col = ref_df[col].dropna().to_numpy(dtype=np.float64)
        cur_col = cur_df[col].dropna().to_numpy(dtype=np.float64)

        psi = population_stability_index(ref_col, cur_col, buckets)
        ks_stat, ks_p, ks_sig = kolmogorov_smirnov(ref_col, cur_col, ks_alpha)
        drift = bool(psi > psi_threshold or ks_sig)
        overall_drift = overall_drift or drift

        feature_reports.append(
            {
                "feature": col,
                "psi": round(psi, 4),
                "psi_threshold": psi_threshold,
                "psi_drift": bool(psi > psi_threshold),
                "ks_statistic": round(ks_stat, 4),
                "ks_p_value": round(ks_p, 6),
                "ks_significant": ks_sig,
                "drift": drift,
            }
        )

    report = {
        "reference_path": reference_path,
        "current_path": current_path,
        "psi_threshold": psi_threshold,
        "ks_alpha": ks_alpha,
        "overall_drift": overall_drift,
        "drifted_features": [f["feature"] for f in feature_reports if f["drift"]],
        "features": feature_reports,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect data drift between reference and current datasets")
    parser.add_argument("--reference", required=True, help="Reference dataset CSV")
    parser.add_argument("--current", required=True, help="Current dataset CSV")
    parser.add_argument("--features", nargs="+", required=True, help="Feature columns to monitor")
    parser.add_argument("--psi-threshold", type=float, default=0.2)
    parser.add_argument("--ks-alpha", type=float, default=0.05)
    parser.add_argument("--buckets", type=int, default=10)
    parser.add_argument("--out", default="reports/drift.json")
    args = parser.parse_args()

    import yaml

    with open("config.yaml", "r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    features = args.features or config["data"]["feature_columns"]

    report = detect_drift(
        reference_path=args.reference,
        current_path=args.current,
        feature_columns=features,
        psi_threshold=args.psi_threshold,
        ks_alpha=args.ks_alpha,
        buckets=args.buckets,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print(f"Overall drift: {report['overall_drift']}")
    print(f"Drifted features: {report['drifted_features']}")
    print(f"Report saved to {out_path}")


if __name__ == "__main__":
    main()