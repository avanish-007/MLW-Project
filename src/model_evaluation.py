"""Evaluation metrics for AQI regression and derived CPCB bucket classification."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

if __package__ in (None, ""):
    _PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

from src.data_loader import CPCB_BUCKET_ORDER
from src.preprocessing import assign_aqi_bucket


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Compute MAE, MSE, RMSE, R2, and safe MAPE for regression evaluation."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)

    mae = float(mean_absolute_error(yt, yp))
    mse = float(mean_squared_error(yt, yp))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(yt, yp))

    nonzero = np.abs(yt) > 1e-6
    mape = float(np.mean(np.abs((yt[nonzero] - yp[nonzero]) / yt[nonzero])) * 100.0) if np.any(nonzero) else 0.0

    return {
        "MAE": round(mae, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
        "MAPE_pct": round(mape, 2),
    }


def compute_bucket_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, Any]:
    """Evaluate how accurately continuous AQI predictions recover CPCB AQI_Buckets."""
    true_buckets = assign_aqi_bucket(np.asarray(y_true, dtype=float))
    pred_buckets = assign_aqi_bucket(np.asarray(y_pred, dtype=float))

    acc = float(accuracy_score(true_buckets, pred_buckets))
    prec = float(precision_score(true_buckets, pred_buckets, average="weighted", zero_division=0))
    rec = float(recall_score(true_buckets, pred_buckets, average="weighted", zero_division=0))
    f1 = float(f1_score(true_buckets, pred_buckets, average="weighted", zero_division=0))

    cm = confusion_matrix(true_buckets, pred_buckets, labels=CPCB_BUCKET_ORDER)
    return {
        "Accuracy": round(acc, 4),
        "Weighted_Precision": round(prec, 4),
        "Weighted_Recall": round(rec, 4),
        "Weighted_F1": round(f1, 4),
        "labels": CPCB_BUCKET_ORDER,
        "confusion_matrix": cm.tolist(),
    }


def residual_analysis(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Summarize residual distribution and empirical quantiles for uncertainty bands."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    res = yt - yp
    return {
        "mean_residual": round(float(np.mean(res)), 4),
        "std_residual": round(float(np.std(res)), 4),
        "p05_residual": round(float(np.quantile(res, 0.05)), 4),
        "p95_residual": round(float(np.quantile(res, 0.95)), 4),
        "max_abs_error": round(float(np.max(np.abs(res))), 4),
    }


def evaluate_per_entity(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    entities: pd.Series | np.ndarray,
) -> pd.DataFrame:
    """Break down MAE, RMSE, and R2 per city or monitoring station."""
    df_eval = pd.DataFrame(
        {
            "entity": np.asarray(entities),
            "y_true": np.asarray(y_true, dtype=float),
            "y_pred": np.asarray(y_pred, dtype=float),
        }
    )
    rows = []
    for ent, grp in df_eval.groupby("entity"):
        if len(grp) < 2:
            continue
        metrics = compute_regression_metrics(grp["y_true"], grp["y_pred"])
        rows.append({"entity": ent, "n_samples": int(len(grp)), **metrics})
    return pd.DataFrame(rows).sort_values("RMSE", ascending=True).reset_index(drop=True)


def compare_models(model_results: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Convert a {model_name: metrics_dict} mapping into a ranked comparison table."""
    rows = []
    for name, metrics in model_results.items():
        rows.append({"Model": name, **metrics})
    df = pd.DataFrame(rows)
    if "RMSE" in df.columns:
        df = df.sort_values("RMSE", ascending=True).reset_index(drop=True)
    return df
