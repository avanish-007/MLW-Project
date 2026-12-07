"""Model explainability utilities: global importance, local attribution, and PDP."""

from __future__ import annotations

import importlib
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

try:
    shap = importlib.import_module("shap")
    _HAS_SHAP = True
except ImportError:
    shap = None
    _HAS_SHAP = False


def get_global_feature_importance(
    model: Any,
    X_sample: pd.DataFrame,
    y_sample: Optional[pd.Series] = None,
    method: str = "auto",
    n_repeats: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute global feature importances using native attributes or permutation importance."""
    feature_names = list(X_sample.columns)

    if method == "auto":
        if hasattr(model, "feature_importances_"):
            scores = np.asarray(model.feature_importances_, dtype=float)
            used_method = "model_feature_importances"
        elif hasattr(model, "coef_"):
            scores = np.abs(np.asarray(model.coef_, dtype=float)).ravel()
            used_method = "linear_abs_coef"
        elif y_sample is not None:
            perm = permutation_importance(
                model,
                X_sample,
                y_sample,
                n_repeats=n_repeats,
                random_state=random_state,
                n_jobs=-1,
                scoring="neg_root_mean_squared_error",
            )
            scores = perm.importances_mean
            used_method = "permutation_importance"
        else:
            raise ValueError(
                "y_sample is required for permutation_importance when model lacks "
                "`feature_importances_` and `coef_`."
            )
    elif method == "permutation":
        if y_sample is None:
            raise ValueError("y_sample is required for permutation importance.")
        perm = permutation_importance(
            model,
            X_sample,
            y_sample,
            n_repeats=n_repeats,
            random_state=random_state,
            n_jobs=-1,
            scoring="neg_root_mean_squared_error",
        )
        scores = perm.importances_mean
        used_method = "permutation_importance"
    else:
        raise ValueError(f"Unsupported method: {method}")

    total = float(np.sum(np.abs(scores))) or 1.0
    df_imp = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": scores,
            "normalized_importance_pct": (np.abs(scores) / total) * 100.0,
            "method": used_method,
        }
    )
    return df_imp.sort_values("normalized_importance_pct", ascending=False).reset_index(drop=True)


def explain_prediction(
    model_bundle: dict[str, Any],
    X_raw_row: pd.DataFrame,
    top_k: int = 10,
) -> dict[str, Any]:
    """Explain a single prediction via SHAP (if available) or median-baseline ablation.

    For each feature i, baseline ablation measures:
        contribution_i = f(x) - f(x with feature i set to training median)
    providing an intuitive local attribution for Streamlit's Explainable AI page.
    """
    if len(X_raw_row) != 1:
        X_raw_row = X_raw_row.iloc[[0]].copy()

    model = model_bundle["model"]
    preprocessor = model_bundle["preprocessor"]
    feature_names: list[str] = model_bundle["feature_names"]
    medians: dict[str, float] = model_bundle.get("numeric_medians", {})

    X_aligned = X_raw_row.reindex(columns=feature_names)
    X_proc = preprocessor.transform(X_aligned)
    pred_value = float(np.clip(model.predict(X_proc)[0], 0.0, 2000.0))

    if _HAS_SHAP:
        try:
            explainer = shap.Explainer(model)
            sv = explainer(X_proc)
            vals = np.asarray(sv.values[0], dtype=float)
            base_val = float(np.asarray(sv.base_values).ravel()[0])
            method = "shap"
        except Exception:
            vals, base_val, method = _baseline_ablation_contributions(
                model, preprocessor, X_aligned, feature_names, medians, pred_value
            )
    else:
        vals, base_val, method = _baseline_ablation_contributions(
            model, preprocessor, X_aligned, feature_names, medians, pred_value
        )

    contrib_df = pd.DataFrame(
        {
            "feature": feature_names,
            "raw_value": [X_aligned.iloc[0][c] for c in feature_names],
            "contribution": np.round(vals, 4),
            "abs_contribution": np.abs(vals),
            "direction": ["Increases AQI" if v >= 0 else "Decreases AQI" for v in vals],
        }
    ).sort_values("abs_contribution", ascending=False)

    return {
        "predicted_aqi": round(pred_value, 2),
        "baseline_aqi": round(base_val, 2),
        "method": method,
        "top_contributions": contrib_df.head(top_k).reset_index(drop=True),
        "all_contributions": contrib_df.reset_index(drop=True),
    }


def _baseline_ablation_contributions(
    model: Any,
    preprocessor: Any,
    X_aligned: pd.DataFrame,
    feature_names: list[str],
    medians: dict[str, float],
    pred_value: float,
) -> tuple[np.ndarray, float, str]:
    """Compute local feature impact by perturbing each numeric feature to its median."""
    baseline_row = X_aligned.copy()
    for col, med in medians.items():
        if col in baseline_row.columns:
            baseline_row.loc[:, col] = med
    base_val = float(np.clip(model.predict(preprocessor.transform(baseline_row))[0], 0.0, 2000.0))

    perturbed_rows = []
    perturb_cols = []
    for col in feature_names:
        if col in medians:
            r = X_aligned.copy()
            r.loc[:, col] = medians[col]
            perturbed_rows.append(r)
            perturb_cols.append(col)

    contribs = np.zeros(len(feature_names), dtype=float)
    if perturbed_rows:
        batch = pd.concat(perturbed_rows, ignore_index=True)
        preds = np.clip(model.predict(preprocessor.transform(batch)), 0.0, 2000.0)
        col_to_idx = {c: i for i, c in enumerate(feature_names)}
        for col, p in zip(perturb_cols, preds):
            contribs[col_to_idx[col]] = pred_value - float(p)

    return contribs, base_val, "median_ablation"


def compute_partial_dependence(
    model: Any,
    X_proc: pd.DataFrame,
    feature: str,
    grid_points: int = 20,
    max_samples: int = 500,
) -> pd.DataFrame:
    """Compute 1D partial dependence curve for a preprocessed feature."""
    if feature not in X_proc.columns:
        raise KeyError(f"Feature '{feature}' not found in preprocessed DataFrame.")

    sample = X_proc.sample(n=min(len(X_proc), max_samples), random_state=42).copy()
    q_low, q_high = sample[feature].quantile([0.02, 0.98])
    grid = np.linspace(float(q_low), float(q_high), grid_points)

    avg_preds = []
    for val in grid:
        temp = sample.copy()
        temp[feature] = val
        avg_preds.append(float(np.mean(np.clip(model.predict(temp), 0.0, 2000.0))))

    return pd.DataFrame({"feature_value": grid, "mean_predicted_aqi": avg_preds})
