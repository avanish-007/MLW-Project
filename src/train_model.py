"""Model training, chronological validation, hyperparameter tuning, and serialization."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.tree import DecisionTreeRegressor

if __package__ in (None, ""):
    _PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

from src.data_loader import Granularity, Scope, get_entity_col, load_air_quality
from src.feature_engineering import build_forecasting_dataset
from src.model_evaluation import (
    compare_models,
    compute_bucket_classification_metrics,
    compute_regression_metrics,
    evaluate_per_entity,
    residual_analysis,
)
from src.preprocessing import AirQualityPreprocessor, clean_air_quality_data

try:
    from xgboost import XGBRegressor
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False

try:
    from lightgbm import LGBMRegressor
    _HAS_LGBM = True
except ImportError:
    _HAS_LGBM = False


DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def _split_engineered_chronologically(
    X: pd.DataFrame,
    y: pd.Series,
    meta: pd.DataFrame,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Split engineered (X, y, meta) strictly by `Timestamp` without data leakage."""
    order = np.argsort(pd.to_datetime(meta["Timestamp"]).values)
    X_ord = X.iloc[order].reset_index(drop=True)
    y_ord = y.iloc[order].reset_index(drop=True)
    meta_ord = meta.iloc[order].reset_index(drop=True)

    unique_ts = np.sort(meta_ord["Timestamp"].unique())
    n_ts = len(unique_ts)
    val_cutoff = unique_ts[max(1, int(n_ts * (1.0 - val_ratio - test_ratio)))]
    test_cutoff = unique_ts[max(2, int(n_ts * (1.0 - test_ratio)))]

    ts = meta_ord["Timestamp"]
    tr_mask = ts < val_cutoff
    va_mask = (ts >= val_cutoff) & (ts < test_cutoff)
    te_mask = ts >= test_cutoff

    train = {"X": X_ord[tr_mask], "y": y_ord[tr_mask], "meta": meta_ord[tr_mask]}
    val = {"X": X_ord[va_mask], "y": y_ord[va_mask], "meta": meta_ord[va_mask]}
    test = {"X": X_ord[te_mask], "y": y_ord[te_mask], "meta": meta_ord[te_mask]}
    return train, val, test


def get_candidate_models(random_state: int = 42) -> dict[str, Any]:
    """Return baseline and advanced classical/tree-based regressors."""
    models: dict[str, Any] = {
        "Ridge_Baseline": Ridge(alpha=10.0),
        "DecisionTree_Baseline": DecisionTreeRegressor(
            max_depth=8, min_samples_leaf=20, random_state=random_state
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=120,
            max_depth=14,
            min_samples_leaf=8,
            n_jobs=-1,
            random_state=random_state,
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=250,
            learning_rate=0.06,
            max_leaf_nodes=45,
            min_samples_leaf=25,
            random_state=random_state,
        ),
    }
    if _HAS_XGB:
        models["XGBoost"] = XGBRegressor(
            n_estimators=250,
            learning_rate=0.06,
            max_depth=6,
            subsample=0.85,
            colsample_bytree=0.85,
            n_jobs=-1,
            random_state=random_state,
        )
    if _HAS_LGBM:
        models["LightGBM"] = LGBMRegressor(
            n_estimators=250,
            learning_rate=0.06,
            num_leaves=45,
            subsample=0.85,
            colsample_bytree=0.85,
            n_jobs=-1,
            random_state=random_state,
            verbose=-1,
        )
    return models


def _tune_model(
    model_name: str,
    base_estimator: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int = 10,
    cv_splits: int = 3,
    random_state: int = 42,
) -> tuple[Any, dict[str, Any]]:
    """Run RandomizedSearchCV with TimeSeriesSplit for systematic hyperparameter tuning."""
    param_spaces: dict[str, dict[str, list[Any]]] = {
        "HistGradientBoosting": {
            "max_iter": [150, 250, 400],
            "learning_rate": [0.03, 0.06, 0.1],
            "max_leaf_nodes": [31, 45, 63],
            "min_samples_leaf": [15, 25, 50],
            "l2_regularization": [0.0, 0.1, 1.0],
        },
        "RandomForest": {
            "n_estimators": [100, 180],
            "max_depth": [10, 14, 18],
            "min_samples_leaf": [5, 10, 20],
        },
        "XGBoost": {
            "n_estimators": [200, 350],
            "learning_rate": [0.03, 0.06, 0.1],
            "max_depth": [4, 6, 8],
            "subsample": [0.8, 0.9],
        },
        "LightGBM": {
            "n_estimators": [200, 350],
            "learning_rate": [0.03, 0.06, 0.1],
            "num_leaves": [31, 45, 63],
        },
        "Ridge_Baseline": {
            "alpha": [0.1, 1.0, 10.0, 50.0, 100.0],
        },
    }
    grid = param_spaces.get(model_name)
    if not grid:
        base_estimator.fit(X_train, y_train)
        return base_estimator, {}

    tscv = TimeSeriesSplit(n_splits=cv_splits)
    search = RandomizedSearchCV(
        estimator=base_estimator,
        param_distributions=grid,
        n_iter=min(n_iter, int(np.prod([len(v) for v in grid.values()]))),
        scoring="neg_root_mean_squared_error",
        cv=tscv,
        n_jobs=-1,
        random_state=random_state,
        refit=True,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, dict(search.best_params_)


def train_and_evaluate_pipeline(
    granularity: Granularity = "daily",
    scope: Scope = "city",
    horizon: int = 1,
    data_dir: Optional[str | Path] = None,
    models_dir: Optional[str | Path] = None,
    tune_best: bool = True,
    max_rows: Optional[int] = None,
    cities: Optional[list[str]] = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Execute the end-to-end training pipeline and save model + metadata artifacts."""
    raw_df = load_air_quality(
        granularity=granularity,
        scope=scope,
        data_dir=data_dir,
        cities=cities,
        nrows=max_rows,
    )
    entity_col = get_entity_col(raw_df, prefer_station=(scope == "station"))
    cleaned_df, clean_report = clean_air_quality_data(raw_df, entity_col=entity_col)

    X, y, meta = build_forecasting_dataset(
        cleaned_df,
        horizon=horizon,
        granularity=granularity,
        entity_col=entity_col,
    )

    train, val, test = _split_engineered_chronologically(X, y, meta)

    preprocessor = AirQualityPreprocessor(scaler_type="robust")
    X_train_p = preprocessor.fit_transform(train["X"])
    X_val_p = preprocessor.transform(val["X"])
    X_test_p = preprocessor.transform(test["X"])

    # Naive Persistence benchmark: predict AQI(t + horizon) = AQI_current(t)
    val_results: dict[str, dict[str, float]] = {}
    test_results: dict[str, dict[str, float]] = {}

    if "AQI_current" in val["X"].columns:
        val_results["Persistence_Baseline"] = compute_regression_metrics(
            val["y"], val["X"]["AQI_current"]
        )
        test_results["Persistence_Baseline"] = compute_regression_metrics(
            test["y"], test["X"]["AQI_current"]
        )

    candidates = get_candidate_models(random_state=random_state)
    fitted_models: dict[str, Any] = {}

    for name, est in candidates.items():
        if tune_best and name in ("Ridge_Baseline", "RandomForest", "HistGradientBoosting", "XGBoost", "LightGBM"):
            tuned_est, best_params = _tune_model(
                name,
                est,
                X_train_p,
                train["y"],
                n_iter=8,
                cv_splits=3,
                random_state=random_state,
            )
            fitted_models[name] = (tuned_est, best_params)
            val_pred = np.clip(tuned_est.predict(X_val_p), 0.0, None)
            test_pred = np.clip(tuned_est.predict(X_test_p), 0.0, None)
        else:
            est.fit(X_train_p, train["y"])
            fitted_models[name] = (est, {})
            val_pred = np.clip(est.predict(X_val_p), 0.0, None)
            test_pred = np.clip(est.predict(X_test_p), 0.0, None)

        val_results[name] = compute_regression_metrics(val["y"], val_pred)
        test_results[name] = compute_regression_metrics(test["y"], test_pred)

    val_table = compare_models(val_results)
    # Select best trainable model strictly by validation RMSE (no test leakage)
    trainable_val = val_table[val_table["Model"] != "Persistence_Baseline"]
    best_model_name = str(trainable_val.iloc[0]["Model"])
    best_model, tuned_params = fitted_models[best_model_name]

    # Refit winning estimator with its chosen hyperparameters on train+val for deployment
    X_tv = pd.concat([X_train_p, X_val_p], axis=0)
    y_tv = pd.concat([train["y"], val["y"]], axis=0)
    deploy_model = get_candidate_models(random_state=random_state)[best_model_name]
    if tuned_params:
        deploy_model.set_params(**tuned_params)
    deploy_model.fit(X_tv, y_tv)
    best_model = deploy_model
    best_final_pred = np.clip(best_model.predict(X_test_p), 0.0, None)
    test_results[f"{best_model_name}_FinalRefit"] = compute_regression_metrics(
        test["y"], best_final_pred
    )

    test_table = compare_models(test_results)
    final_reg_metrics = compute_regression_metrics(test["y"], best_final_pred)
    final_cls_metrics = compute_bucket_classification_metrics(test["y"], best_final_pred)
    final_residuals = residual_analysis(test["y"], best_final_pred)
    per_entity_test = evaluate_per_entity(
        test["y"], best_final_pred, test["meta"][entity_col]
    )

    out_dir = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    feature_medians = train["X"].median(numeric_only=True).to_dict()

    model_bundle = {
        "model": best_model,
        "model_name": f"{best_model_name}{'_Tuned' if tune_best else ''}",
        "preprocessor": preprocessor,
        "feature_names": list(X.columns),
        "numeric_medians": {k: float(v) for k, v in feature_medians.items()},
        "granularity": granularity,
        "scope": scope,
        "entity_col": entity_col,
        "horizon": horizon,
        "residual_stats": final_residuals,
    }
    model_path = out_dir / "best_model.pkl"
    joblib.dump(model_bundle, model_path)

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "granularity": granularity,
        "scope": scope,
        "entity_col": entity_col,
        "horizon": horizon,
        "best_model_name": model_bundle["model_name"],
        "tuned_hyperparameters": tuned_params,
        "cleaning_report": clean_report,
        "split_sizes": {
            "train_rows": int(len(train["X"])),
            "val_rows": int(len(val["X"])),
            "test_rows": int(len(test["X"])),
            "train_range": [str(train["meta"]["Timestamp"].min()), str(train["meta"]["Timestamp"].max())],
            "val_range": [str(val["meta"]["Timestamp"].min()), str(val["meta"]["Timestamp"].max())],
            "test_range": [str(test["meta"]["Timestamp"].min()), str(test["meta"]["Timestamp"].max())],
        },
        "num_features": int(len(X.columns)),
        "feature_names": list(X.columns),
        "validation_comparison": val_table.to_dict(orient="records"),
        "test_comparison": test_table.to_dict(orient="records"),
        "best_model_test_regression": final_reg_metrics,
        "best_model_test_classification": final_cls_metrics,
        "best_model_residuals": final_residuals,
        "per_city_test_metrics": per_entity_test.to_dict(orient="records"),
    }
    meta_path = out_dir / "model_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    results_dir = Path(__file__).resolve().parent.parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    test_table.to_csv(results_dir / "next_day_model_comparison.csv", index=False)
    per_entity_test.to_csv(results_dir / "next_day_per_city_metrics.csv", index=False)

    return {
        "model_path": str(model_path),
        "metadata_path": str(meta_path),
        "metadata": metadata,
        "val_comparison": val_table,
        "test_comparison": test_table,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AeroSense-AI forecasting models.")
    parser.add_argument("--granularity", choices=["daily", "hourly"], default="daily")
    parser.add_argument("--scope", choices=["city", "station"], default="city")
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--models-dir", type=str, default=None)
    parser.add_argument("--no-tune", action="store_true")
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()

    res = train_and_evaluate_pipeline(
        granularity=args.granularity,
        scope=args.scope,
        horizon=args.horizon,
        data_dir=args.data_dir,
        models_dir=args.models_dir,
        tune_best=not args.no_tune,
        max_rows=args.max_rows,
    )
    print("Saved model:", res["model_path"])
    print("Saved metadata:", res["metadata_path"])
    print("\nTest Set Comparison:")
    print(res["test_comparison"].to_string(index=False))


if __name__ == "__main__":
    main()
