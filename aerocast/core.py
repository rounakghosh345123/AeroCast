"""Small, data-independent helpers shared by the AeroCast notebook and tests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol

import numpy as np
import pandas as pd


class PredictionModel(Protocol):
    def predict(self, features: pd.DataFrame) -> np.ndarray: ...


def is_target_or_future(name: str) -> bool:
    """Identify target/future columns that must not enter model features."""
    lowered = name.lower()
    return name.startswith("TARGET_") or "_t+" in lowered or "future" in lowered


def numeric_feature_columns(frame: pd.DataFrame, excluded_columns: Sequence[str]) -> list[str]:
    """Return numeric feature columns in frame order, excluding identifiers and targets."""
    excluded = set(excluded_columns)
    return [
        column
        for column in frame.columns
        if column not in excluded
        and not is_target_or_future(column)
        and pd.api.types.is_numeric_dtype(frame[column])
    ]


def check_feature_compatibility(
    expected_count: int,
    expected_names: Sequence[str] | None,
    available_features: Sequence[str],
    recipe_features: Sequence[str],
) -> dict[str, object]:
    """Describe whether stored or recipe-generated features satisfy a model."""
    available = set(available_features)
    if expected_names is not None:
        names = list(expected_names)
        absent = [name for name in names if name not in available]
        generated = len(names) - len(absent)
        count_match = expected_count == len(names) and not absent
        name_match = not absent
        order_match: bool | None = names == list(recipe_features)
        verified_by = "feature names" + (" + recipe order" if order_match else "")
        status = "PASS" if count_match and name_match else "FAIL"
        note = "" if status == "PASS" else (
            f"{len(absent)} expected feature(s) not producible, e.g. {absent[:3]}"
        )
    else:
        generated = len(recipe_features)
        count_match = expected_count == generated
        name_match = None
        order_match = None
        verified_by = "feature COUNT only (model stores no names)"
        status = "PASS" if count_match else "FAIL"
        note = "" if count_match else (
            f"model expects {expected_count} inputs, training-recipe table has {generated}"
        )

    return {
        "expected_features": expected_count,
        "generated_features": generated,
        "feature_count_match": count_match,
        "feature_name_match": name_match,
        "recipe_order_match": order_match,
        "verified_by": verified_by,
        "status": status,
        "note": note,
    }


def predict_concentration(model: PredictionModel, features: pd.DataFrame) -> np.ndarray:
    """Predict concentrations, rejecting malformed output and clipping negatives to zero."""
    values = np.asarray(model.predict(features), dtype="float64")
    if values.ndim != 1 or len(values) != len(features):
        raise ValueError("Model predictions must be a one-dimensional value per feature row.")
    if not np.isfinite(values).all():
        raise ValueError("Model returned a non-finite concentration prediction.")
    return np.clip(values, 0.0, None)


def generate_forecasts(
    origin_features: pd.DataFrame,
    origin_time: object,
    station_id: object,
    station_name: object,
    models: Mapping[str, PredictionModel],
    feature_columns: Mapping[str, Sequence[str]],
    pollutant_labels: Mapping[str, str],
    pollutant_units: Mapping[str, str],
    horizons: Sequence[int],
) -> pd.DataFrame:
    """Generate independent pollutant/horizon forecasts from one common origin row."""
    if len(origin_features) != 1:
        raise ValueError("Forecast generation requires exactly one origin feature row.")

    rows = []
    for key, label in pollutant_labels.items():
        for horizon in horizons:
            model_name = f"{key}_{horizon}h"
            if model_name not in models:
                raise KeyError(f"Missing model: {model_name}")
            if model_name not in feature_columns:
                raise KeyError(f"Missing feature list for model: {model_name}")

            names = list(feature_columns[model_name])
            missing = [name for name in names if name not in origin_features.columns]
            if missing:
                raise ValueError(f"{model_name} is missing origin features: {missing[:3]}")

            prediction = predict_concentration(models[model_name], origin_features[names])[0]
            rows.append(
                {
                    "Station_ID": station_id,
                    "Station_Name": station_name,
                    "Pollutant": label,
                    "Horizon": horizon,
                    "Forecast_Origin": origin_time,
                    "Forecast_Time": origin_time + pd.Timedelta(hours=horizon),
                    "Predicted_Concentration": float(prediction),
                    "Unit": pollutant_units[key],
                }
            )
    return pd.DataFrame(rows)


def regression_metrics(
    actual: Sequence[float] | np.ndarray,
    predicted: Sequence[float] | np.ndarray,
    persistence: Sequence[float] | np.ndarray | None = None,
) -> dict[str, float | int | None]:
    """Calculate regression metrics over finite pairs and optional persistence values."""
    y = np.asarray(actual, dtype="float64").reshape(-1)
    pred = np.asarray(predicted, dtype="float64").reshape(-1)
    if y.shape != pred.shape:
        raise ValueError("Actual and predicted values must have the same shape.")

    valid = np.isfinite(y) & np.isfinite(pred)
    baseline = None
    if persistence is not None:
        baseline = np.asarray(persistence, dtype="float64").reshape(-1)
        if baseline.shape != y.shape:
            raise ValueError("Persistence and actual values must have the same shape.")
        valid &= np.isfinite(baseline)
    if not valid.any():
        if persistence is None:
            raise ValueError("At least one finite actual/predicted pair is required.")
        raise ValueError("At least one finite actual/predicted/persistence triple is required.")

    y_valid, pred_valid = y[valid], pred[valid]
    errors = y_valid - pred_valid
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(np.square(errors))))
    residual_sum = float(np.sum(np.square(errors)))
    total_sum = float(np.sum(np.square(y_valid - np.mean(y_valid))))
    r2 = (
        float(1.0 if residual_sum == 0 else 0.0)
        if total_sum == 0
        else float(1.0 - residual_sum / total_sum)
    )

    result: dict[str, float | int | None] = {
        "n_eval": int(valid.sum()),
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "persistence_MAE": None,
        "MAE_gain_vs_persistence_%": None,
    }
    if baseline is not None:
        baseline_mae = float(np.mean(np.abs(y_valid - baseline[valid])))
        result["persistence_MAE"] = baseline_mae
        if baseline_mae != 0:
            result["MAE_gain_vs_persistence_%"] = float((1.0 - mae / baseline_mae) * 100.0)
    return result
