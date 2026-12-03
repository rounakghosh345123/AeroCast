import numpy as np
import pandas as pd
import pytest

from aerocast import (
    check_feature_compatibility,
    generate_forecasts,
    numeric_feature_columns,
    predict_concentration,
    regression_metrics,
)


class FixedModel:
    def __init__(self, value):
        self.value = value
        self.seen = None

    def predict(self, features):
        self.seen = features.copy()
        return np.full(len(features), self.value)


def test_numeric_features_exclude_identifiers_and_future_targets():
    frame = pd.DataFrame(
        {
            "station": ["a"],
            "PM2.5": [3.0],
            "TARGET_PM25": [4.0],
            "PM25_t+1": [5.0],
            "future_weather": [6.0],
            "category": ["clear"],
        }
    )

    assert numeric_feature_columns(frame, ["station"]) == ["PM2.5"]


def test_feature_compatibility_checks_missing_names_count_and_order():
    result = check_feature_compatibility(
        expected_count=2,
        expected_names=["b", "missing"],
        available_features=["a", "b"],
        recipe_features=["a", "b"],
    )

    assert result["status"] == "FAIL"
    assert result["generated_features"] == 1
    assert result["note"].startswith("1 expected feature")
    assert result["recipe_order_match"] is False


def test_feature_compatibility_falls_back_to_count_when_names_are_absent():
    result = check_feature_compatibility(2, None, [], ["a", "b"])

    assert result["status"] == "PASS"
    assert result["feature_name_match"] is None
    assert result["recipe_order_match"] is None


def test_generate_forecasts_uses_same_origin_and_clips_negative_predictions():
    origin = pd.Timestamp("2025-12-31T23:00:00Z")
    model = FixedModel(-2.0)
    features = pd.DataFrame({"weather": [7.0]})
    result = generate_forecasts(
        origin_features=features,
        origin_time=origin,
        station_id="station-1",
        station_name="Station One",
        models={"PM25_1h": model},
        feature_columns={"PM25_1h": ["weather"]},
        pollutant_labels={"PM25": "PM2.5"},
        pollutant_units={"PM25": "µg/m³"},
        horizons=[1],
    )

    assert len(result) == 1
    assert result.iloc[0]["Predicted_Concentration"] == 0.0
    assert result.iloc[0]["Forecast_Time"] == origin + pd.Timedelta(hours=1)
    pd.testing.assert_frame_equal(model.seen, features)


def test_generate_forecasts_rejects_missing_models_and_multiple_origin_rows():
    arguments = {
        "origin_time": pd.Timestamp("2025-01-01T00:00:00Z"),
        "station_id": "station-1",
        "station_name": None,
        "models": {},
        "feature_columns": {},
        "pollutant_labels": {"PM25": "PM2.5"},
        "pollutant_units": {"PM25": "µg/m³"},
        "horizons": [1],
    }
    with pytest.raises(KeyError, match="Missing model"):
        generate_forecasts(pd.DataFrame({"x": [1]}), **arguments)
    with pytest.raises(ValueError, match="exactly one"):
        generate_forecasts(pd.DataFrame({"x": [1, 2]}), **arguments)


def test_generate_forecasts_rejects_missing_origin_features():
    with pytest.raises(ValueError, match="missing origin features"):
        generate_forecasts(
            origin_features=pd.DataFrame({"weather": [7.0]}),
            origin_time=pd.Timestamp("2025-01-01T00:00:00Z"),
            station_id="station-1",
            station_name=None,
            models={"PM25_1h": FixedModel(1.0)},
            feature_columns={"PM25_1h": ["temperature"]},
            pollutant_labels={"PM25": "PM2.5"},
            pollutant_units={"PM25": "µg/m³"},
            horizons=[1],
        )


def test_predict_concentration_rejects_non_finite_model_output():
    with pytest.raises(ValueError, match="non-finite"):
        predict_concentration(FixedModel(np.nan), pd.DataFrame({"x": [1]}))


def test_regression_metrics_ignore_non_finite_pairs_and_report_baseline():
    result = regression_metrics(
        actual=[1.0, 3.0, np.nan],
        predicted=[2.0, 2.0, 5.0],
        persistence=[1.0, 1.0, 4.0],
    )

    assert result == {
        "n_eval": 2,
        "MAE": 1.0,
        "RMSE": 1.0,
        "R2": 0.0,
        "persistence_MAE": 1.0,
        "MAE_gain_vs_persistence_%": 0.0,
    }


def test_persistence_metrics_use_same_finite_rows_as_forecast_metrics():
    result = regression_metrics(
        actual=[1.0, 2.0, 3.0, 4.0],
        predicted=[1.0, np.nan, 3.0, 13.0],
        persistence=[np.nan, 2.0, 1.0, 4.0],
    )

    assert result["n_eval"] == 2
    assert result["MAE"] == pytest.approx(4.5)
    assert result["persistence_MAE"] == pytest.approx(1.0)
    assert result["MAE_gain_vs_persistence_%"] == pytest.approx(-350.0)


def test_regression_metrics_handles_empty_and_zero_baseline_cases():
    with pytest.raises(ValueError, match="finite"):
        regression_metrics([np.nan], [1.0])

    result = regression_metrics([2.0, 2.0], [2.0, 3.0], persistence=[2.0, 2.0])
    assert result["R2"] == 0.0
    assert result["persistence_MAE"] == 0.0
    assert result["MAE_gain_vs_persistence_%"] is None


def test_regression_metrics_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="same shape"):
        regression_metrics([1.0], [1.0, 2.0])
