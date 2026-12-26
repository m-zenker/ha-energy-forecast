"""Local review 06 (training): sensors without data, and leftovers of the previous model."""

from __future__ import annotations

import numpy as np
import pandas as pd
from energy_forecast import clustering
from energy_forecast import model as model_mod
from energy_forecast.model import EnergyForecastModel

N = 600


def _frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(0)
    ts = pd.date_range("2024-01-01", periods=N, freq="1h")
    energy = pd.DataFrame({"timestamp": ts, "gross_kwh": rng.uniform(0.5, 5.0, size=N)})
    weather = pd.DataFrame(
        {
            "timestamp": ts,
            "temp_c": rng.uniform(-5, 25, size=N),
            "precipitation_mm": 0.0,
            "sunshine_min": 30.0,
            "wind_kmh": 10.0,
            "cloud_cover_pct": 50.0,
            "direct_radiation_wm2": 100.0,
        }
    )
    return energy, weather


def _forecast(weather: pd.DataFrame) -> pd.DataFrame:
    future = weather.head(48).copy()
    future["timestamp"] = pd.date_range(pd.Timestamp.now().floor("1h"), periods=48, freq="1h")
    return future


def test_sub_meter_without_history_does_not_stop_training(tmp_path):
    energy, weather = _frames()
    empty = pd.DataFrame({"timestamp": pd.Series(dtype="datetime64[ns]"), "kwh": pd.Series(dtype=float)})
    m = EnergyForecastModel(tmp_path)
    m.train(energy, weather, None, sub_sensors_dict={"dryer": empty}, weight_halflife_days=0)
    assert m.model is not None
    assert not [c for c in m.feature_cols if c.startswith("dryer_")]
    assert len(m.predict(_forecast(weather), None)) == 48


def test_buffer_sensor_without_a_matching_hour_is_left_out(tmp_path):
    energy, weather = _frames()
    after = energy["timestamp"].max() + pd.Timedelta(hours=1)
    buffer = pd.DataFrame({"timestamp": [after], "heating_buffer_temp": [45.0]})
    m = EnergyForecastModel(tmp_path)
    m.train(energy, weather, None, heating_buffer_temp_df=buffer, weight_halflife_days=0)
    assert m.model is not None
    assert "heating_buffer_temp" not in m.feature_cols


def test_failed_quantile_training_does_not_bring_back_old_bands(tmp_path, monkeypatch):
    energy, weather = _frames()
    m = EnergyForecastModel(tmp_path)
    m.train(energy, weather, None, weight_halflife_days=0)
    assert m.predict_intervals(_forecast(weather), None) is not None

    def broken(*a, **k):
        raise ValueError("quantile fit failed")

    monkeypatch.setattr(model_mod, "_build_quantile_model", broken)
    m.train(energy, weather, None, weight_halflife_days=0)
    restarted = EnergyForecastModel(tmp_path)
    assert restarted.model is not None
    assert restarted.predict_intervals(_forecast(weather), None) is None


def test_failed_clustering_drops_the_previous_regime_model(tmp_path, monkeypatch):
    energy, weather = _frames()
    m = EnergyForecastModel(tmp_path)
    m.train(energy, weather, None, enable_regimes=True, regime_count=2, weight_halflife_days=0)
    assert m._regime_model is not None

    monkeypatch.setattr(clustering.DailyProfileClusterer, "fit", lambda self, *a, **k: None)
    m.train(energy, weather, None, enable_regimes=True, regime_count=2, weight_halflife_days=0)
    for served in (m, EnergyForecastModel(tmp_path)):
        assert len(served.predict(_forecast(weather), None)) == 48
        assert served.regime_serve_error is None
