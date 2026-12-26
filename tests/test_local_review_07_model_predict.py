"""Local review 07 (prediction): sensor or weather outages at forecast time."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from energy_forecast.model import EnergyForecastModel

N = 600
TS = pd.date_range("2024-01-01", periods=N, freq="1h")


def _train(tmp_path, **kwargs) -> tuple[EnergyForecastModel, pd.DataFrame]:
    rng = np.random.default_rng(0)
    energy = pd.DataFrame({"timestamp": TS, "gross_kwh": rng.uniform(0.5, 5.0, size=N)})
    weather = pd.DataFrame(
        {
            "timestamp": TS,
            "temp_c": rng.uniform(-5, 25, size=N),
            "precipitation_mm": 0.0,
            "sunshine_min": 30.0,
            "wind_kmh": 10.0,
            "cloud_cover_pct": 50.0,
            "direct_radiation_wm2": 100.0,
        }
    )
    m = EnergyForecastModel(tmp_path)
    m.train(energy, weather, None, weight_halflife_days=0, **kwargs)
    forecast = weather.head(48).copy()
    forecast["timestamp"] = pd.date_range(pd.Timestamp.now().floor("1h"), periods=48, freq="1h")
    return m, forecast


@pytest.mark.parametrize("recent", [None, {}])
def test_missing_sub_meter_does_not_stop_the_forecast(tmp_path, recent):
    meter = pd.DataFrame({"timestamp": TS, "kwh": np.tile([0.0, 1.0], N // 2)})
    m, forecast = _train(tmp_path, sub_sensors_dict={"dryer": meter})
    assert "dryer_lag_24h" in m.feature_cols
    assert len(m.predict(forecast, None, sub_sensors_recent=recent)) == 48


def test_buffer_reading_is_used_without_a_weather_forecast(tmp_path):
    buffer = pd.DataFrame({"timestamp": TS, "heating_buffer_temp": np.linspace(25.0, 35.0, N)})
    m, forecast = _train(tmp_path, heating_buffer_temp_df=buffer)
    now = pd.Timestamp.now(tz=m._timezone).tz_localize(None).floor("1h")
    recent = pd.DataFrame(
        {
            "timestamp": pd.date_range(end=now - pd.Timedelta(hours=1), periods=48, freq="1h"),
            "heating_buffer_temp": 42.0,
        }
    )
    _, X = m._prepare_prediction_X(forecast.iloc[0:0], None, None, heating_buffer_temp_recent=recent)
    assert (X["heating_buffer_temp"] == 42.0).all()
