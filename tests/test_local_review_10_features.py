"""Local review 10 (features): clock change without Open-Meteo, and an empty humidity column."""

from __future__ import annotations

import numpy as np
import pandas as pd
from energy_forecast.const import strip_tz
from energy_forecast.model import EnergyForecastModel


def test_timestamps_with_both_clock_change_offsets_become_local_time():
    df = pd.DataFrame({"timestamp": ["2026-10-25T01:00:00+02:00", "2026-10-25T04:00:00+01:00"], "temp_c": [8.0, 7.0]})
    out = strip_tz(df, "Europe/Zurich")
    assert list(out["timestamp"]) == [pd.Timestamp("2026-10-25 01:00"), pd.Timestamp("2026-10-25 04:00")]


def test_training_goes_on_when_the_weather_service_sends_no_humidity(tmp_path):
    n = 600
    rng = np.random.default_rng(0)
    ts = pd.date_range("2024-01-01", periods=n, freq="1h")
    weather = pd.DataFrame(
        {
            "timestamp": ts,
            "temp_c": rng.uniform(-5, 25, size=n),
            "precipitation_mm": 0.0,
            "sunshine_min": 30.0,
            "wind_kmh": 10.0,
            "cloud_cover_pct": 50.0,
            "direct_radiation_wm2": 100.0,
            "humidity": np.nan,
        }
    )
    energy = pd.DataFrame({"timestamp": ts, "gross_kwh": rng.uniform(0.5, 5.0, size=n)})
    m = EnergyForecastModel(tmp_path)
    m.train(energy, weather, None, weight_halflife_days=0)
    assert m.model is not None
    assert m._feature_medians["humidity"] == 70.0
