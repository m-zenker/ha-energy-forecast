"""Small things that go wrong in an update: old actuals, odd temperatures, a full hour, a lost station (p02)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import requests
from energy_forecast import weather
from energy_forecast.energy_forecast import EnergyForecast, _compute_anomaly
from energy_forecast.model import EnergyForecastModel

from tests.test_energy_forecast import TestUpdateSensorsWeatherOutage as _Setup

HOUR = pd.Timestamp("2026-12-20 12:00")


@pytest.mark.parametrize("age_h, expected", [(1.1, True), (3.0, True), (3.1, False), (48, False)])
def test_unusual_consumption_ends_without_new_actuals(age_h, expected):
    hours = pd.date_range(end=HOUR, periods=48, freq="1h")
    pred = dict.fromkeys(hours, 1.0)
    actuals = {ts: 1.0 + 0.1 * (-1) ** i for i, ts in enumerate(hours)} | {HOUR: 9.0}
    result = _compute_anomaly(pred, actuals, 3.0, now_ts=HOUR + pd.Timedelta(hours=age_h))
    assert result[0] is expected
    assert result[3] == 48


@pytest.mark.parametrize(
    "state, expected",
    [("-12.5", -12.5), ("60", 60.0), ("nan", None), ("inf", None), ("-61", None), ("85.0", None), ("abc", None)],
)
def test_live_temperature_must_be_plausible(state, expected):
    app = SimpleNamespace(
        _outdoor_sensor="sensor.outdoor", get_state=lambda entity, attribute=None: None if attribute else state
    )
    assert EnergyForecast._read_live_temp(app) == expected


@pytest.mark.parametrize("looks", range(1, 13))
def test_update_that_crosses_a_full_hour_loses_nothing(tmp_path, monkeypatch, looks):
    """The hour changes after some looks at the clock: the totals still start at the first predicted hour."""
    helper = _Setup()
    stub = helper._setup(tmp_path, monkeypatch, helper._good_frame())
    clock = {"now": pd.Timestamp("2026-12-02 22:59") - pd.Timedelta(minutes=looks)}

    def now(tz=None):
        clock["now"] += pd.Timedelta(minutes=1)
        return pd.Timestamp(clock["now"], tz=tz)

    monkeypatch.setattr(pd.Timestamp, "now", staticmethod(now))
    starts = {}

    def prepare(*args, now=None, **kwargs):
        starts["model"] = now
        return None

    def predict(*args, **kwargs):
        first = (starts["model"] if starts["model"] is not None else pd.Timestamp.now()).floor("1h")
        starts["first"] = first
        return pd.DataFrame({"timestamp": pd.date_range(first, periods=48, freq="1h"), "predicted_kwh": 1.0})

    stub._ml_model._prepare_prediction_X = prepare
    stub._ml_model.predict = predict
    seen = {}
    real = stub._aggregate

    def aggregate(*args, **kwargs):
        seen.update(real(*args, **kwargs))
        return seen

    stub._aggregate = aggregate
    EnergyForecast._update_sensors(stub)
    assert seen["next_1h"] == 1.0
    assert seen["next_3h"] == 3.0
    assert seen["today"] == 24 - starts["first"].hour  # there are no actuals for this day
    assert seen["tomorrow"] == 24.0


def test_prediction_starts_at_the_given_time(tmp_path):
    model = EnergyForecastModel(tmp_path)
    model.feature_cols = ["hour"]
    model.feature_medians = {}
    start = pd.Timestamp("2026-12-02 22:59")
    hours = pd.date_range("2026-12-02", periods=96, freq="1h")
    columns = ["temp_c", "precipitation_mm", "sunshine_min", "wind_kmh", "cloud_cover_pct", "direct_radiation_wm2"]
    forecast = pd.DataFrame({"timestamp": hours, **dict.fromkeys(columns, np.float64(5))})
    assert model._prepare_prediction_X(forecast, None, None, now=start)[0][0] == start.floor("1h")


@pytest.mark.parametrize("status, kept", [(400, False), (404, False), (429, True), (500, True)])
def test_lost_station_is_looked_up_again(monkeypatch, status, kept):
    monkeypatch.setattr(weather, "_srg_geo_id", {(47.0, 8.0): "old"})
    monkeypatch.setattr(weather, "_srg_token", "token")
    monkeypatch.setattr(weather, "_srg_token_expires_at", float("inf"))
    monkeypatch.setattr(weather, "fetch_open_meteo", lambda *a, **k: pd.DataFrame({"timestamp": [HOUR]}))
    answer = requests.Response()
    answer.status_code = status
    monkeypatch.setattr(requests, "get", lambda *a, **k: answer)
    weather.fetch_forecast("", 47.0, 8.0, "id", "secret")
    assert ((47.0, 8.0) in weather._srg_geo_id) is kept
