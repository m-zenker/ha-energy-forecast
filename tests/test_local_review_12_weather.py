"""Local review 12 (weather): incomplete answers from the weather services."""

from __future__ import annotations

from datetime import date
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import requests
from energy_forecast import weather


@pytest.fixture(autouse=True)
def _srg_session(monkeypatch):
    monkeypatch.setattr(weather, "_srg_token", "token")
    monkeypatch.setattr(weather, "_srg_token_expires_at", float("inf"))
    monkeypatch.setattr(weather, "_srg_geo_id", {(47.0, 8.0): "station"})


def _answer(payload: dict) -> MagicMock:
    res = MagicMock()
    res.json.return_value = payload
    return res


def _hourly(n: int = 3, **changes) -> dict:
    fields = ["temperature_2m", "precipitation", "sunshine_duration", "windspeed_10m"]
    fields += ["cloud_cover", "direct_radiation", "relative_humidity_2m"]
    times = [str(t) for t in pd.date_range("2026-06-01", periods=n, freq="1h")]
    return {"hourly": {"time": times, **{f: [60.0] * n for f in fields}, **changes}}


def test_srg_answer_without_hours_keeps_the_typed_empty_frame_when_open_meteo_is_down():
    with patch(
        "requests.get", side_effect=[_answer({"hours": []}), requests.ConnectionError(), requests.ConnectionError()]
    ):
        df = weather.fetch_forecast("", 47.0, 8.0, "id", "secret")
    assert list(df.columns) == weather._WEATHER_COLUMNS


@pytest.mark.parametrize("bad", [{}, {"TTT_C": None}])
def test_srg_hour_without_temperature_uses_open_meteo(bad):
    hour = {"date_time": "2026-06-01T01:00:00+02:00", "RRR_MM": 0, "SUN_MIN": 10, "FF_KMH": 5, **bad}
    with patch("requests.get", side_effect=[_answer({"hours": [hour]})] + [_answer(_hourly())] * 2):
        df = weather.fetch_forecast("", 47.0, 8.0, "id", "secret")
    assert df.attrs["weather_source"] == "open_meteo"
    assert list(df["temp_c"]) == [60.0, 60.0, 60.0]


def test_null_sunshine_is_left_for_the_median():
    with patch("requests.get", return_value=_answer(_hourly(sunshine_duration=[1800.0, None, 3600.0]))):
        df = weather.fetch_open_meteo(47.0, 8.0)
    np.testing.assert_array_equal(df["sunshine_min"], [30.0, np.nan, 60.0])


def test_connection_that_breaks_during_the_archive_download_is_retried(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    broken = requests.exceptions.ChunkedEncodingError("connection broken")
    with patch("requests.get", side_effect=[broken, _answer(_hourly())]):
        df = weather.fetch_historical_weather(47.0, 8.0, date(2026, 6, 1), date(2026, 6, 1))
    assert len(df) == 3
