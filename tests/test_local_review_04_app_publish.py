"""Local review 04 (publishing): EV totals, update check and message order."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from energy_forecast.energy_forecast import EnergyForecast

from tests.test_energy_forecast import _FakeMqttSelf, _FakeSelf

TODAY = pd.Timestamp("2026-01-15")


def _aggregate(actual_kwh: dict[int, float], wallbox: pd.DataFrame) -> dict:
    """Aggregate at noon with 2 kWh per elapsed hour except where given, and a forecast of 1 kWh per hour."""
    app = _FakeSelf()
    app._ev_threshold = 7.0
    app._ev_charger_kw = 9.0
    actuals = pd.DataFrame({"timestamp": pd.date_range(TODAY, periods=12, freq="1h"), "gross_kwh": [2.0] * 12})
    for hour, kwh in actual_kwh.items():
        actuals.loc[hour, "gross_kwh"] = kwh
    preds = pd.DataFrame({"timestamp": pd.date_range(TODAY, periods=48, freq="1h"), "predicted_kwh": np.ones(48)})
    with patch("pandas.Timestamp.now") as mock_now:
        mock_now.return_value = (TODAY + pd.Timedelta(hours=12)).tz_localize("Europe/Zurich")
        return EnergyForecast._aggregate(app, preds, actuals, live_temp=None, ev_actuals_df=wallbox)


def test_charging_after_the_last_wallbox_reading_is_detected_by_threshold():
    old = pd.DataFrame({"timestamp": [TODAY - pd.Timedelta(hours=30)], "kwh": [5.0]})
    result = _aggregate({3: 11.0}, old)
    assert result["ev_today"] == pytest.approx(9.0)
    assert result["today"] == pytest.approx(11 * 2.0 + (11.0 - 9.0) + 12 * 1.0)


def test_measured_wallbox_energy_is_not_capped_at_the_charger_setting():
    wallbox = pd.DataFrame({"timestamp": pd.date_range(TODAY, periods=12, freq="1h"), "kwh": [0.0] * 12})
    wallbox.loc[[3, 4], "kwh"] = 11.0
    result = _aggregate({3: 13.0, 4: 13.0}, wallbox)
    assert result["ev_today"] == pytest.approx(22.0)


def _update_check(monkeypatch, version: str, tag: str, sent=MagicMock()) -> MagicMock:
    monkeypatch.setattr("energy_forecast.energy_forecast.__version__", version)
    fake = MagicMock(spec=EnergyForecast)
    fake.call_service = MagicMock(return_value=sent)
    fake._load_update_check_state = MagicMock(return_value={})
    fake._save_update_check_state = MagicMock()
    response = MagicMock()
    response.json.return_value = {"tag_name": tag}
    with patch("requests.get", return_value=response):
        EnergyForecast._check_for_update_cb(fake, {})
    return fake


@pytest.mark.parametrize(
    ("version", "tag", "notified"),
    [
        ("0.12.2", "v0.12.1", False),
        ("0.12.10", "v0.12.9", False),
        ("0.12.9", "v0.12.10", True),
        ("0.12.1", "v0.13.0", True),
        ("0.12.2-rc1", "v0.12.2", True),
        ("0.12.2", "v0.12.2.1", True),
    ],
)
def test_only_a_newer_release_is_announced(monkeypatch, version, tag, notified):
    assert _update_check(monkeypatch, version, tag).call_service.called is notified


@pytest.mark.parametrize("result", [None, {"success": False}])
def test_update_notification_is_repeated_when_it_was_not_sent(monkeypatch, result):
    fake = _update_check(monkeypatch, "0.12.1", "v0.13.0", sent=result)
    fake.call_service.assert_called_once()
    fake._save_update_check_state.assert_not_called()


def test_hourly_records_are_published_before_the_state_that_triggers_automations():
    fake = _FakeMqttSelf()
    data = {
        "hourly_records": [{"start": "2026-01-15T12:00:00+01:00", "kwh": 1.0}],
        "forecast_generated_at": "2026-01-15T12:01:00+01:00",
    }
    EnergyForecast._publish(fake, data)
    topics = [p["topic"] for p in fake._publishes if "/energy_forecast_hourly/" in p["topic"]]
    base = "homeassistant/energy_forecast/sensor/energy_forecast_hourly"
    assert topics == [f"{base}/attributes", f"{base}/state"]
