"""Local review 03 (hourly update): wallbox fallback and leftover non-MQTT sensors."""

from __future__ import annotations

import pandas as pd
import pytest
from energy_forecast import energy_forecast as ef_module
from energy_forecast import ha_data, weather
from energy_forecast.energy_forecast import BLOCK_SLOTS, EnergyForecast

from tests.test_energy_forecast import _FakeMqttSelf, _FakeUpdateSensors


def _recent_actuals(tmp_path, monkeypatch, wallbox):
    """Run one hourly update over 24 h with charging (10 kWh) at 03:00 and 20:00; return the lag-feature actuals."""
    ts = pd.date_range("2024-01-01", periods=24, freq="1h")
    energy = pd.DataFrame({"timestamp": ts, "gross_kwh": [1.0] * 24})
    energy.loc[[3, 20], "gross_kwh"] = 10.0
    monkeypatch.setattr(weather, "fetch_forecast", lambda *a, **k: pd.DataFrame(columns=["timestamp"]))
    monkeypatch.setattr(ha_data, "fetch_recent_energy", lambda *a, **k: energy.copy())
    monkeypatch.setattr(ha_data, "fetch_recent_energy_15m", lambda *a, **k: None)
    monkeypatch.setattr(ha_data, "fetch_recent_sub_sensor", wallbox)
    monkeypatch.setattr(ef_module, "PRED_HISTORY_PATH", tmp_path / "pred_history.json")
    stub = _FakeUpdateSensors(tmp_path / "energy_history.csv")
    stub._ev_charging_sensor = "sensor.wallbox"
    stub._ev_charging_cache_path = lambda: tmp_path / "ev.csv"
    EnergyForecast._update_sensors(stub)
    assert stub._cached_recent_actuals is not None
    return stub._cached_recent_actuals.set_index("timestamp")["gross_kwh"]


def test_hours_outside_the_wallbox_history_use_threshold_detection(tmp_path, monkeypatch):
    """The wallbox history covers 12:00-23:00, so the 03:00 session is only visible to the threshold."""
    ts = pd.date_range("2024-01-01 12:00", periods=12, freq="1h")
    ev = pd.DataFrame({"timestamp": ts, "kwh": [0.0] * 12})
    ev.loc[8, "kwh"] = 8.5
    actuals = _recent_actuals(tmp_path, monkeypatch, lambda *a, **k: ev.copy())
    assert actuals[pd.Timestamp("2024-01-01 20:00")] == pytest.approx(1.5)  # exact wallbox kWh
    assert actuals[pd.Timestamp("2024-01-01 03:00")] == pytest.approx(1.0)  # threshold: 10 - 9 kW


def test_unreadable_wallbox_history_falls_back_to_threshold_detection(tmp_path, monkeypatch):
    def broken(*a, **k):
        raise KeyError("timestamp")

    actuals = _recent_actuals(tmp_path, monkeypatch, broken)
    assert actuals[pd.Timestamp("2024-01-01 20:00")] == pytest.approx(1.0)
    assert actuals[pd.Timestamp("2024-01-01 12:00")] == pytest.approx(1.0)


def test_cleanup_removes_the_block_percentile_sensors():
    fake = _FakeMqttSelf()
    EnergyForecast._cleanup_legacy_states(fake)
    expected = {
        f"sensor.energy_forecast_{day}_{slot}_{pct}_pct"
        for day in ("today", "tomorrow")
        for slot in BLOCK_SLOTS
        for pct in ("10th", "90th")
    }
    assert expected <= set(fake._removed_entities)
