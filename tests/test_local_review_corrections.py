"""Corrections to the local review fixes (second review, R1 to R9)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from energy_forecast import ha_data
from energy_forecast.energy_forecast import EnergyForecast
from energy_forecast.model import _compute_likely_ev_hours
from energy_forecast.physics import ThermalPhysicsModel

from tests.test_energy_forecast import _FakeSelf

TODAY = pd.Timestamp("2026-01-15")


# ── R1: an idle wallbox reports nothing, but has charged nothing either ──────


def _idle_day() -> tuple[pd.DataFrame, pd.DataFrame]:
    """1 kWh per hour until 16:00, 7.5 kWh at 15:00; last wallbox row at 10:00."""
    energy = pd.DataFrame({"timestamp": pd.date_range(TODAY, periods=16, freq="1h"), "gross_kwh": 1.0})
    energy.loc[15, "gross_kwh"] = 7.5
    wallbox = pd.DataFrame({"timestamp": pd.date_range(TODAY, periods=11, freq="1h"), "kwh": 0.0})
    return energy, wallbox


def test_idle_wallbox_heavy_hour_is_household():
    energy, wallbox = _idle_day()
    baseline, ev = ha_data.split_ev_charging_hybrid(energy, wallbox, 7.0, covered_until=TODAY + pd.Timedelta(hours=16))
    assert baseline["gross_kwh"].iloc[15] == pytest.approx(7.5)
    assert ev.empty


def test_unavailable_wallbox_uses_threshold():
    energy, wallbox = _idle_day()
    _, ev = ha_data.split_ev_charging_hybrid(energy, wallbox, 7.0, covered_until=None)
    assert ev["ev_source"].tolist() == ["threshold"]


def test_coverage_ends_at_the_later_of_row_and_covered_until():
    _, wallbox = _idle_day()
    last = TODAY + pd.Timedelta(hours=10)
    assert ha_data.ev_sensor_coverage(wallbox, covered_until=last + pd.Timedelta(hours=5))[1] == last + pd.Timedelta(
        hours=5
    )
    assert ha_data.ev_sensor_coverage(wallbox, covered_until=last - pd.Timedelta(hours=5))[1] == last


def _wallbox_app(state):
    return SimpleNamespace(
        _ev_charging_sensor="sensor.wallbox", _ev_last_known_hour=None, get_state=lambda entity: state["value"]
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("123.4", TODAY + pd.Timedelta(hours=14)),
        ("unavailable", None),
        ("unknown", None),
        ("nan", None),
        (None, None),
    ],
)
def test_ev_covered_until(value, expected):
    app = _wallbox_app({"value": value})
    assert EnergyForecast._ev_covered_until(app, TODAY + pd.Timedelta(hours=14, minutes=20)) == expected


def test_short_dropout_keeps_known_idle_hours():
    state = {"value": "123.4"}
    app = _wallbox_app(state)
    EnergyForecast._ev_covered_until(app, TODAY + pd.Timedelta(hours=14, minutes=1))
    state["value"] = "unavailable"
    later = EnergyForecast._ev_covered_until(app, TODAY + pd.Timedelta(hours=15, minutes=1))
    assert later == TODAY + pd.Timedelta(hours=14)


def test_aggregate_idle_wallbox():
    app = _FakeSelf()
    app._ev_threshold = 7.0
    app._ev_charger_kw = 9.0
    energy, wallbox = _idle_day()
    preds = pd.DataFrame({"timestamp": pd.date_range(TODAY, periods=48, freq="1h"), "predicted_kwh": np.ones(48)})
    now = TODAY + pd.Timedelta(hours=16)
    with patch("pandas.Timestamp.now") as mock_now:
        mock_now.return_value = now.tz_localize("Europe/Zurich")
        result = EnergyForecast._aggregate(
            app, preds, energy, live_temp=None, ev_actuals_df=wallbox, ev_covered_until=now
        )
    assert result["today"] == pytest.approx(15 * 1.0 + 7.5 + 8 * 1.0)
    assert result["ev_today"] == pytest.approx(0.0)


def test_standby_does_not_block_base_load_calibration():
    ts = pd.date_range("2026-06-01", periods=24 * 30, freq="1h")
    energy = pd.DataFrame({"timestamp": ts, "gross_kwh": 0.4})
    night = ts[(ts.hour >= 1) & (ts.hour < 5)]
    standby = pd.DataFrame({"timestamp": night, "gross_kwh": 0.01, "ev_source": "sensor"})
    cutoff = pd.Timestamp("2026-08-01")
    assert ThermalPhysicsModel._calibrate_base_load(None, energy, None, standby, cutoff) == pytest.approx(0.4)


def test_real_charging_still_leaves_base_load_calibration():
    ts = pd.date_range("2026-06-01", periods=24 * 30, freq="1h")
    energy = pd.DataFrame({"timestamp": ts, "gross_kwh": 0.4})
    night = ts[(ts.hour >= 1) & (ts.hour < 5)]
    charging = pd.DataFrame({"timestamp": night, "gross_kwh": 3.0, "ev_source": "sensor"})
    assert ThermalPhysicsModel._calibrate_base_load(None, energy, None, charging, pd.Timestamp("2026-08-01")) is None


def test_standby_is_subtracted_but_not_a_likely_charging_hour():
    ts = pd.date_range("2026-01-05", periods=24 * 56, freq="1h")
    energy = pd.DataFrame({"timestamp": ts, "gross_kwh": 0.4})
    wallbox = pd.DataFrame({"timestamp": ts, "kwh": np.where((ts.dayofweek == 0) & (ts.hour == 3), 0.01, 0.0)})
    baseline, ev = ha_data.split_ev_charging_hybrid(energy, wallbox, 7.0)
    assert baseline["gross_kwh"].iloc[3] == pytest.approx(0.39)
    assert _compute_likely_ev_hours(baseline, ev) == set()


# ── R2: one room without readings must not empty the indoor average ──────────


def _climate_app(*attributes: dict):
    """Fake app: one state per given attribute set, one hour apart, the last one an hour ago."""
    now = pd.Timestamp.now(tz="Europe/Zurich").floor("1h")
    states = [
        {
            "last_updated": (now - pd.Timedelta(hours=len(attributes) - i)).isoformat(),
            "state": "heat",
            "attributes": attrs,
        }
        for i, attrs in enumerate(attributes)
    ]
    return SimpleNamespace(get_history=lambda **kwargs: [states])


def _room_cache(tmp_path):
    path = tmp_path / "climate_room.csv"
    ts = pd.Timestamp.now(tz="Europe/Zurich").tz_localize(None).floor("1h") - pd.to_timedelta([2, 1, 0], unit="h")
    pd.DataFrame({"timestamp": ts, "current_temp": [20.0, 20.1, 20.2], "setpoint": 21.0}).to_csv(path, index=False)
    return path


READERS = [ha_data.fetch_climate_history, ha_data.fetch_recent_climate]


@pytest.mark.parametrize("reader", READERS)
@pytest.mark.parametrize("attrs", [{"friendly_name": "Room"}, {"temperature": 21.0}])
def test_room_without_temperature_keeps_cache(tmp_path, reader, attrs):
    path = _room_cache(tmp_path)
    before = path.read_text()
    result = reader(_climate_app(attrs, attrs), "climate.room", path)
    assert result["current_temp"].tolist() == [20.0, 20.1, 20.2]
    assert path.read_text() == before


@pytest.mark.parametrize("reader", READERS)
def test_room_never_read_is_empty(tmp_path, reader):
    path = tmp_path / "climate_room.csv"
    assert reader(_climate_app({"temperature": 21.0}), "climate.room", path).empty
    assert not path.exists()


@pytest.mark.parametrize("reader", READERS)
def test_partly_unavailable_room_is_kept(tmp_path, reader):
    app = _climate_app({"current_temperature": 20.0, "temperature": 21.0}, {"friendly_name": "Room"})
    result = reader(app, "climate.room", tmp_path / "climate_room.csv")
    assert result["current_temp"].tolist() == [20.0, 20.0]  # a missing hour carries the last reading
