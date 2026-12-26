"""Local review 11 (Home Assistant data): inputs that stopped a forecast, a retrain or the backfill."""

from __future__ import annotations

import logging
from unittest.mock import MagicMock

import pandas as pd
import pytest
from energy_forecast import ha_data

from tests.test_backfill import _run_backfill

LOG = logging.getLogger("energy_forecast")


def test_comma_in_the_reason_text_does_not_raise(tmp_path):
    path = tmp_path / "excluded_ranges.csv"
    path.write_text("start,end,reason\n2026-01-01,2026-01-02,heat pump, broken\n2026-02-01,2026-02-02,meter\n")
    ranges = ha_data.load_excluded_ranges(path, "Europe/Zurich", LOG)
    assert [r[0] for r in ranges] == [pd.Timestamp("2026-01-01"), pd.Timestamp("2026-02-01")]


def _app(states: list[tuple[str, str]]) -> MagicMock:
    app = MagicMock()
    app.get_history.return_value = [[{"state": s, "last_changed": ts} for ts, s in states]]
    return app


FETCHERS = [
    (lambda app: ha_data.fetch_presence_history(app, ["device_tracker.phone"]), "people_home", "home", "not_home"),
    (lambda app: ha_data.fetch_boolean_entity_history(app, "input_boolean.vacation"), "is_away", "on", "off"),
]


@pytest.mark.parametrize(("fetch", "col", "on", "off"), FETCHERS)
def test_repeated_time_stamps_do_not_stop_the_retrain(fetch, col, on, off):
    same = "2026-06-01T08:00:00+00:00"
    out = fetch(_app([("2026-06-01T06:00:00+00:00", off), (same, off), (same, on), ("2026-06-01T11:00:00+00:00", off)]))
    assert list(out[col]) == [0, 0, 1, 1, 1, 0]


@pytest.mark.parametrize(("fetch", "col", "on", "off"), FETCHERS)
def test_last_change_in_the_repeated_clock_change_hour(fetch, col, on, off):
    # 01:20 UTC is the second 02:20 on 2026-10-25
    out = fetch(_app([("2026-10-24T22:00:00+00:00", on), ("2026-10-25T01:20:00+00:00", off)]))
    assert list(out["timestamp"].dt.hour) == [0, 1, 2]
    assert list(out[col]) == [1, 1, 1]


@pytest.mark.parametrize("name", ["fetch_climate_history", "fetch_recent_climate"])
def test_thermostat_that_is_unavailable_keeps_its_cached_history(tmp_path, monkeypatch, name):
    cache = tmp_path / "climate.csv"
    pd.DataFrame({"timestamp": ["2026-06-01 10:00:00"], "current_temp": [20.5], "setpoint": [21.0]}).to_csv(
        cache, index=False
    )
    raw = pd.DataFrame({"timestamp": [pd.Timestamp("2026-06-03 10:00", tz="Europe/Zurich")], "state": ["unavailable"]})
    monkeypatch.setattr(ha_data, "_fetch_history", lambda *a, **k: raw)
    out = getattr(ha_data, name)(MagicMock(), "climate.living", cache)
    assert out.set_index("timestamp")["current_temp"][pd.Timestamp("2026-06-01 10:00")] == 20.5


def test_backfill_reads_a_cache_with_a_bare_midnight_date(tmp_path):
    (tmp_path / "energy_history.csv").write_text("timestamp,gross_kwh\n2026-06-01 23:00:00,1.5\n2026-06-02,2.5\n")
    start = pd.Timestamp("2026-05-01", tz="Europe/Zurich").timestamp()
    out = _run_backfill("kWh", [(start, 10.0), (start + 3600, 11.0)], tmp_path)
    assert sorted(out["gross_kwh"]) == [1.0, 1.5, 2.5]
