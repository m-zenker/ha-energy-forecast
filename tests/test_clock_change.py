"""The hour that does not exist in March, and time stamps around both clock changes (05.9, 11.16, 12.12)."""

from __future__ import annotations

import logging
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from energy_forecast.const import strip_tz
from energy_forecast.energy_forecast import EnergyForecast
from energy_forecast.ha_data import load_excluded_ranges
from energy_forecast.interval_calibration import BlockCalibration
from energy_forecast.model import EnergyForecastModel
from energy_forecast.weather import _supplement_from_open_meteo

from tests.test_energy_forecast import _FakeSelf

GAP = pd.Timestamp("2027-03-28 02:00")
CAL = BlockCalibration(dict.fromkeys(range(0, 24, 3), 1.0), dict.fromkeys(range(0, 24, 3), 1.0), 1.0, 1.0, 14, 112)


class _Flat:
    """A model that predicts the same value for every row."""

    def __init__(self, kwh: float):
        self.kwh = kwh

    def predict(self, X):
        return np.full(len(X), self.kwh)


def _model(tmp_path, start: str, timezone: str = "Europe/Zurich") -> tuple[EnergyForecastModel, tuple]:
    model = EnergyForecastModel(tmp_path, timezone=timezone)
    model.model, model._model_q10, model._model_q90 = _Flat(1.0), _Flat(0.5), _Flat(2.0)
    model._log_transform = False
    hours = pd.date_range(start, periods=48, freq="1h")
    return model, (hours, pd.DataFrame({"x": np.zeros(48)}))


def _forecast(tmp_path, start: str, **kwargs) -> dict:
    """The published values for a forecast made at *start*."""
    model, prepared = _model(tmp_path, start)
    fake = _FakeSelf()
    fake._ev_threshold, fake._ev_charger_kw = 7.0, 9.0
    return EnergyForecast._aggregate(
        fake,
        model.predict(None, None, _prepared=prepared),
        None,
        None,
        intervals=model.predict_intervals(None, None, _prepared=prepared),
        now_aware=pd.Timestamp(start, tz="Europe/Zurich"),
        **kwargs,
    )


def test_results_leave_out_the_missing_hour(tmp_path):
    model, prepared = _model(tmp_path, "2027-03-27 12:00")
    point = model.predict(None, None, _prepared=prepared)
    bands = model.predict_intervals(None, None, _prepared=prepared)
    for frame in (point, bands):
        assert len(frame) == 47 and GAP not in set(frame["timestamp"])
        assert frame.index.tolist() == list(range(47))


@pytest.mark.parametrize("start, zone", [("2027-10-30 12:00", "Europe/Zurich"), ("2027-03-27 12:00", "UTC")])
def test_no_hour_is_lost_otherwise(tmp_path, start, zone):
    model, prepared = _model(tmp_path, start, zone)
    assert len(model.predict(None, None, _prepared=prepared)) == 48


def test_march_total_has_23_hours(tmp_path):
    result = _forecast(tmp_path, "2027-03-27 12:00")
    assert (result["tomorrow"], result["tomorrow_low"], result["tomorrow_high"]) == (23.0, 11.5, 46.0)
    assert result["blocks_tomorrow"]["00_03"] == 2.0 and result["blocks_tomorrow"]["03_06"] == 3.0
    assert len(result["hourly_records"]) == 47


@pytest.mark.parametrize("start", ["2027-03-28 00:00", "2027-03-28 01:00", "2027-03-27 12:00"])
def test_next_3h_has_three_hours_in_march(tmp_path, start):
    result = _forecast(tmp_path, start, band_cal=CAL)
    assert (result["next_1h"], result["next_3h"]) == (1.0, 3.0)
    assert (result["next_3h_low"], result["next_3h_high"]) == (1.5, 6.0)
    calibrated = result["bands"]["calibrated"]
    assert (calibrated["next_3h_low"], calibrated["next_3h_high"]) == (1.5, 6.0)


@pytest.mark.parametrize(
    "start_time, hours",
    [
        ("01:00", ["01:00", "03:00", "04:00"]),  # runs across the change
        ("02:30", ["03:00", "04:00", "05:00"]),  # a time that does not exist: the next hour
        ("05:00", ["05:00", "06:00", "07:00"]),  # after the change
        ("22:15", ["22:00", "23:00", "00:00"]),  # today, before the change
    ],
)
def test_scenario_across_the_change(tmp_path, start_time, hours):
    model, prepared = _model(tmp_path, "2027-03-27 20:00")
    model._prepare_prediction_X = MagicMock(return_value=prepared)
    model._appliance_signatures = {"sub_dryer": {"hourly_profile": [0.3, 0.2, 0.1]}}
    result = model.predict_scenario(None, None, {"sub_dryer": start_time})
    assert GAP not in set(result["timestamp"])
    used = result[result["delta_kwh"] > 0]
    assert used["timestamp"].dt.strftime("%H:%M").tolist() == hours
    assert used["delta_kwh"].tolist() == [0.3, 0.2, 0.1]


def test_scenario_at_the_end_is_cut(tmp_path):
    model, prepared = _model(tmp_path, "2027-03-27 20:00")
    model._prepare_prediction_X = MagicMock(return_value=prepared)
    model._appliance_signatures = {"sub_dryer": {"hourly_profile": [0.1] * 60}}
    result = model.predict_scenario(None, None, {"sub_dryer": "19:00"})
    assert result.loc[result["delta_kwh"] > 0, "timestamp"].iloc[0] == pd.Timestamp("2027-03-28 19:00")
    assert result["delta_kwh"].iloc[-1] == 0.1


@pytest.mark.parametrize("value, missing", [("2026-03-29 02:30", True), ("2026-10-25 02:30", False)])
def test_excluded_range_at_clock_change(tmp_path, caplog, value, missing):
    path = tmp_path / "excluded_ranges.csv"
    path.write_text(f"start,end,reason\n{value},{value[:10]} 05:00,test\n")
    with caplog.at_level(logging.WARNING, logger="energy_forecast"):
        ranges = load_excluded_ranges(path, "Europe/Zurich", logging.getLogger("energy_forecast"))
    assert [r[0] for r in ranges] == [pd.Timestamp(value)]
    assert any("nonexistent" in r.getMessage() for r in caplog.records) is missing


MIXED = ["2026-03-29T00:00:00+01:00", "2026-03-29T01:00:00+01:00", "2026-03-29T03:00:00+02:00"]
LOCAL = [pd.Timestamp(f"2026-03-29 {h:02d}:00") for h in (0, 1, 3)]


@pytest.mark.filterwarnings("error::FutureWarning")
def test_srg_mixed_offsets():
    weather = {"temp_c": 1.0, "cloud_cover_pct": 50.0}
    om = pd.DataFrame({"timestamp": pd.date_range("2026-03-28 22:00", periods=8, freq="1h"), **weather})
    result = _supplement_from_open_meteo(pd.DataFrame({"timestamp": MIXED, "temp_c": 5.0}), om)
    assert result.loc[result["temp_c"] == 5.0, "timestamp"].tolist() == LOCAL
    assert result["cloud_cover_pct"].notna().all()


@pytest.mark.filterwarnings("error::FutureWarning")
@pytest.mark.parametrize(
    "stamps, expected",
    [
        (MIXED, LOCAL),
        (["2026-03-29 00:00", "2026-03-29 01:00", "2026-03-29 03:00"], LOCAL),  # no offset: already local
        ([None, *MIXED[1:]], [pd.NaT, *LOCAL[1:]]),
        ([], []),
        (
            [pd.Timestamp("2026-03-29 00:00"), *MIXED[1:]],
            [pd.Timestamp("2026-03-29 01:00"), *LOCAL[1:]],
        ),  # taken as UTC
    ],
)
def test_strip_tz(stamps, expected):
    result = strip_tz(pd.DataFrame({"timestamp": stamps}))["timestamp"]
    assert result.dt.tz is None
    pd.testing.assert_series_equal(result, pd.Series(expected, name="timestamp"), check_dtype=False)
