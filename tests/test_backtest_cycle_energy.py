"""Tests for backtest.experiments.cycle_energy (#126 learned DHW cycle-energy simulation)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest.experiments.cycle_energy import excess, high_days, load_target


def _flat(start="2026-10-01", end="2026-10-31 23:00", value=1.0):
    idx = pd.date_range(start, end, freq="h")
    return pd.Series(value, index=idx), pd.Series(False, index=idx)


def test_excess_symmetric_and_causal():
    target, ev = _flat()
    target[pd.Timestamp("2026-10-15 12:00")] = 5.0
    h = pd.DatetimeIndex([pd.Timestamp("2026-10-15 12:00")])
    assert excess(target, h, set(), ev, causal=False).iloc[0] == pytest.approx(4.0)
    assert excess(target, h, set(), ev, causal=True).iloc[0] == pytest.approx(4.0)


def test_excess_skips_excluded_days_and_ev_hours():
    target, ev = _flat()
    h = pd.DatetimeIndex([pd.Timestamp("2026-10-15 12:00")])
    target[pd.Timestamp("2026-10-14 12:00")] = 9.0  # excluded day
    target[pd.Timestamp("2026-10-13 12:00")] = 9.0  # EV hour
    ev[pd.Timestamp("2026-10-13 12:00")] = True
    excluded = {pd.Timestamp("2026-10-14")}
    assert excess(target, h, excluded, ev, causal=True).iloc[0] == pytest.approx(0.0)


def test_excess_nan_with_fewer_than_five_neighbours_or_missing_target():
    target, ev = _flat(start="2026-10-11")
    h = pd.DatetimeIndex([pd.Timestamp("2026-10-15 12:00")])
    assert np.isnan(excess(target, h, set(), ev, causal=True).iloc[0])  # only 4 prior days
    target2, ev2 = _flat()
    target2[pd.Timestamp("2026-10-20 12:00")] = np.nan
    h2 = pd.DatetimeIndex([pd.Timestamp("2026-10-20 12:00")])
    assert np.isnan(excess(target2, h2, set(), ev2, causal=False).iloc[0])


def test_high_days_threshold_and_extra():
    tank = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2026-10-01 10:00", "2026-10-02 10:00", "2026-10-03 10:00"]),
            "buffer_temp": [54.4, 54.5, 50.0],
        }
    )
    assert high_days(tank, [pd.Timestamp("2026-10-03 13:00")]) == {
        pd.Timestamp("2026-10-02"),
        pd.Timestamp("2026-10-03"),
    }


def _csv(path, rows, cols=("timestamp", "kwh")):
    pd.DataFrame(rows, columns=list(cols)).to_csv(path, index=False)


def test_load_target_matches_formula(tmp_path):
    ts = ["2026-11-01", "2026-11-01 01:00:00"]  # bare date at midnight (mixed formats)
    _csv(tmp_path / "energy_history.csv", [(ts[0], 2.0), (ts[1], 0.1)], ("timestamp", "gross_kwh"))
    _csv(tmp_path / "grid_export.csv", [(ts[0], 0.5), (ts[1], 0.0)])
    _csv(tmp_path / "solar_production.csv", [(ts[0], 1.0), (ts[1], 0.0)])
    _csv(tmp_path / "battery_charge.csv", [(ts[0], 0.2), (ts[1], 0.0)])
    _csv(tmp_path / "battery_discharge.csv", [(ts[0], 0.0), (ts[1], 0.3)])
    _csv(tmp_path / "sub_spulmaschine_energy_consumption.csv", [(ts[0], 0.3), (ts[1], 0.0)])
    _csv(tmp_path / "sub_tumbler_energy_consumption.csv", [(ts[0], 0.0), (ts[1], 0.0)])
    _csv(tmp_path / "sub_waschmaschine_energy_consumption.csv", [(ts[0], 0.0), (ts[1], 0.9)])
    _csv(tmp_path / "ev_se_one_ev_charger_192_168_1_128_total_energy.csv", [(ts[0], 0.0), (ts[1], 0.06)])
    target, ev = load_target(tmp_path)
    assert target.iloc[0] == pytest.approx(2.0 - 0.5 + 1.0 - 0.2 - 0.3)
    assert target.iloc[1] == 0.0  # 0.1 + 0.3 - 0.9 - 0.06 < 0 -> clipped
    assert ev.tolist() == [False, True]
