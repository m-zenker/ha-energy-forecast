"""#133 replay arms: spprofile projection, noss patch, tpcap caps, runner helpers (backtest only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from energy_forecast import model as model_mod

from backtest.experiments import setpoint_133 as sp

NOW = pd.Timestamp("2026-12-04 04:00")  # first forecast hour (naive local), like the 03:01Z update


def _room_history(
    now: pd.Timestamp = NOW,
    days: int = 7,
    comfort=(3, 4, 5, 6, 7),
    skip_hour_days=None,
    live_sp: float = 21.0,
    live_temp: float = 19.5,
) -> pd.DataFrame:
    """Hourly rows for *days* before *now*: setpoint 21 at *comfort* hours, else 19; room 0.5 K below 21, at 19.5 else.

    The last row (now − 1 h) carries *live_sp* / *live_temp*. ``skip_hour_days`` = (hour, n): drop that hour on n days.
    """
    ts = pd.date_range(now - pd.Timedelta(days=days), now - pd.Timedelta(hours=1), freq="h")
    spt = np.where(ts.hour.isin(comfort), 21.0, 19.0)
    cur = np.where(spt == 21.0, 20.0, 19.5)
    df = pd.DataFrame({"timestamp": ts, "current_temp": cur, "setpoint": spt, "heating_power_request": 0.0})
    df.loc[df.index[-1], ["setpoint", "current_temp"]] = [live_sp, live_temp]
    if skip_hour_days:
        hour, n = skip_hour_days
        idx = df.index[df["timestamp"].dt.hour == hour][:n]
        df = df.drop(idx)
    return df.reset_index(drop=True)


def _future(now: pd.Timestamp = NOW, n: int = 48) -> pd.DatetimeIndex:
    return pd.date_range(now, periods=n, freq="h")


def _outdoor(fut: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(1.0, index=fut)


def _heating(fut: pd.DatetimeIndex, on: bool = True) -> pd.Series:
    return pd.Series(1 if on else 0, index=fut)


def _call(fn, climate, fut, heating_on=True, live_sp=21.0):
    return fn(
        climate,
        fut,
        _outdoor(fut),
        tau_hours=40.0,
        heating_active_series=_heating(fut, heating_on),
        setpoint_on=live_sp,
        setpoint_off=12.0,
    )


# ── setpoint_profile ──────────────────────────────────────────────────────────


def test_profile_median_per_hour():
    prof = sp.setpoint_profile(_room_history(), NOW)
    assert prof[4] == 21.0
    assert prof[23] == 19.0


def test_profile_skips_sparse_hours():
    prof = sp.setpoint_profile(_room_history(skip_hour_days=(12, 3)), NOW)  # hour 12 on only 4 of 7 days
    assert 12 not in prof


# ── project_indoor_temps_profile ──────────────────────────────────────────────


def test_spprofile_returns_to_night_setpoint():
    fut = _future()
    out = _call(sp.project_indoor_temps_profile, {"climate.wohnzimmer": _room_history()}, fut)["climate.wohnzimmer"]
    out = out.set_index("timestamp")
    for h in (5, 6, 7):  # comfort hours after the live-trust window keep 21
        assert out.loc[pd.Timestamp("2026-12-04") + pd.Timedelta(hours=h), "setpoint"] == 21.0
    t23 = pd.Timestamp("2026-12-04 23:00")
    assert out.loc[t23, "setpoint"] == 19.0
    # steady deficit at 19 in the history is 0 (room at 19.5 > 19): the night deficit must not exceed it
    assert out.loc[t23, "deficit"] <= 1e-3  # only the faded hour-0 excess remains (~4e-5)


def test_spprofile_sparse_hour_falls_back_to_live():
    fut = _future()
    hist = _room_history(skip_hour_days=(23, 3))
    out = _call(sp.project_indoor_temps_profile, {"climate.wohnzimmer": hist}, fut)["climate.wohnzimmer"]
    val = out.set_index("timestamp").loc[pd.Timestamp("2026-12-04 23:00"), "setpoint"]
    assert val == 21.0 and not np.isnan(val)


def test_spprofile_all_nan_room_stays_nan():
    fut = _future()
    hist = _room_history()
    hist[["current_temp", "setpoint"]] = np.nan
    out = _call(sp.project_indoor_temps_profile, {"climate.x": hist}, fut)["climate.x"]
    assert list(out.columns) == ["timestamp", "current_temp", "setpoint", "deficit"]
    assert out[["current_temp", "setpoint", "deficit"]].isna().all().all()


def test_spprofile_equals_base_when_heating_off_at_h0():
    fut = _future()
    climate = {"climate.a": _room_history(), "climate.b": _room_history(live_sp=20.0, live_temp=19.0)}
    base = _call(model_mod._project_indoor_temps, climate, fut, heating_on=False)
    arm = _call(sp.project_indoor_temps_profile, climate, fut, heating_on=False)
    for k in base:
        pd.testing.assert_frame_equal(arm[k], base[k])


def test_spprofile_equals_base_for_flat_profile():
    fut = _future()
    hist = _room_history(comfort=tuple(range(24)))  # setpoint 21 at every hour
    base = _call(model_mod._project_indoor_temps, {"r": hist}, fut)["r"]
    arm = _call(sp.project_indoor_temps_profile, {"r": hist}, fut)["r"]
    pd.testing.assert_frame_equal(arm, base, atol=1e-12, rtol=0)


def test_noss_patch_zeroes_steady_deficit():
    fut = _future()
    climate = {"climate.wohnzimmer": _room_history()}
    h24 = fut[24]
    plain = _call(model_mod._project_indoor_temps, climate, fut)["climate.wohnzimmer"].set_index("timestamp")
    assert plain.loc[h24, "deficit"] > 0
    with sp.arm_patch("noss"):
        patched = _call(model_mod._project_indoor_temps, climate, fut)["climate.wohnzimmer"].set_index("timestamp")
    assert patched.loc[h24, "deficit"] == pytest.approx(0.0, abs=1e-4)  # only d0·exp(-24/2) ≈ 9e-6 remains
