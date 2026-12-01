"""ROADMAP #131: automatic heating-load rescale on a detected change (backtest arm)."""

import numpy as np
import pandas as pd
import pytest

from backtest import drift_rescale as dr

START = pd.Timestamp("2025-10-01")
HOURS = pd.date_range(START, "2026-12-01", freq="h", inclusive="left")
BASE_H = 0.25 + 0.1 * ((HOURS.hour >= 7) & (HOURS.hour < 22))  # warm-day hourly profile


def _temp():
    doy = HOURS.dayofyear.to_numpy()
    return 10.0 - 10.0 * np.cos(2 * np.pi * (doy - 15) / 365.0)  # about 0 degC mid-January, 20 degC mid-July


def _kwargs(change_at=None, factor=1.0, sun_effect=0.0, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    temp = _temp()
    sun = np.where(
        (HOURS.hour >= 9) & (HOURS.hour < 16), 40.0 + 20.0 * np.sin(2 * np.pi * HOURS.dayofyear / 365.0), 0.0
    )
    hdd_h = np.clip(15.0 - temp, 0, None) / 24.0
    day_sun_h = pd.Series(sun, index=HOURS).groupby(HOURS.normalize()).transform("sum").to_numpy() / 60.0
    heat = 2.0 * hdd_h * (1.0 - sun_effect * day_sun_h / 8.0)
    if change_at is not None:
        heat = np.where(HOURS >= pd.Timestamp(change_at), heat * factor, heat)
    y = BASE_H + np.clip(heat, 0, None) * (1 + noise * rng.standard_normal(len(HOURS)))
    energy = pd.DataFrame({"timestamp": HOURS, "gross_kwh": np.clip(y, 0, None)})
    weather = pd.DataFrame({"timestamp": HOURS, "temp_c": temp, "sunshine_min": sun})
    return {"energy_df": energy, "weather_df": weather, "ev_df": None}


def test_no_change_is_a_no_op():
    kw = _kwargs()
    ch = dr.detect_change(kw)
    assert ch.applied is False
    out = dr.rescale_auto(kw)
    pd.testing.assert_frame_equal(out, kw["energy_df"])


def test_step_change_is_found_and_sized():
    kw = _kwargs(change_at="2026-09-15", factor=0.6)
    ch = dr.detect_change(kw)
    assert ch.applied is True
    assert ch.factor == pytest.approx(0.6, abs=0.07)
    assert abs((ch.split - pd.Timestamp("2026-09-15")).days) <= 45  # summer has no heating days to split on


def test_spring_sun_effect_is_not_taken_for_a_change():
    kw = _kwargs(sun_effect=0.5)  # less heating per degree on sunny days, no house change
    assert dr.detect_change(kw).applied is False


def test_rescale_touches_only_heating_excess_before_the_split():
    kw = _kwargs(change_at="2026-09-15", factor=0.6, noise=0.0)
    ch = dr.detect_change(kw)
    out = dr.rescale_auto(kw)
    before = out["timestamp"] < ch.split
    old, new = kw["energy_df"]["gross_kwh"].to_numpy(), out["gross_kwh"].to_numpy()
    np.testing.assert_allclose(new[~before.to_numpy()], old[~before.to_numpy()])  # after the split: unchanged
    jan = (out["timestamp"].dt.month == 1).to_numpy()
    # the January heating excess shrinks to about factor x, the base profile stays
    excess_old, excess_new = old[jan] - BASE_H[jan], new[jan] - BASE_H[jan]
    assert excess_new.sum() / excess_old.sum() == pytest.approx(ch.factor, rel=0.05)
    assert (new >= 0).all()


def test_too_little_heating_history_is_a_no_op():
    kw = _kwargs(change_at="2026-09-15", factor=0.6)
    keep = kw["energy_df"]["timestamp"] >= "2026-06-01"
    kw["energy_df"] = kw["energy_df"][keep].reset_index(drop=True)
    assert dr.detect_change(kw).applied is False
