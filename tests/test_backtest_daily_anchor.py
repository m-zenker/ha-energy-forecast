"""Daily anchor (two-tier arm C): daily table, ridge daily model, reconciliation, noise."""

import numpy as np
import pandas as pd
import pytest

from backtest.daily_anchor import daily_table, fit_daily, noise_offset, reconcile


def _hourly(days: int, start: str = "2026-01-01", temp=5.0, kwh=1.0):
    ts = pd.date_range(start, periods=days * 24, freq="h")
    weather = pd.DataFrame({"timestamp": ts, "temp_c": temp, "sunshine_min": 10.0})
    energy = pd.DataFrame({"timestamp": ts, "gross_kwh": kwh})
    return energy, weather


def _table(temps_per_day: np.ndarray, slope_fn, start="2025-10-01"):
    """Daily table with constant temperature per day and kwh = slope_fn(i, hdh)."""
    days = pd.date_range(start, periods=len(temps_per_day), freq="D")
    hdh = 24 * np.maximum(0, 15 - temps_per_day)
    t = pd.DataFrame(index=days)
    t["kwh"] = [slope_fn(i, h) for i, h in enumerate(hdh)]
    t["hdh"], t["tmean"], t["sun"] = hdh, temps_per_day, 100.0
    t["dow"], t["holiday"], t["prev7"] = days.dayofweek, 0, 10.0
    return t


def test_prev7_uses_days_up_to_d_minus_2():
    energy, weather = _hourly(20)
    base = daily_table(energy, weather)
    d = pd.Timestamp("2026-01-15")
    e1 = energy.copy()
    e1.loc[e1["timestamp"].dt.normalize() == d - pd.Timedelta(days=1), "gross_kwh"] = 50.0
    assert daily_table(e1, weather).loc[d, "prev7"] == pytest.approx(base.loc[d, "prev7"])
    e2 = energy.copy()
    e2.loc[e2["timestamp"].dt.normalize() == d - pd.Timedelta(days=2), "gross_kwh"] = 50.0
    assert daily_table(e2, weather).loc[d, "prev7"] > base.loc[d, "prev7"]


def test_incomplete_days_have_nan_kwh():
    energy, weather = _hourly(5)
    energy = energy.drop(index=30)  # one hour missing on day 2
    t = daily_table(energy, weather)
    assert np.isnan(t.loc[pd.Timestamp("2026-01-02"), "kwh"])
    assert t.loc[pd.Timestamp("2026-01-01"), "kwh"] == pytest.approx(24.0)
    assert t.loc[pd.Timestamp("2026-01-01"), "hdh"] == pytest.approx(24 * 10.0)


def test_holiday_flag():
    energy, weather = _hourly(3)
    t = daily_table(energy, weather, holidays={pd.Timestamp("2026-01-02").date()})
    assert t["holiday"].tolist() == [0, 1, 0]


def test_fit_returns_none_with_few_heating_days():
    temps = np.r_[np.full(8, 5.0), np.full(40, 20.0)]
    t = _table(temps, lambda i, h: 5 + 0.04 * h)
    assert fit_daily(t, t.index[-1] + pd.Timedelta(days=1), "live") is None


def test_fit_recovers_linear_slope():
    rng = np.random.default_rng(0)
    temps = rng.uniform(-5, 14, 120)
    t = _table(temps, lambda i, h: 5 + 0.04 * h)
    m = fit_daily(t, t.index[-1] + pd.Timedelta(days=1), "live")
    row = t.iloc[-1].copy()
    for T in (0.0, 5.0, 10.0):
        truth = 5 + 0.04 * 24 * (15 - T)
        assert m.predict(row, np.full(24, T)) == pytest.approx(truth, rel=0.03)


def test_drift_weights_track_recent_slope():
    rng = np.random.default_rng(1)
    temps = rng.uniform(-5, 14, 130)
    t = _table(temps, lambda i, h: 5 + (0.08 if i < 100 else 0.04) * h)
    cut = t.index[-1] + pd.Timedelta(days=1)
    live, drift = fit_daily(t, cut, "live"), fit_daily(t, cut, "drift")
    row, temps24 = t.iloc[-1].copy(), np.full(24, 5.0)
    truth = 5 + 0.04 * 240
    assert abs(drift.predict(row, temps24) - truth) < abs(live.predict(row, temps24) - truth)


def test_temp_offset_shifts_prediction():
    rng = np.random.default_rng(0)
    t = _table(rng.uniform(-5, 14, 120), lambda i, h: 5 + 0.04 * h)
    m = fit_daily(t, t.index[-1] + pd.Timedelta(days=1), "live")
    row = t.iloc[-1].copy()
    assert m.predict(row, np.full(24, 5.0), temp_offset=-2.0) > m.predict(row, np.full(24, 5.0))


def test_reconcile_prop_hits_target_sum():
    p = np.linspace(0.5, 1.5, 24)
    out = reconcile(p, np.full(24, 5.0), 30.0, 0.5, "prop")
    assert out.sum() == pytest.approx(0.5 * 30.0 + 0.5 * p.sum())
    np.testing.assert_allclose(out / out.sum(), p / p.sum())


def test_reconcile_heat_adds_only_to_cold_hours():
    p = np.full(24, 1.0)
    temps = np.r_[np.full(12, 0.0), np.full(12, 16.0)]  # mean 8 °C: heating day
    out = reconcile(p, temps, 10.0, 0.5, "heat")  # target 17 < 24: remove 7 kWh from cold hours
    np.testing.assert_allclose(out[12:], 1.0)
    assert (out >= 0).all()
    assert out[:12].sum() == pytest.approx(max(0.0, 12 - 7.0))


@pytest.mark.parametrize(
    "p, temps, d",
    [
        (np.full(24, 1.0), np.full(24, 5.0), None),
        (np.full(24, 1.0), np.full(24, 5.0), np.nan),
        (np.full(24, 1.0), np.full(24, 16.0), 30.0),  # not a heating day
        (np.r_[np.nan, np.full(23, 1.0)], np.full(24, 5.0), 30.0),
        (np.full(24, 0.001), np.full(24, 5.0), 30.0),  # Σp ≤ 0.1
        (np.full(23, 1.0), np.full(23, 5.0), 30.0),  # DST day
    ],
)
def test_reconcile_noop_cases(p, temps, d):
    for mode in ("prop", "heat"):
        np.testing.assert_array_equal(reconcile(p, temps, d, 0.5, mode), p)


def test_noise_offset_deterministic():
    d = pd.Timestamp("2026-02-01")
    assert noise_offset(d, 6) == noise_offset(d, 6)
    assert noise_offset(d, 6) != noise_offset(d, 18)
    draws = [noise_offset(d + pd.Timedelta(days=i), 6) for i in range(400)]
    assert np.std(draws) == pytest.approx(1.2, rel=0.15)
