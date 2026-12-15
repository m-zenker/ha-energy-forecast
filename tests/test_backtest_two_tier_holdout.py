"""Holdout-A C arms on walk-forward rows: only full future days move; intervals scale with p50."""

import numpy as np
import pandas as pd
import pytest

from backtest.two_tier_holdout import apply_c_to_wf, window_table


def _world():
    ts = pd.date_range("2025-11-01", periods=110 * 24, freq="h")
    temp = 5 + 5 * np.sin(np.arange(len(ts)) / 240)
    weather = pd.DataFrame({"timestamp": ts, "temp_c": temp, "sunshine_min": 0.0})
    actual = pd.Series(0.5 + 0.05 * np.maximum(0, 15 - temp), index=ts)
    return actual, weather


def _wf_rows(actual):
    cutoff = pd.Timestamp("2026-02-10 18:00")
    rows = []
    for origin in (cutoff, cutoff + pd.Timedelta(hours=6)):
        ts = pd.date_range(origin, periods=48, freq="h")
        p = actual.reindex(ts).to_numpy() * 1.3
        rows.append(
            pd.DataFrame(
                {
                    "arm": "base",
                    "origin": origin,
                    "cutoff": cutoff,
                    "ts": ts,
                    "lead": np.arange(48),
                    "p50": p,
                    "lo": p * 0.8,
                    "hi": p * 1.2,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def test_only_full_future_days_change_and_intervals_scale():
    actual, weather = _world()
    rows = _wf_rows(actual)
    out = apply_c_to_wf(rows, actual, weather, holidays=(), arms={"C-live-prop": ("live", "prop")})
    c = out[out["arm"] == "C-live-prop"].reset_index(drop=True)
    b = rows.reset_index(drop=True)
    assert len(c) == len(b)
    day = c["ts"].dt.normalize()
    n = c.groupby(["origin", day])["ts"].transform("size")
    full = (n == 24) & (c.groupby(["origin", day])["ts"].transform("min") == day)
    assert full.sum() == 24 * 3  # origin 18:00 → 02-11; origin 00:00 → 02-11 and 02-12
    assert not np.allclose(c.loc[full, "p50"], b.loc[full, "p50"])
    np.testing.assert_allclose(c.loc[~full, "p50"], b.loc[~full, "p50"])
    err_c = (c.loc[full, "p50"] - actual.reindex(c.loc[full, "ts"]).to_numpy()).abs().mean()
    err_b = (b.loc[full, "p50"] - actual.reindex(b.loc[full, "ts"]).to_numpy()).abs().mean()
    assert err_c < err_b
    np.testing.assert_allclose(c["lo"] / c["p50"], 0.8)
    np.testing.assert_allclose(c["hi"] / c["p50"], 1.2)


def test_window_table_day_night():
    ts = pd.date_range("2026-02-11", periods=24, freq="h")
    x = pd.DataFrame(
        {
            "arm": "a",
            "ts": ts,
            "day": ts.normalize(),
            "p50": 1.0,
            "y": np.where(np.isin(ts.hour, range(9, 18)), 0.0, 1.0),
        }
    )
    w = window_table(x)
    assert w.loc[("a", pd.Timestamp("2026-02-11")), "bias_day"] == 9.0
    assert w.loc[("a", pd.Timestamp("2026-02-11")), "bias_night"] == 0.0


def test_window_guardrail_uses_each_windows_own_jit_floor():
    from backtest.two_tier_holdout import window_guardrail

    days = pd.date_range("2026-11-16", periods=10, freq="D")

    def arm(name, day_b, night_b):
        idx = pd.MultiIndex.from_product([[name], days], names=["arm", "day"])
        return pd.DataFrame({"bias_day": day_b, "bias_night": night_b}, index=idx)

    # jit: day |bias| +20 %, night +0.5 % → night floor 0.5 %; daily-|bias| floor would be irrelevant
    win = pd.concat([arm("base", 1.0, 1.0), arm("jit", 1.2, 1.005), arm("C", 1.0, 1.015)])
    g = window_guardrail(win, "C")
    assert g["floors"]["bias_night"] == pytest.approx(0.5)
    assert g["d_abs_pct"]["bias_night"] == pytest.approx(1.5)
    assert not g["pass"]
    win_ok = pd.concat([arm("base", 1.0, 1.0), arm("jit", 1.2, 1.005), arm("C", 1.1, 0.99)])
    assert window_guardrail(win_ok, "C")["pass"]
