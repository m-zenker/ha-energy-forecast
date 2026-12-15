"""two_tier_score: window bias, verdict rules, power, C-arm construction."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from backtest.arms import Arm
from backtest.data import Fold, Inputs
from backtest.runner import _row
from backtest.two_tier_score import add_c_arms, enrich, power_days, verdict, window_bias

DAY_H = np.r_[9:18]


def _rows(arm: str, offset_fn, days=60, seed=0) -> list[dict]:
    """Rows over *days* days in 6 folds; actual = 1 + noise, pred = actual + offset_fn(hour_array)."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(days):
        day = pd.Timestamp("2026-01-08") + pd.Timedelta(days=i)
        idx = pd.date_range(day, periods=24, freq="h")
        a = pd.Series(1 + rng.uniform(0, 0.5, 24), index=idx)
        p = a + offset_fn(np.arange(24))
        r = _row(Arm(arm), SimpleNamespace(name=f"f{i // 10}"), day, 18, i % 2 == 0, a, p)
        r["act"] = a.to_numpy()
        out.append(r)
    return out


def _df(*parts) -> pd.DataFrame:
    df = pd.DataFrame([r for p in parts for r in p])
    df["tmean"] = 5.0
    return enrich(df)


def test_window_bias_splits_day_night():
    off = lambda h: np.where(np.isin(h, DAY_H), 1.0, 0.0)  # noqa: E731
    df = pd.DataFrame(_rows("x", off, days=1))
    wb = window_bias(df)
    assert wb["bias_day"].iloc[0] == pytest.approx(9.0)
    assert wb["bias_night"].iloc[0] == pytest.approx(0.0)


def _base_and_seeds(off):
    return [_rows(n, off) for n in ("base", "base@s1", "base@s2")]


def test_verdict_rejects_opposite_sign_window_trade():
    base_off = lambda h: np.full(len(h), 0.2)  # noqa: E731
    trade = lambda h: np.where(np.isin(h, DAY_H), -0.05, 0.05)  # noqa: E731
    df = _df(*_base_and_seeds(base_off), _rows("B0", trade))
    v = verdict(df, "B0")
    assert v["checks"]["primary"]["pass"]
    assert not v["checks"]["windows_ALL"]["pass"]
    assert not v["finalist"]


def test_verdict_requires_seed_consistency():
    base_off = lambda h: np.full(len(h), 0.2)  # noqa: E731
    better = lambda h: np.full(len(h), 0.05)  # noqa: E731
    worse = lambda h: np.full(len(h), 0.4)  # noqa: E731
    parts = [*_base_and_seeds(base_off), _rows("C-live-prop", better), _rows("C-live-prop@noisy", better)]
    ok = verdict(_df(*parts, _rows("C-live-prop@s1", better), _rows("C-live-prop@s2", better)), "C-live-prop")
    assert ok["finalist"], ok["checks"]
    bad = verdict(_df(*parts, _rows("C-live-prop@s1", worse), _rows("C-live-prop@s2", better)), "C-live-prop")
    assert not bad["checks"]["seeds"]["pass"]
    assert not bad["finalist"]


def test_power_days_floor_and_monotone():
    base_off = lambda h: np.full(len(h), 0.2)  # noqa: E731
    rng = np.random.default_rng(3)
    noisy_better = lambda h: rng.normal(0.1, 0.3, len(h))  # noqa: E731
    df = _df(_rows("base", base_off), _rows("B0", noisy_better))
    n_half, n_full = power_days(df, "B0", shrink=0.5), power_days(df, "B0", shrink=1.0)
    assert n_half >= n_full >= 28


def test_add_c_arms_oracle_exact_on_complete_days():
    ts = pd.date_range("2025-11-01", periods=120 * 24, freq="h")
    temp = 5 + 5 * np.sin(np.arange(len(ts)) / 240)
    weather = pd.DataFrame({"timestamp": ts, "temp_c": temp, "sunshine_min": 0.0})
    energy = pd.DataFrame({"timestamp": ts, "gross_kwh": 0.5 + 0.05 * np.maximum(0, 15 - temp)})
    fold = Fold("f0", pd.Timestamp("2026-02-01"), pd.Timestamp("2026-02-05"))
    act = energy.set_index("timestamp")["gross_kwh"]
    rows = []
    for d in pd.date_range(fold.start, fold.end, freq="D"):
        a = act.reindex(pd.date_range(d, periods=24, freq="h"))
        r = _row(Arm("base"), fold, d, 18, True, a, a * 1.3)
        rows.append(r)
    out = add_c_arms(pd.DataFrame(rows), Inputs(energy, None), weather, [fold], holidays=())
    names = set(out["arm"])
    assert {"oracle", "C-live-prop", "C-drift-heat", "C-live-prop@noisy"} <= names
    assert out.loc[out["arm"] == "oracle", "mae"].max() == pytest.approx(0.0, abs=1e-9)
    # perfect linear world: the daily model pulls the 30 % overforecast down
    base_mae = out.loc[out["arm"] == "base", "mae"].mean()
    assert out.loc[out["arm"] == "C-live-prop", "mae"].mean() < base_mae
