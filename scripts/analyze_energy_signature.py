#!/usr/bin/env python3
"""Weather-adjusted consumption comparison (energy signature) on data/ pulled by pull_ha_data.py.

Stage 0 of docs/superpowers/specs/2026-12-01-energy-insights-vision.md: fits daily kWh = a + b·HDD on a
reference window and compares the current window's actual consumption with what that signature expects at
the current window's weather — week over week, month over month and year over year, for the total and for
the metered components (heating, DHW, appliances, rest).

Usage:
  python scripts/analyze_energy_signature.py [--data-dir DIR] [--end YYYY-MM-DD] [--walk] [--fetch-tail]
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

COMPONENTS = ("heating", "dhw", "appliances")
KWH_COLS = ("total_kwh", "heating_kwh", "dhw_kwh", "appliances_kwh", "rest_kwh")
MIN_REF_DAYS = 10  # fewer reference days → no signature
MIN_HEATING_DAYS = 5  # reference days with hdd > 0.5 needed to fit a slope
MIN_HDD_STD = 1.0  # reference hdd spread needed to fit a slope
MIN_CUR_COVERAGE = 0.7  # share of current-window calendar days that must have data


# ── Daily frame ───────────────────────────────────────────────────────────────


def build_daily(
    energy: pd.DataFrame,
    weather: pd.DataFrame,
    components: dict[str, pd.DataFrame | None],
    hdd_base: float = 15.0,
    min_hours: int = 20,
) -> pd.DataFrame:
    """Per-day kWh (total + components), heating degree-days and mean temperature.

    *energy* is the live baseline target (EV and appliances removed); appliances are added back into
    ``total_kwh``. Component hours are restricted to the target's hours so both scale alike. A component is
    NaN on days before its first timestamp. Days with fewer than *min_hours* target hours are dropped; the
    rest are scaled to 24 h.
    """
    e = energy[["timestamp", "gross_kwh"]].copy()
    e["timestamp"] = pd.to_datetime(e["timestamp"])
    e["date"] = e["timestamp"].dt.normalize()
    out = e.groupby("date").agg(hours=("gross_kwh", "size"), gross=("gross_kwh", "sum"))

    for name in COMPONENTS:
        col = f"{name}_kwh"
        df = components.get(name)
        if df is None or df.empty:
            out[col] = np.nan
            continue
        c = df[["timestamp", "kwh"]].copy()
        c["timestamp"] = pd.to_datetime(c["timestamp"])
        first = c["timestamp"].min().normalize()
        c = c[c["timestamp"].isin(e["timestamp"])]
        daily = c.groupby(c["timestamp"].dt.normalize())["kwh"].sum().reindex(out.index).fillna(0.0)
        daily[out.index < first] = np.nan
        out[col] = daily

    out["total_kwh"] = out["gross"] + out["appliances_kwh"].fillna(0.0)
    out["rest_kwh"] = out["total_kwh"] - out["heating_kwh"] - out["dhw_kwh"] - out["appliances_kwh"]

    w = weather[["timestamp", "temp_c"]].copy()
    w["timestamp"] = pd.to_datetime(w["timestamp"])
    w["hdd"] = np.maximum(0.0, hdd_base - w["temp_c"])
    wd = w.groupby(w["timestamp"].dt.normalize()).agg(hdd=("hdd", "mean"), temp_mean=("temp_c", "mean"))
    out = out.join(wd, how="inner")

    out = out[out["hours"] >= min_hours].copy()
    scale = 24.0 / out["hours"]
    for col in KWH_COLS:
        out[col] = out[col] * scale
    out.index.name = "date"
    return out[[*KWH_COLS, "hdd", "temp_mean", "hours"]]


# ── Energy signature ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Signature:
    intercept: float
    slope: float
    cov: np.ndarray  # 2×2 covariance of (intercept, slope)
    resid_var: float
    n: int
    hdd_min: float
    hdd_max: float
    slope_fitted: bool


def fit_signature(daily: pd.DataFrame, col: str) -> Signature | None:
    """OLS ``col = a + b·hdd``; intercept-only when the reference has too little heating signal."""
    d = daily[[col, "hdd"]].dropna()
    n = len(d)
    if n < MIN_REF_DAYS:
        return None
    y = d[col].to_numpy(float)
    hdd = d["hdd"].to_numpy(float)
    slope_fitted = bool((hdd > 0.5).sum() >= MIN_HEATING_DAYS and hdd.std() >= MIN_HDD_STD)
    if slope_fitted:
        X = np.column_stack([np.ones(n), hdd])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid_var = float(((y - X @ beta) ** 2).sum() / (n - 2))
        cov = resid_var * np.linalg.inv(X.T @ X)
        a, b = float(beta[0]), float(beta[1])
    else:
        a, b = float(y.mean()), 0.0
        resid_var = float(y.var(ddof=1))
        cov = np.array([[resid_var / n, 0.0], [0.0, 0.0]])
    return Signature(a, b, cov, resid_var, n, float(hdd.min()), float(hdd.max()), slope_fitted)


@dataclass(frozen=True)
class Comparison:
    col: str
    actual_kwh: float
    expected_kwh: float
    delta_pct: float
    ci_low_pct: float
    ci_high_pct: float
    raw_delta_pct: float
    temp_mean_cur: float
    temp_mean_ref: float
    n_cur: int
    n_ref: int
    extrapolated: bool
    signature: Signature

    def significant(self, min_effect_pct: float = 5.0) -> bool:
        excludes_zero = self.ci_low_pct > 0 or self.ci_high_pct < 0
        return excludes_zero and abs(self.delta_pct) >= min_effect_pct


def compare(
    daily: pd.DataFrame,
    col: str,
    current: tuple[pd.Timestamp, pd.Timestamp],
    reference: tuple[pd.Timestamp, pd.Timestamp],
    z: float = 1.645,
) -> Comparison | None:
    """Current window's actual ``col`` vs what the reference window's signature expects at current weather."""
    cur = daily.loc[current[0] : current[1]].dropna(subset=[col])
    ref = daily.loc[reference[0] : reference[1]].dropna(subset=[col])
    window_days = (current[1] - current[0]).days + 1
    if len(cur) < MIN_CUR_COVERAGE * window_days:
        return None
    s = fit_signature(ref, col)
    if s is None:
        return None
    X = np.column_stack([np.ones(len(cur)), cur["hdd"].to_numpy(float)])
    expected = float((X @ np.array([s.intercept, s.slope])).sum())
    if expected <= 0:
        return None
    actual = float(cur[col].sum())
    x_sum = X.sum(axis=0)
    sd = float(np.sqrt(len(cur) * s.resid_var + x_sum @ s.cov @ x_sum))
    diff = actual - expected
    hdd_cur = float(cur["hdd"].mean())
    return Comparison(
        col=col,
        actual_kwh=actual,
        expected_kwh=expected,
        delta_pct=100 * diff / expected,
        ci_low_pct=100 * (diff - z * sd) / expected,
        ci_high_pct=100 * (diff + z * sd) / expected,
        raw_delta_pct=100 * (cur[col].mean() / ref[col].mean() - 1),
        temp_mean_cur=float(cur["temp_mean"].mean()),
        temp_mean_ref=float(ref["temp_mean"].mean()),
        n_cur=len(cur),
        n_ref=s.n,
        extrapolated=not (s.hdd_min <= hdd_cur <= s.hdd_max),
        signature=s,
    )
