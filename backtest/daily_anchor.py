"""Daily anchor for the two-tier arm C: a small ridge degree-day model of the daily total, and reconciliation of an
hourly forecast toward it (spec docs/superpowers/specs/2026-12-14-two-tier-daily-anchor-sim-design.md).

Only complete (24 h) heating days (daily mean T < 15 °C) train the model, and reconciliation leaves every other day
unchanged. The previous-7-day feature uses days up to D−2 only, so it is known at both lean origins (06:00 / 18:00
of D−1).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

HEAT_BASE_C = 15.0  # the model's hp_heating_degree cutoff (apps/energy_forecast/model.py)
MIN_FIT_DAYS = 10
HALF_LIFE_LIVE_DAYS = 90.0
HALF_LIFE_DRIFT_HEATING_DAYS = 30.0
MIN_SUM_KWH = 0.1
_COLS = ["hdh", "sun", "prev7", "holiday", *[f"dow_{i}" for i in range(7)]]


def _hdh(temps: np.ndarray) -> float:
    return float(np.maximum(0.0, HEAT_BASE_C - np.asarray(temps, dtype=float)).sum())


def daily_table(energy: pd.DataFrame, weather: pd.DataFrame, holidays: Iterable[date] = ()) -> pd.DataFrame:
    """One row per calendar day: kwh (NaN unless 24 hours), hdh, tmean, sun, dow, holiday, prev7."""
    e = energy.drop_duplicates("timestamp", keep="last").set_index("timestamp")["gross_kwh"]
    g = e.groupby(e.index.normalize())
    kwh = g.sum(min_count=1).where(g.count() == 24)
    w = weather.drop_duplicates("timestamp", keep="last").set_index("timestamp")
    wd = w.index.normalize()
    temp = w["temp_c"].astype(float)
    days = pd.date_range(min(kwh.index.min(), wd.min()), max(kwh.index.max(), wd.max()), freq="D")
    t = pd.DataFrame(index=days)
    t["kwh"] = kwh.reindex(days)
    t["hdh"] = np.maximum(0.0, HEAT_BASE_C - temp).groupby(wd).sum().reindex(days)
    t["tmean"] = temp.groupby(wd).mean().reindex(days)
    sun = w["sunshine_min"].astype(float) if "sunshine_min" in w else pd.Series(0.0, index=w.index)
    t["sun"] = sun.groupby(wd).sum().reindex(days)
    t["dow"] = days.dayofweek
    hol = set(holidays)
    t["holiday"] = [int(d.date() in hol) for d in days]
    t["prev7"] = t["kwh"].shift(2).rolling(7, min_periods=5).mean()
    return t


def _design(t: pd.DataFrame) -> pd.DataFrame:
    x = t[["hdh", "sun", "prev7", "holiday"]].astype(float).copy()
    for i in range(7):
        x[f"dow_{i}"] = (t["dow"].to_numpy() == i).astype(float)
    return x[_COLS]


@dataclass
class DailyModel:
    ridge: Ridge
    mu: pd.Series
    sd: pd.Series

    def predict(self, row: pd.Series, temps: np.ndarray, temp_offset: float = 0.0) -> float:
        """Daily total for the day described by *row*, with hdh recomputed from ``temps + temp_offset``."""
        r = row.copy()
        r["hdh"] = _hdh(np.asarray(temps, dtype=float) + temp_offset)
        x = _design(r.to_frame().T)
        if x.isna().any(axis=None):
            return float("nan")
        return float(self.ridge.predict(((x - self.mu) / self.sd).to_numpy())[0])


def fit_daily(table: pd.DataFrame, cutoff: pd.Timestamp, weighting: Literal["live", "drift"]) -> DailyModel | None:
    """Ridge on complete heating days before *cutoff*; None with fewer than MIN_FIT_DAYS such days."""
    cut = pd.Timestamp(cutoff).normalize()
    d = table[(table.index < cut) & (table["tmean"] < HEAT_BASE_C)]
    d = d[d["kwh"].notna() & d["prev7"].notna() & d["sun"].notna()]
    if len(d) < MIN_FIT_DAYS:
        return None
    if weighting == "live":
        age = (cut - d.index).days.to_numpy(dtype=float)
        w = 0.5 ** (age / HALF_LIFE_LIVE_DAYS)
    elif weighting == "drift":
        rank = np.arange(len(d))[::-1].astype(float)  # 0 = newest heating day
        w = 0.5 ** (rank / HALF_LIFE_DRIFT_HEATING_DAYS)
    else:
        raise ValueError(f"unknown weighting {weighting!r}")
    x = _design(d)
    mu, sd = x.mean(), x.std(ddof=0).replace(0.0, 1.0)
    ridge = Ridge(alpha=1.0).fit(((x - mu) / sd).to_numpy(), d["kwh"].to_numpy(dtype=float), sample_weight=w)
    return DailyModel(ridge, mu, sd)


def reconcile(
    pred_raw: np.ndarray, temps: np.ndarray, d_daily: float | None, w: float, mode: Literal["prop", "heat"]
) -> np.ndarray:
    """Move a 24 h forecast toward ``D* = w·d_daily + (1−w)·Σp``; unchanged when the anchor does not apply."""
    p = np.asarray(pred_raw, dtype=float)
    t = np.asarray(temps, dtype=float)
    if (
        d_daily is None
        or not np.isfinite(d_daily)
        or len(p) != 24
        or len(t) != 24
        or not np.isfinite(p).all()
        or not np.isfinite(t).all()
        or t.mean() >= HEAT_BASE_C
        or p.sum() <= MIN_SUM_KWH
    ):
        return p.copy()
    s = p.sum()
    target = w * d_daily + (1 - w) * s
    g = np.maximum(0.0, HEAT_BASE_C - t)
    if mode == "prop" or g.sum() <= 0:
        return p * target / s
    if mode == "heat":
        return np.maximum(0.0, p + (target - s) * g / g.sum())
    raise ValueError(f"unknown mode {mode!r}")


def noise_offset(day: pd.Timestamp, origin: int, sigma: float = 1.2) -> float:
    """Deterministic per-(day, origin) temperature offset ~ N(0, sigma) for the weather-noise control."""
    return float(np.random.default_rng([pd.Timestamp(day).toordinal(), int(origin)]).normal(0.0, sigma))
