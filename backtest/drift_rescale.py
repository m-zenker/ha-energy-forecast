"""ROADMAP #131: rescale the heating part of history before an automatically detected change (backtest arm).

Generic form of the ``rescale`` arm, which uses a hard-coded date. A house change (insulation, a new heat pump, a new
heating curve) leaves history whose heating load no longer fits. Here the change is found in the data:

1. Daily frame of complete (>= 22 h), non-EV days: heating excess = day kWh minus the warm-day (>= 15 degC) median,
   heating degree-days HDD = max(0, 15 - T), sunshine hours.
2. Over the heating days (T < 15 degC), every split with >= ``MIN_SEGMENT`` days on each side is tried. The days
   before it fit ``excess = a*HDD + b*HDD*sun_h`` (the sunshine term keeps spring's lower heating per degree from
   reading as a change); the days after it are that fit times one factor. The split with the lowest squared error
   wins.
3. It is applied only when the factor is at least ``MIN_EFFECT`` away from 1 and the day-bootstrap 95 % CI of the
   factor excludes 1; the factor is clipped to ``FACTOR_BOUNDS``.
4. On heating days before the split, only the hourly load above the warm-day hour-of-day profile is scaled, so base
   load and the daytime profile stay as they were.

No date or threshold is fitted to one house. Uses only the data passed in, so a frame cut at a cutoff cannot leak.

**Evaluated 2026-12-01: fails the no-harm requirement; not a candidate.** On the real history the split lands on
2026-02-18 (late winter to spring) with factor 0.71-0.76 at every cutoff from 2026-05-07 on, months before the
September insulation, and the September change is never found. Adding HDD**2 (COP falls with cold) left the false
split in place (factor 0.78-0.83). The seasonal shape of heating per degree is not captured by HDD and sunshine. A
Jan-Mar no-harm walk-forward cannot show this: the detector needs warm days and stays off until May.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

HEAT_LIMIT_C = 15.0
MIN_DAY_HOURS = 22
MIN_SEGMENT = 14  # heating days on each side of a split
MIN_EFFECT = 0.15
FACTOR_BOUNDS = (0.5, 2.0)
N_BOOT = 400


@dataclass(frozen=True)
class Change:
    applied: bool
    split: pd.Timestamp | None = None
    factor: float = 1.0
    ci: tuple[float, float] | None = None
    reason: str = ""


def _hourly(kw: dict) -> pd.DataFrame:
    e = kw["energy_df"]
    w = kw["weather_df"]
    h = pd.DataFrame({"y": e["gross_kwh"].to_numpy(dtype=float)}, index=pd.DatetimeIndex(e["timestamp"]))
    h = h[~h.index.duplicated()]
    wt = w.set_index(pd.DatetimeIndex(w["timestamp"]))
    wt = wt[~wt.index.duplicated()]
    h["t"] = wt["temp_c"].reindex(h.index)
    h["sun"] = (wt["sunshine_min"] if "sunshine_min" in wt else pd.Series(0.0, index=wt.index)).reindex(h.index)
    return h


def _ev_days(kw: dict) -> set:
    ev = kw.get("ev_df")
    if ev is None or len(ev) == 0:
        return set()
    return set(pd.to_datetime(ev.loc[ev["gross_kwh"] > 0, "timestamp"]).dt.normalize())


def _daily(h: pd.DataFrame, ev_days: set) -> pd.DataFrame:
    g = h.groupby(h.index.normalize())
    d = pd.DataFrame({"kwh": g["y"].sum(), "n": g["y"].count(), "t": g["t"].mean(), "sun_h": g["sun"].sum() / 60.0})
    return d[(d["n"] >= MIN_DAY_HOURS) & ~d.index.isin(ev_days)].dropna(subset=["t"])


def _fit(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    return coef


def detect_change(kw: dict) -> Change:
    """Most likely single change of heating per degree in *kw*'s history, and whether it is clear enough to apply."""
    h = _hourly(kw)
    d = _daily(h, _ev_days(kw))
    warm = d.loc[d["t"] >= HEAT_LIMIT_C, "kwh"]
    heat = d[d["t"] < HEAT_LIMIT_C].sort_index()
    if warm.empty or len(heat) < 2 * MIN_SEGMENT:
        return Change(False, reason="too little warm or heating history")
    hdd = (HEAT_LIMIT_C - heat["t"]).to_numpy()
    x = np.column_stack([hdd, hdd * heat["sun_h"].to_numpy()])
    y = (heat["kwh"] - float(warm.median())).to_numpy()
    best = None
    for k in range(MIN_SEGMENT, len(heat) - MIN_SEGMENT + 1):
        coef = _fit(x[:k], y[:k])
        pred = x @ coef
        pre_sse = float(((y[:k] - pred[:k]) ** 2).sum())
        denom = float((pred[k:] ** 2).sum())
        if denom <= 0:
            continue
        f = float((pred[k:] * y[k:]).sum() / denom)  # least-squares factor for the days after the split
        sse = pre_sse + float(((y[k:] - f * pred[k:]) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, k, f, pred)
    if best is None:
        return Change(False, reason="no usable split")
    _, k, f, pred = best
    split = heat.index[k]
    rng = np.random.default_rng(0)
    post_y, post_p = y[k:], pred[k:]
    idx = rng.integers(0, len(post_y), (N_BOOT, len(post_y)))
    num, den = (post_p[idx] * post_y[idx]).sum(axis=1), (post_p[idx] ** 2).sum(axis=1)
    boot = num[den > 0] / den[den > 0]
    ci = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))
    factor = float(np.clip(f, *FACTOR_BOUNDS))
    clear = abs(f - 1.0) >= MIN_EFFECT and not (ci[0] <= 1.0 <= ci[1])
    return Change(clear, split, factor if clear else 1.0, ci, "" if clear else "change not clear")


def rescale_auto(kw: dict) -> pd.DataFrame:
    """``energy_df`` with the heating excess of heating days before a detected change scaled to the newer level."""
    ch = detect_change(kw)
    energy = kw["energy_df"]
    if not ch.applied:
        return energy
    h = _hourly(kw)
    day_t = h["t"].groupby(h.index.normalize()).transform("mean")
    warm = h[day_t >= HEAT_LIMIT_C]
    profile = warm["y"].groupby(warm.index.hour).median().reindex(range(24))
    profile = profile.fillna(float(warm["y"].median()))
    ts = pd.DatetimeIndex(energy["timestamp"])
    t_day = day_t.groupby(day_t.index.normalize()).first().reindex(ts.normalize()).to_numpy()
    base = profile.reindex(ts.hour).to_numpy()
    y = energy["gross_kwh"].to_numpy(dtype=float)
    scale = (ts < ch.split) & (t_day < HEAT_LIMIT_C)
    excess = y - base
    new = np.where(scale & (excess > 0), base + ch.factor * excess, y)
    out = energy.copy()
    out["gross_kwh"] = new
    return out
