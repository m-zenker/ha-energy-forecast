#!/usr/bin/env python3
"""Weather-adjusted consumption comparison (energy signature) on data/ pulled by pull_ha_data.py.

Stage 0 of docs/superpowers/specs/2026-12-01-energy-insights-vision.md: fits daily kWh = a + b·HDD on a
reference window and compares the current window's actual consumption with what that signature expects at
the current window's weather — week over week, month over month and year over year, for the total and for
the metered components (heating, DHW, appliances, rest).

Usage:
  python scripts/analyze_energy_signature.py [--data-dir DIR] [--end YYYY-MM-DD] [--walk] [--fetch-tail]
                                             [--fetch-ha-stats] [--digest DAYS]

Weekly PM run: --fetch-tail --fetch-ha-stats --digest 7 prints what the queue would have shown in the last 7 days.

--fetch-ha-stats reads (read-only) HA long-term statistics of the heat pump's lifetime heat and electricity
counters into DATA_DIR/kermi_hourly_stats.csv (needs EM_HA_TOKEN); the daily heating COP is derived from it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/ helpers; works under `python -I`
import _share  # noqa: E402

DEFAULT_DATA = _share.default_data_dir()  # the main checkout's data/, also from a worktree

SCRIPT_META = {
    "lifecycle": "score",
    "purpose": "energy-insights shadow: weather-adjusted consumption signature and weekly digest",
    "reads": "--data-dir CSVs; HA websocket statistics (--fetch-ha-stats); Open-Meteo (--fetch-tail)",
    "writes": "<data-dir>/kermi_hourly_stats.csv",
    "creds": ["EM_HA_TOKEN (only --fetch-ha-stats)"],
    "live_writes": False,
    "cadence": "weekly (/pm A.9)",
}

COMPONENTS = ("heating", "dhw", "appliances")
KWH_COLS = ("total_kwh", "heating_kwh", "dhw_kwh", "appliances_kwh", "rest_kwh")
MIN_REF_DAYS = 10  # fewer reference days → no signature
MIN_HEATING_DAYS = 5  # reference days with hdd > 0.5 needed to fit a slope
MIN_HDD_STD = 1.0  # reference hdd spread needed to fit a slope
MIN_CUR_COVERAGE = 0.7  # share of current-window calendar days that must have data
MIN_EXPECTED_KWH_PER_DAY = 0.5  # below this a % change is meaningless (e.g. heating in late summer)
DENSE_COMPONENTS = ("heating", "dhw")  # meters with a row every hour: a missing hour is a gap, not 0 kWh
HDD_HALFLIFE_DAYS = 2.0  # building thermal mass: consumption follows a ~2-day smoothed HDD (stage-0b experiment)
CAL_MIN_PAST = 30  # past comparisons of the same kind/col needed before calibration
CAL_GAP_DAYS = 28  # calibration only uses comparisons ending ≥ this many days earlier (no window overlap)
CAL_BAND = (5.0, 95.0)  # an insight lies outside this percentile band of past calibrated residuals
RECORD_MIN_DAYS = 60  # a record scope needs at least this many days of data
HEATING_TEMP_C = 12.0  # a window with a lower mean temperature counts as heating season (calibration regime)
NIGHT_HOURS = (1, 2, 3, 4)  # hours whose non-heating, non-DHW load defines the night-time base load
SPC_BASE_DAYS = 56  # SPC baseline: 8 weeks before the monitored run
SPC_RUN = 8  # monitored days (Western Electric run rule: 8 in a row on one side)
SPC_TREND = 6  # Nelson rule 3: 6 points steadily rising/falling
SPC_MIN_BASE = 40  # baseline days with data needed for control limits
SPC_COLS = (
    "total_kwh",
    "heating_kwh",
    "dhw_kwh",
    "rest_kwh",
    "base_w",
    "cop",
)  # appliances: event-driven, not a process
# Columns monitored against their own mean instead of a signature (none at present).
NO_WEATHER_COLS: tuple[str, ...] = ()
# SPC predictor per column (default smoothed HDD). Night base load includes the heating circulation pump, which is
# not on the heating sub-meter: it follows heating operation, not the weather (heating nights +20-70 W; HDD as
# predictor left 4 false autumn alerts, heating energy none — owner hint 2026-12-02).
SPC_PREDICTOR = {"base_w": "heating_kwh", "cop": "temp_mean"}
# Heating COP exists on heating-only days (sparse, ~1 in 3 in season) and its curve against the outdoor
# temperature is a property of the heat pump, stable across seasons: baseline = all earlier days (None).
SPC_BASE_DAYS_BY_COL: dict[str, int | None] = {"cop": None}
SPC_MIN_BASE_BY_COL = {"cop": 20}
HA_URL = "ws://homeassistant:8123/api/websocket"
KERMI_STATS_CSV = "kermi_hourly_stats.csv"
KERMI_STATS = {  # HA statistic id → column
    "sensor.em_kermi_bridge_kermi_lifetime_heat": "heat_kwh",
    "sensor.em_kermi_bridge_kermi_lifetime_electricity": "elec_kwh",
}
COP_MIN_HOURS = 6  # heating-only hours a day needs for a daily COP
COP_MIN_ELEC_KWH = 1.5
COP_HEATING_HOUR_KWH = 0.2  # an hour counts as heating with at least this much heating electricity …
COP_DHW_HOUR_KWH = 0.02  # … and no more hot-water electricity than this
RECORD_COLS = (*KWH_COLS, "base_w")
SHELF_DAYS = {
    "record": 1,
    "spc": 1,
    "week": 1,
    "month": 7,
    "year": 14,
    "cal_week": 1,
    "cal_month": 7,
    "cal_mtd": 1,
}  # short-term: ≤ 1 day late (vision)
COOLDOWN_DAYS = {"record": 7, "spc": 7, "week": 7, "month": 14, "year": 28, "cal_week": 0, "cal_month": 0, "cal_mtd": 7}
# owner verdict 2026-12-02: month so far and records of one kind at most once a week; a daily/weekly record is
# held up to HOLD_DAYS so that a streak of records ("lowest day so far this year" three days running) is shown
# once, as its latest — this deliberately relaxes the vision's "≤ 1 day late" for records to ≤ 3 days
# (2 days held + 1 day shelf life).
HOLD_DAYS = {"record": 2}
SIGNLESS_COOLDOWN = ("cal_mtd",)  # one "month so far" a week, whether it says more or less
PRIORITY = {
    "record": 3.0,
    "spc": 2.5,
    "week": 2.0,
    "month": 1.0,
    "year": 1.0,
    "cal_month": 0.8,
    "cal_week": 0.7,
    "cal_mtd": 0.6,
}
TRIVIAL_RECORD_PRIORITY = 0.5  # records that only fill quiet days and age out otherwise (owner 2026-12-02)
HEADLINE_RECORD_COLS = ("total_kwh", "heating_kwh")  # with lifetime/365-day scope: top priority; all else trivial
MTD_MIN_DAYS = 7  # month-to-date comparison from this day of the month on
MTD_MIN_CHANGE_PCT = 5.0  # smaller month-to-date changes are not worth a message
CAL_COVERAGE = 0.85  # calendar week/month comparison needs data on this share of each period's days
# Known structural breaks: no comparison window, SPC baseline, record scope or calendar comparison spans one.
# 2026-07-26: battery starts covering the night — inverter low-power loss (~0.12 kWh/h while discharging,
# ha-energy-manager memory project_baseline_scorer) lifts night base load by ~100 W and the total with it.
KNOWN_BREAKS = (pd.Timestamp("2026-07-26"),)
BREAK_COLS = ("total_kwh", "rest_kwh", "base_w")  # the loss is in the house total; sub-meters do not see it
HEATING_CSV = "sub_em_kermi_bridge_kermi_electricity_heating.csv"
DHW_CSV = "sub_em_kermi_bridge_kermi_electricity_dhw.csv"
KINDS = ("week", "month", "year")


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
    NaN on days before its first timestamp; a dense component (row every hour) is also NaN on days where it lacks any of
    the target's hours. Sparse components (appliances) treat missing hours as 0 kWh. Days with fewer than
    *min_hours* target hours are dropped; the rest are scaled to 24 h. ``base_w`` is the mean non-heating,
    non-DHW load over :data:`NIGHT_HOURS` in W (NaN unless every night hour and both dense meters are present).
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
        first = c["timestamp"].min().normalize()  # dense meters starting mid-day are caught by the gap rule below
        c = c[c["timestamp"].isin(e["timestamp"])]
        grouped = c.groupby(c["timestamp"].dt.normalize())["kwh"]
        daily = grouped.sum().reindex(out.index).fillna(0.0)
        daily[out.index < first] = np.nan
        if name in DENSE_COMPONENTS:
            daily[grouped.size().reindex(out.index).fillna(0) < out["hours"]] = np.nan
        out[col] = daily

    out["base_w"] = _night_base_w(e, components).reindex(out.index)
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
    cal = out["hdd"].asfreq("D").interpolate(limit=3)
    out["hdd_s"] = cal.ewm(halflife=HDD_HALFLIFE_DAYS, min_periods=1).mean().reindex(out.index)
    return out[[*KWH_COLS, "base_w", "hdd", "hdd_s", "temp_mean", "hours"]]


def _night_base_w(e: pd.DataFrame, components: dict[str, pd.DataFrame | None]) -> pd.Series:
    """Mean W over the night hours of gross − heating − DHW (appliances are already out of gross)."""
    night = e[e["timestamp"].dt.hour.isin(NIGHT_HOURS)].set_index("timestamp")
    rest = night["gross_kwh"].astype(float)
    for name in DENSE_COMPONENTS:
        df = components.get(name)
        if df is None or df.empty:
            return pd.Series(np.nan, index=pd.DatetimeIndex([], name="date"), dtype=float)
        c = df.assign(timestamp=pd.to_datetime(df["timestamp"])).groupby("timestamp")["kwh"].sum()
        rest = rest - c.reindex(rest.index)  # missing meter hour → NaN → the night is dropped below
    g = rest.groupby(night["date"])
    full = g.count() == len(NIGHT_HOURS)
    return (1000.0 * g.mean())[full]


def _col_breaks(col: str, breaks) -> tuple:
    """Breaks that affect *col* (:data:`BREAK_COLS`); sub-metered heating/DHW/appliances are unaffected."""
    return tuple(breaks) if col in BREAK_COLS else ()


def _spans_break(start: pd.Timestamp, end: pd.Timestamp, breaks) -> bool:
    """True when a break day lies in (start, end]: data before and after it are not comparable."""
    return any(start < b <= end for b in breaks)


def _after_last_break(start: pd.Timestamp, end: pd.Timestamp, breaks) -> pd.Timestamp:
    """*start* moved forward to the last break in (start, end], if any."""
    return max([start, *[b for b in breaks if start < b <= end]])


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


def t_quantile(p: float, dof: int) -> float:
    """Student-t quantile via the Cornish-Fisher expansion (no scipy); error < 0.002 for dof ≥ 5."""
    z = NormalDist().inv_cdf(p)
    v = max(dof, 1)
    return (
        z
        + (z**3 + z) / (4 * v)
        + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * v**2)
        + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * v**3)
    )


def fit_signature(daily: pd.DataFrame, col: str, xcol: str = "hdd_s") -> Signature | None:
    """OLS ``col = a + b·x`` (x = smoothed HDD); intercept-only when the reference has too little heating signal."""
    d = daily[[col, xcol]].rename(columns={xcol: "hdd"}).dropna()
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
    z: float | None = None,
    xcol: str = "hdd_s",
    breaks=(),
) -> Comparison | None:
    """Current window's actual ``col`` vs what the reference window's signature expects at current weather.
    None when a known break lies between the reference start and the current end."""
    breaks = _col_breaks(col, breaks)
    if _spans_break(min(reference[0], current[0]), max(reference[1], current[1]), breaks):
        return None
    cur = daily.loc[current[0] : current[1]].dropna(subset=[col, xcol])
    ref = daily.loc[reference[0] : reference[1]].dropna(subset=[col, xcol])
    window_days = (current[1] - current[0]).days + 1
    if len(cur) < MIN_CUR_COVERAGE * window_days:
        return None
    s = fit_signature(ref, col, xcol)
    if s is None:
        return None
    if z is None:
        z = t_quantile(0.95, s.n - (2 if s.slope_fitted else 1))
    X = np.column_stack([np.ones(len(cur)), cur[xcol].to_numpy(float)])
    expected = float((X @ np.array([s.intercept, s.slope])).sum())
    if expected < MIN_EXPECTED_KWH_PER_DAY * len(cur):
        return None
    actual = float(cur[col].sum())
    x_sum = X.sum(axis=0)
    sd = float(np.sqrt(len(cur) * s.resid_var + x_sum @ s.cov @ x_sum))
    diff = actual - expected
    hdd_cur = float(cur[xcol].mean())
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


# ── Windows, sentences, walk ──────────────────────────────────────────────────

Window = tuple[pd.Timestamp, pd.Timestamp]


def windows(end: pd.Timestamp) -> dict[str, tuple[Window, Window]]:
    """(current, reference) per kind, all inclusive and weekday-aligned (year shift = 364 days)."""
    d = lambda n: end - pd.Timedelta(days=n)  # noqa: E731
    return {
        "week": ((d(6), end), (d(34), d(7))),
        "month": ((d(27), end), (d(55), d(28))),
        "year": ((d(27), end), (d(405), d(350))),
    }


def _label(col: str) -> str:
    if col == "base_w":
        return "night-time base load"
    if col == "cop":
        return "heat-pump efficiency"
    return "energy" if col == "total_kwh" else f"{col.removesuffix('_kwh')} energy"


def render(kind: str, comp: Comparison, min_effect_pct: float = 5.0) -> str | None:
    """One plain sentence for a significant comparison, else None."""
    if not comp.significant(min_effect_pct):
        return None
    label = _label(comp.col)
    direction = "more" if comp.delta_pct > 0 else "less"
    temps = f"({comp.temp_mean_cur:.1f} °C vs {comp.temp_mean_ref:.1f} °C)"
    delta = f"{abs(comp.delta_pct):.0f}%"
    if kind == "week":
        text = (
            f"Last 7 days: {delta} {direction} {label} than your previous 4 weeks would predict"
            f" at this weather {temps}."
        )
    elif kind == "month":
        text = (
            f"Last 4 weeks: {delta} {direction} {label} than the 4 weeks before would predict at this weather {temps}."
        )
    elif np.sign(comp.raw_delta_pct) != np.sign(comp.delta_pct):
        raw_dir = "more" if comp.raw_delta_pct > 0 else "less"
        dt = comp.temp_mean_cur - comp.temp_mean_ref
        warmer = "warmer" if dt > 0 else "colder"
        text = (
            f"Compared with a year ago you used {abs(comp.raw_delta_pct):.0f}% {raw_dir} {label}, but it was "
            f"{abs(dt):.1f} °C {warmer} — weather-adjusted that is {delta} {direction}."
        )
    else:
        text = f"Last 4 weeks: {delta} {direction} {label} than a year ago, weather-adjusted {temps}."
    if comp.extrapolated:
        text = text[:-1] + " (outside the reference temperature range — rough)."
    return text


def walk(daily: pd.DataFrame, cols: list[str], min_effect_pct: float = 5.0, breaks=()) -> pd.DataFrame:
    """Every end date × kind × col that yields a comparison, with its significance."""
    rows = []
    for end in daily.index:
        for kind, (cur, ref) in windows(end).items():
            for col in cols:
                c = compare(daily, col, cur, ref, breaks=breaks)
                if c is None:
                    continue
                rows.append(
                    dict(
                        end=end,
                        kind=kind,
                        col=col,
                        delta_pct=c.delta_pct,
                        ci_low_pct=c.ci_low_pct,
                        ci_high_pct=c.ci_high_pct,
                        significant=c.significant(min_effect_pct),
                        extrapolated=c.extrapolated,
                        dT=c.temp_mean_cur - c.temp_mean_ref,
                        actual_kwh=c.actual_kwh,
                        temp_mean_cur=c.temp_mean_cur,
                        temp_mean_ref=c.temp_mean_ref,
                    )
                )
    cols_out = [
        "end",
        "kind",
        "col",
        "delta_pct",
        "ci_low_pct",
        "ci_high_pct",
        "significant",
        "extrapolated",
        "dT",
        "actual_kwh",
        "temp_mean_cur",
        "temp_mean_ref",
    ]
    return pd.DataFrame(rows, columns=cols_out)


def calibrate(
    w: pd.DataFrame,
    min_past: int = CAL_MIN_PAST,
    gap_days: int = CAL_GAP_DAYS,
    band: tuple[float, float] = CAL_BAND,
    min_effect_pct: float = 5.0,
) -> pd.DataFrame:
    """Remove the method's own weather/season bias using its track record.

    Per (kind, col), past deltas (ending ≥ *gap_days* earlier) are regressed on the temperature difference
    dT; ``adj_delta_pct`` is the current change relative to that "usual" change, as a ratio
    ``(1 + delta) / (1 + usual) − 1`` (never below −100 %). ``cal_significant`` when the residual lies outside
    the *band* percentiles of past residuals, ``|adj| ≥ min_effect_pct`` and, when the walk carries intervals,
    ``|adj|`` exceeds the comparison's own interval half-width (noisy components stay quiet) and the comparison is
    not extrapolated. Rows whose dT lies outside the pool's dT range stay uncalibrated. Trailing only, so
    a walk replays what a live system would have known. When the walk carries window temperatures, season
    transitions (heating season, mean < :data:`HEATING_TEMP_C`, starting or ending between reference and current
    window) form their own pools, so a heating-season onset is never judged against a summer track record;
    rows within one season share a pool (splitting summer from winter starved the pools and worsened the bias).
    """
    w = w.sort_values("end").reset_index(drop=True).copy()
    if {"temp_mean_cur", "temp_mean_ref"} <= set(w.columns):
        regime = (w["temp_mean_cur"] < HEATING_TEMP_C).astype(int) - (w["temp_mean_ref"] < HEATING_TEMP_C)
    else:
        regime = pd.Series(0, index=w.index)
    w["adj_delta_pct"] = np.nan
    w["calibrated"] = False
    w["cal_significant"] = False
    gap = pd.Timedelta(days=gap_days)
    has_ci = {"ci_low_pct", "ci_high_pct"} <= set(w.columns)
    extrap = w["extrapolated"].astype(bool) if "extrapolated" in w.columns else pd.Series(False, index=w.index)
    half = (w["ci_high_pct"] - w["ci_low_pct"]) / 2 if has_ci else pd.Series(0.0, index=w.index)
    for _, g in w.groupby([w["kind"], w["col"], regime]):
        ends, dts, deltas = g["end"].to_numpy(), g["dT"].to_numpy(float), g["delta_pct"].to_numpy(float)
        for pos, i in enumerate(g.index):
            past = ends <= ends[pos] - gap
            if past.sum() < min_past:
                continue
            if not (dts[past].min() <= dts[pos] <= dts[past].max()):
                continue  # the "usual" change would be extrapolated (stage 0c: +75 % alerts from −39 % "usual")
            X = np.column_stack([np.ones(past.sum()), dts[past]])
            beta, *_ = np.linalg.lstsq(X, deltas[past], rcond=None)
            lo, hi = np.percentile(deltas[past] - X @ beta, band)
            resid = deltas[pos] - (beta[0] + beta[1] * dts[pos])
            usual = max(beta[0] + beta[1] * dts[pos], -99.0)
            adj = 100 * ((1 + deltas[pos] / 100) / (1 + usual / 100) - 1)
            w.loc[i, ["adj_delta_pct", "calibrated"]] = [adj, True]
            beyond_noise = abs(adj) > half[i]
            outside = resid < lo or resid > hi
            ok = outside and abs(adj) >= min_effect_pct and beyond_noise and not extrap[i]
            w.loc[i, "cal_significant"] = bool(ok)
    return w


@dataclass(frozen=True)
class Record:
    col: str
    date: pd.Timestamp
    value: float
    high: bool
    scope: str  # "lifetime" | "365d" | "year"
    days: int = 1  # 1 = single day, 7 = the 7 days ending on *date*
    since: pd.Timestamp | None = None  # scope cut short by a known break: "since <date>"


_SCOPE_TEXT = {"lifetime": "since recording began", "365d": "in the last 365 days", "year": "so far this year"}


def find_records(daily: pd.DataFrame, end: pd.Timestamp, cols: list[str], days: int = 1, breaks=()) -> list[Record]:
    """Highest/lowest day (or *days*-day sum) per scope for *end*; mature scopes only, the
    widest scope with a record reported. Lifetime/365-day scopes need a full year
    of data (else every cold day of the first winter
    is a "lifetime" record); calendar-year scopes need :data:`RECORD_MIN_DAYS`. Multi-day sums need every day.
    Every scope starts no earlier than the last known break."""
    scopes = {
        "lifetime": daily.index.min(),
        "365d": end - pd.Timedelta(days=364),
        "year": pd.Timestamp(year=end.year, month=1, day=1),
    }
    out: list[Record] = []
    for col in cols:
        cut = {k: _after_last_break(v, end, _col_breaks(col, breaks)) for k, v in scopes.items()}
        series = daily[col] if days == 1 else daily[col].asfreq("D").rolling(days, min_periods=days).sum()
        if end not in series.index or pd.isna(series.at[end]):
            continue
        v = float(series.at[end])
        seen_starts: set[pd.Timestamp] = set()
        for scope, start in cut.items():
            since = start if start != scopes[scope] else None
            s = series.loc[start:end].dropna()
            if len(s) < RECORD_MIN_DAYS or s.index.min() in seen_starts:
                continue
            if scope != "year" and (s.index.max() - s.index.min()).days < 364:
                continue  # a lifetime/365-day record needs every season once (heating meter: first winter)
            seen_starts.add(s.index.min())
            first = daily[col].loc[start:end].first_valid_index()
            if since is None and scope == "year" and first > start + pd.Timedelta(days=7):
                since = first  # meter started mid-year: "so far this year" would claim months it never saw
            others = s.drop(end)
            if v > others.max():
                out.append(Record(col, end, v, True, scope, days, since))
            elif v < others.min():
                out.append(Record(col, end, v, False, scope, days, since))
            else:
                continue
            break  # widest scope only: a lifetime record implies the 365-day and calendar-year ones
    return out


def render_record(r: Record) -> str:
    kind = "highest" if r.high else "lowest"
    scope = f"since {r.since:%Y-%m-%d}" if r.since is not None else _SCOPE_TEXT[r.scope]
    if r.col == "base_w":
        return f"Night-time base load on {r.date:%Y-%m-%d} was your {kind} {scope} ({r.value:.0f} W)."
    if r.days > 1:
        return (
            f"The last {r.days} days (to {r.date:%Y-%m-%d}) were your {kind} {_label(r.col)} week"
            f" {scope} ({r.value:.1f} kWh)."
        )
    return f"On {r.date:%Y-%m-%d} you had your {kind} {_label(r.col)} day {scope} ({r.value:.1f} kWh)."


def simulate_queue(insights: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Show at most one insight per day: newest replaces older of the same kind/col, short shelf life for
    short-term kinds, highest priority first, no repeat of the same kind/col/sign within its cooldown."""
    queue: dict[tuple[str, str], dict] = {}
    last_shown: dict[tuple[str, str, int], pd.Timestamp] = {}
    shown = []
    by_day = {d: g.to_dict("records") for d, g in insights.groupby("found")} if len(insights) else {}

    def cool_key(ins: dict) -> tuple[str, str, int]:
        return ins["kind"], ins["col"], 0 if ins["kind"] in SIGNLESS_COOLDOWN else ins["sign"]

    for day in days:
        for ins in by_day.get(day, []):
            queue[(ins["kind"], ins["col"])] = ins
        for key in list(queue):
            ins = queue[key]
            hold = HOLD_DAYS.get(ins["kind"], 0)
            expired = day > ins["found"] + pd.Timedelta(days=hold + SHELF_DAYS[ins["kind"]])
            prev = last_shown.get(cool_key(ins))
            cooling = prev is not None and (day - prev).days < COOLDOWN_DAYS[ins["kind"]]
            if expired or cooling:
                del queue[key]
        ready = [k for k in queue if day >= queue[k]["found"] + pd.Timedelta(days=HOLD_DAYS.get(k[0], 0))]
        if not ready:
            continue
        key = max(ready, key=lambda k: queue[k]["priority"])
        ins = queue.pop(key)
        last_shown[cool_key(ins)] = day
        shown.append({**ins, "date": day, "delay_days": (day - ins["found"]).days})
    cols = ["date", "found", "kind", "col", "sign", "priority", "text", "delay_days"]
    return pd.DataFrame(shown, columns=cols)


_WINDOW_TEXT = {"week": "7 days to {end}", "month": "4 weeks to {end}", "year": "4 weeks to {end} vs a year earlier"}
_REF_TEXT = {"week": "the 4 weeks before", "month": "the 4 weeks before", "year": "the same 4 weeks a year earlier"}


def render_calibrated(row: pd.Series) -> str:
    """Sentence for a calibrated walk row: the part of the change that is unusual for this weather change."""
    direction = "more" if row["adj_delta_pct"] > 0 else "less"
    window = _WINDOW_TEXT[row["kind"]].format(end=f"{row['end']:%Y-%m-%d}")
    usual = row["actual_kwh"] / (1 + row["adj_delta_pct"] / 100)  # what this weather would usually take
    return (
        f"{window}: {row['actual_kwh']:.0f} kWh, {abs(row['adj_delta_pct']):.0f}% {direction} {_label(row['col'])}"
        f" than usual for this weather (about {usual:.0f} kWh). Average {row['temp_mean_cur']:.1f} °C,"
        f" vs {row['temp_mean_ref']:.1f} °C in {_REF_TEXT[row['kind']]}."
    )


def _record_priority(r: Record) -> float:
    """Lifetime/365-day records of the total or heating lead; every other record only fills quiet days."""
    headline = r.col in HEADLINE_RECORD_COLS and r.scope in ("lifetime", "365d")
    return PRIORITY["record"] if headline else TRIVIAL_RECORD_PRIORITY


def collect_insights(
    w_cal: pd.DataFrame,
    daily: pd.DataFrame,
    cols: list[str],
    record_days: tuple[int, ...] = (1, 7),
    breaks=(),
) -> pd.DataFrame:
    """Queue candidates: calibrated significant comparisons plus daily and weekly records, one row per insight.
    Multi-day records are kept to kWh columns (a sum of W is meaningless)."""
    rows = []
    for _, r in w_cal[w_cal["cal_significant"]].iterrows():
        rows.append(
            dict(
                found=r["end"],
                kind=r["kind"],
                col=r["col"],
                sign=int(np.sign(r["adj_delta_pct"])),
                priority=PRIORITY[r["kind"]] + min(abs(r["adj_delta_pct"]), 99.0) / 100,
                text=render_calibrated(r),
            )
        )
    scope_rank = {"lifetime": 0.3, "365d": 0.2, "year": 0.1}
    for end in w_cal["end"].unique():
        recs = [
            r
            for days in record_days
            for r in find_records(
                daily,
                pd.Timestamp(end),
                [c for c in cols if days == 1 or c.endswith("_kwh")],
                days=days,
                breaks=breaks,
            )
        ]
        for rec in recs:
            rows.append(
                dict(
                    found=rec.date,
                    kind="record",
                    col=f"{rec.col}:{rec.scope}:{rec.days}d",
                    sign=1 if rec.high else -1,
                    priority=_record_priority(rec) + scope_rank[rec.scope],
                    text=render_record(rec),
                )
            )
    return pd.DataFrame(rows, columns=["found", "kind", "col", "sign", "priority", "text"])


# ── Statistical process control on weather-adjusted daily residuals ───────────


@dataclass(frozen=True)
class SpcSignal:
    col: str
    date: pd.Timestamp
    rule: str  # "outlier" | "2of3" | "shift" | "trend"
    sign: int
    actual: float  # mean over the *days* the rule covers (outlier/trend: the last day)
    expected: float
    days: int


def spc_signals(
    daily: pd.DataFrame,
    col: str,
    end: pd.Timestamp,
    weather: bool = True,
    min_effect_pct: float = 5.0,
    breaks=(),
) -> list[SpcSignal]:
    """Individuals control chart on the day-by-day residual against the expected value.

    Expected = signature fitted on the baseline (:data:`SPC_BASE_DAYS` days before the monitored
    :data:`SPC_RUN` days) against the column's :data:`SPC_PREDICTOR` (default smoothed HDD), or the baseline mean
    when *weather* is False. σ is the larger of the baseline
    moving-range estimate (MR̄ / 1.128) and the residual standard deviation (night base load is strongly
    autocorrelated, lag-1 0.65, where MR̄ underestimates the spread). Rules on the monitored days ending *end*:
    one point beyond 3σ (outlier), 2 of the last 3
    beyond 2σ on the same side, all :data:`SPC_RUN` on one side (shift), the last :data:`SPC_TREND` steadily
    rising/falling and already on that side (trend). A shift also needs its run mean beyond 3σ/√n_eff,
    n_eff = n(1−ρ)/(1+ρ) from the baseline lag-1 autocorrelation ρ: a slowly wandering series sits on one side
    for 8 days far more often than an independent one. Every signal also needs a mean effect of at least
    *min_effect_pct* of the expected value, so a tight process does not report trivial changes.
    """
    if end not in daily.index or pd.isna(daily.at[end, col]):
        return []
    run_start = end - pd.Timedelta(days=SPC_RUN - 1)
    breaks = _col_breaks(col, breaks)
    if _spans_break(run_start - pd.Timedelta(days=1), end, breaks):
        return []  # the monitored run itself straddles a break
    base_days = SPC_BASE_DAYS_BY_COL.get(col, SPC_BASE_DAYS)
    first = daily.index[0] if base_days is None else run_start - pd.Timedelta(days=base_days)
    base_start = _after_last_break(first, run_start, breaks)
    base = daily.loc[base_start : run_start - pd.Timedelta(days=1)]
    base = base[base[col].notna()]
    if len(base) < SPC_MIN_BASE_BY_COL.get(col, SPC_MIN_BASE):
        return []
    x = SPC_PREDICTOR.get(col, "hdd_s")
    if weather:
        sg = fit_signature(base, col, xcol=x)
        if sg is None:
            return []

        def predict(df: pd.DataFrame) -> pd.Series:
            return sg.intercept + sg.slope * df[x]
    else:
        mean = float(base[col].mean())

        def predict(df: pd.DataFrame) -> pd.Series:
            return pd.Series(mean, index=df.index)

    resid = base[col] - predict(base)
    sigma = max(float(resid.diff().abs().mean() / 1.128), float(resid.std()))
    rho = min(max(float(resid.autocorr(1)), 0.0), 0.95) if len(resid) > 2 else 0.0
    mon = daily.loc[run_start:end]
    mon = mon[mon[col].notna()]
    if weather:  # extrapolated days are not judged: the linear signature is unreliable outside its range
        mon = mon[mon[x].between(sg.hdd_min - 1.0, sg.hdd_max + 1.0)]
    if mon.empty or mon.index[-1] != end:
        return []
    exp = predict(mon)
    if not sigma > 0 or (col.endswith("_kwh") and exp.mean() < MIN_EXPECTED_KWH_PER_DAY):
        return []
    r = (mon[col] - exp) / sigma

    def signal(rule: str, sign: int, idx: pd.Index) -> SpcSignal | None:
        a, e = float(mon.loc[idx, col].mean()), float(exp.loc[idx].mean())
        if e <= 0 or abs(a / e - 1) * 100 < min_effect_pct or np.sign(a - e) != sign:
            return None
        return SpcSignal(col, end, rule, sign, a, e, len(idx))

    out: list[SpcSignal | None] = []
    last = int(np.sign(r.iloc[-1]))
    if abs(r.iloc[-1]) > 3:
        out.append(signal("outlier", last, r.index[-1:]))
    elif len(mon) >= 3 and (mon.index[-3] == end - pd.Timedelta(days=2)) and abs(r.iloc[-1]) > 2:
        if ((r.iloc[-3:] * last) > 2).sum() >= 2:
            out.append(signal("2of3", last, r.index[-3:]))
    n_eff = max(1.0, SPC_RUN * (1 - rho) / (1 + rho))  # effective sample size of the autocorrelated run
    if len(mon) == SPC_RUN and abs((np.sign(r)).sum()) == SPC_RUN and abs(r.mean()) > 3 / np.sqrt(n_eff):
        out.append(signal("shift", last, r.index))
    if len(mon) == SPC_RUN:
        steps = np.sign(np.diff(r.iloc[-SPC_TREND:]))
        if abs(steps.sum()) == SPC_TREND - 1 and steps[0] == last:
            out.append(signal("trend", last, r.index[-1:]))
    return [s for s in out if s is not None]


def _fmt_value(col: str, v: float, per_day: bool) -> str:
    if col == "cop":
        return f"COP {v:.1f}"
    return f"{v:.0f} W" if col == "base_w" else f"{v:.1f} kWh{'/day' if per_day else ''}"


def render_spc(s: SpcSignal) -> str:
    weather = s.col not in NO_WEATHER_COLS
    driver = {"heating_kwh": "heating use", "temp_mean": "outdoor temperature"}.get(SPC_PREDICTOR.get(s.col), "weather")
    label = _label(s.col)
    side = "above" if s.sign > 0 else "below"
    ref = f"what the {driver} predicts" if weather else "its usual level"
    usual = "expected" if weather else "usual"
    per_day = s.days > 1
    vals = f"{_fmt_value(s.col, s.actual, per_day)} vs {usual} {_fmt_value(s.col, s.expected, per_day)}"
    if s.rule == "outlier":
        level = "high" if s.sign > 0 else "low"
        context = f" for the {driver}" if weather else ""
        return (
            f"On {s.date:%Y-%m-%d} {label} ({_fmt_value(s.col, s.actual, False)}) was unusually {level}{context}"
            f" ({usual} {_fmt_value(s.col, s.expected, False)})."
        )
    if s.rule == "2of3":
        return f"{label.capitalize()} was well {side} {ref} on 2 of the last 3 days ({vals})."
    if s.rule == "shift":
        return f"{label.capitalize()} has been {side} {ref} for {s.days} days in a row ({vals})."
    direction = "rising" if s.sign > 0 else "falling"
    against = f"relative to the {driver}" if weather else "steadily"
    return (
        f"{label.capitalize()} has been {direction} {against} for {SPC_TREND} days in a row"
        f" ({s.date:%Y-%m-%d}: {_fmt_value(s.col, s.actual, False)} vs {usual} {_fmt_value(s.col, s.expected, False)})."
    )


def collect_spc(daily: pd.DataFrame, ends, cols: list[str], breaks=()) -> pd.DataFrame:
    """Queue candidates from :func:`spc_signals` for every end date (kind ``spc``, col ``<col>:<rule>``)."""
    rows = []
    for end in ends:
        for col in cols:
            if col not in daily.columns:
                continue
            for s in spc_signals(daily, col, pd.Timestamp(end), weather=col not in NO_WEATHER_COLS, breaks=breaks):
                rows.append(
                    dict(
                        found=s.date,
                        kind="spc",
                        col=f"{s.col}:{s.rule}",
                        sign=s.sign,
                        priority=PRIORITY["spc"] + min(abs(s.actual / s.expected - 1), 0.99) / 10,
                        text=render_spc(s),
                    )
                )
    return pd.DataFrame(rows, columns=["found", "kind", "col", "sign", "priority", "text"])


# ── Calendar comparisons (plain, not weather-adjusted) ─────────────────────────


@dataclass(frozen=True)
class CalendarComparison:
    kind: str  # "cal_week" (Mon–Sun) | "cal_month" | "cal_mtd" (month so far vs the same days of last month)
    start: pd.Timestamp
    end: pd.Timestamp
    prev_start: pd.Timestamp
    cur_kwh: float
    prev_kwh: float
    temp_cur: float
    temp_prev: float


def _period_total(daily: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> tuple[float, float] | None:
    """(kWh scaled to the full period, mean temperature) when coverage ≥ :data:`CAL_COVERAGE`, else None."""
    d = daily.loc[start:end].dropna(subset=["total_kwh"])
    n = (end - start).days + 1
    if len(d) < CAL_COVERAGE * n:
        return None
    return float(d["total_kwh"].mean() * n), float(d["temp_mean"].mean())


def calendar_comparisons(daily: pd.DataFrame, end: pd.Timestamp, breaks=()) -> list[CalendarComparison]:
    """Last calendar week (on Sundays) and last calendar month (on its last day) vs the period before; month to
    date vs the same days of the previous month (measured only: hef has no reliable forecast to the month end)."""
    periods = []
    if end.dayofweek == 6:
        start = end - pd.Timedelta(days=6)
        periods.append(("cal_week", start, end, start - pd.Timedelta(days=7)))
    if (end + pd.Timedelta(days=1)).day == 1:
        start = end.replace(day=1)
        periods.append(("cal_month", start, end, (start - pd.Timedelta(days=1)).replace(day=1)))
    elif end.day >= MTD_MIN_DAYS:
        start = end.replace(day=1)
        prev_start = (start - pd.Timedelta(days=1)).replace(day=1)
        if end.day <= prev_start.days_in_month:
            periods.append(("cal_mtd", start, end, prev_start))
    out = []
    for kind, start, stop, prev_start in periods:
        prev_stop = prev_start + (stop - start) if kind == "cal_mtd" else start - pd.Timedelta(days=1)
        if _spans_break(prev_start, stop, breaks):
            continue
        cur, prev = _period_total(daily, start, stop), _period_total(daily, prev_start, prev_stop)
        if cur is None or prev is None or prev[0] <= 0:
            continue
        if kind == "cal_mtd" and abs(cur[0] / prev[0] - 1) * 100 < MTD_MIN_CHANGE_PCT:
            continue
        out.append(CalendarComparison(kind, start, stop, prev_start, cur[0], prev[0], cur[1], prev[1]))
    return out


def render_calendar(c: CalendarComparison) -> str:
    pct = 100 * (c.cur_kwh / c.prev_kwh - 1)
    temps = f"({c.temp_cur:.1f} °C vs {c.temp_prev:.1f} °C)"
    if c.kind == "cal_week":
        head, before = f"Last week ({c.start:%Y-%m-%d} to {c.end:%Y-%m-%d})", "the week before"
    elif c.kind == "cal_mtd":
        head, before = f"{c.start:%B} so far (1–{c.end.day})", f"1–{c.end.day} {c.prev_start:%B}"
    else:
        head, before = f"{c.start:%B %Y}", f"{c.prev_start:%B}"
    change = (
        f"about the same as {before}"
        if round(pct) == 0
        else f"{abs(pct):.0f}% {'more' if pct > 0 else 'less'} than {before}"
    )
    return f"{head}: {c.cur_kwh:.0f} kWh, {change} {temps}."


def collect_calendar(daily: pd.DataFrame, ends, breaks=()) -> pd.DataFrame:
    """Queue candidates from :func:`calendar_comparisons` (low priority: they fill quiet days)."""
    rows = [
        dict(
            found=c.end,
            kind=c.kind,
            col="total_kwh",
            sign=int(np.sign(c.cur_kwh - c.prev_kwh)),
            priority=PRIORITY[c.kind],
            text=render_calendar(c),
        )
        for end in ends
        for c in calendar_comparisons(daily, pd.Timestamp(end), breaks)
    ]
    return pd.DataFrame(rows, columns=["found", "kind", "col", "sign", "priority", "text"])


# ── Heat-pump COP from HA long-term statistics ────────────────────────────────


def _stats_frame(result: dict, names: dict[str, str], tz: str = "Europe/Berlin") -> pd.DataFrame:
    """HA ``recorder/statistics_during_period`` result → hourly kWh per column, naive local hour start.

    Columns are mapped by statistic id: HA does not keep the requested order."""
    cols = {}
    for sid, col in names.items():
        rows = result.get(sid, [])
        idx = pd.to_datetime([r["start"] for r in rows], unit="ms", utc=True).tz_convert(tz).tz_localize(None)
        # the repeated local hour when clocks go back arrives as two UTC buckets: one row, summed
        cols[col] = pd.Series([r["change"] for r in rows], index=idx, dtype=float).groupby(level=0).sum()
    out = pd.DataFrame(cols)
    out.index.name = "timestamp"
    return out


def fetch_kermi_stats(data_dir: Path, start: str = "2026-01-01") -> Path:
    """Read-only: hourly statistics of the heat pump's lifetime heat/electricity → DATA_DIR/kermi_hourly_stats.csv."""
    import websockets

    async def run() -> dict:
        async with websockets.connect(HA_URL, max_size=2**27) as ws:
            await ws.recv()
            await ws.send(json.dumps({"type": "auth", "access_token": os.environ["EM_HA_TOKEN"]}))
            if json.loads(await ws.recv()).get("type") != "auth_ok":
                raise RuntimeError("HA websocket authentication failed")
            req = {
                "id": 1,
                "type": "recorder/statistics_during_period",
                "start_time": f"{start}T00:00:00Z",
                "statistic_ids": list(KERMI_STATS),
                "period": "hour",
                "types": ["change"],
            }
            await ws.send(json.dumps(req))
            return json.loads(await ws.recv())["result"]

    path = data_dir / KERMI_STATS_CSV
    _stats_frame(asyncio.run(run()), KERMI_STATS).to_csv(path)
    return path


def heating_cop(stats: pd.DataFrame, heating: pd.Series, dhw: pd.Series) -> pd.Series:
    """Daily heating COP = heat ÷ electricity over heating-only hours (no hot water running in that hour).

    The lifetime counters include hot water, which runs at a lower COP: mixed hours are left out. NaN for days
    with fewer than :data:`COP_MIN_HOURS` such hours or less than :data:`COP_MIN_ELEC_KWH`."""
    j = stats.join(heating.rename("he"), how="inner").join(dhw.rename("dhw"), how="inner")
    j = j[(j["he"] >= COP_HEATING_HOUR_KWH) & (j["dhw"] <= COP_DHW_HOUR_KWH)]
    day = j.groupby(j.index.normalize()).agg(heat=("heat_kwh", "sum"), elec=("elec_kwh", "sum"), hours=("he", "size"))
    day = day[(day["hours"] >= COP_MIN_HOURS) & (day["elec"] >= COP_MIN_ELEC_KWH)]
    out = day["heat"] / day["elec"]
    out.index.name = "date"
    return out.rename("cop")


# ── Queue history and weekly digest ──────────────────────────────────────────


def queue_history(w: pd.DataFrame, daily: pd.DataFrame, breaks=()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All insight candidates over the walk's days and what the delivery queue would have shown."""
    days = pd.date_range(w["end"].min(), w["end"].max(), freq="D")
    ins = pd.concat(
        [
            collect_insights(w, daily, list(RECORD_COLS), breaks=breaks),
            collect_spc(daily, days, list(SPC_COLS), breaks),
            collect_calendar(daily, days, breaks),
        ],
        ignore_index=True,
    )
    return ins, simulate_queue(ins, days)


def digest_lines(ins: pd.DataFrame, shown: pd.DataFrame, end: pd.Timestamp, days: int = 7) -> list[str]:
    """Plain-text digest of the last *days* days to *end*: messages shown, alerts found, records still held."""
    start = end - pd.Timedelta(days=days - 1)
    sh = shown[shown["date"].between(start, end)]
    win = ins[ins["found"].between(start, end)]
    held = win[(win["kind"] == "record") & (win["found"] > end - pd.Timedelta(days=HOLD_DAYS["record"]))]
    held = held[~held.set_index(["found", "col"]).index.isin(sh.set_index(["found", "col"]).index)]
    lines = [f"Last {days} days to {end:%Y-%m-%d}: {len(sh)} messages on {sh['date'].nunique()} of {days} days."]
    lines += [f"  {r.date:%Y-%m-%d}  {r.text}" for r in sh.itertuples()]
    lines.append(f"Alerts found (unusual for the conditions): {int((win['kind'] == 'spc').sum())}")
    lines.append(f"Records held back for the next days: {len(held)}")
    return lines


# ── CLI ───────────────────────────────────────────────────────────────────────


def _load(data_dir: Path, fetch_tail: bool, hdd_base: float) -> pd.DataFrame:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from backtest import data as bd

    inputs = bd.load_inputs(data_dir)
    weather = bd.load_weather(data_dir, fetch_tail=fetch_tail, past_days=None)

    def opt(name: str) -> pd.DataFrame | None:
        return bd._csv(data_dir, name)[["timestamp", "kwh"]] if (data_dir / name).exists() else None

    appl = [df for df in (opt(n) for n in bd.APPLIANCE_CSVS) if df is not None]
    appliances = pd.concat(appl).groupby("timestamp", as_index=False)["kwh"].sum() if appl else None
    comps = {"heating": opt(HEATING_CSV), "dhw": opt(DHW_CSV), "appliances": appliances}
    daily = build_daily(inputs.energy, weather, comps, hdd_base=hdd_base)
    if (data_dir / KERMI_STATS_CSV).exists() and comps["heating"] is not None and comps["dhw"] is not None:
        stats = pd.read_csv(data_dir / KERMI_STATS_CSV, parse_dates=["timestamp"], index_col="timestamp")
        hourly = {k: comps[k].set_index("timestamp")["kwh"] for k in ("heating", "dhw")}
        daily = daily.join(heating_cop(stats, hourly["heating"], hourly["dhw"]))
    return daily


def _fmt(kind: str, c: Comparison, min_effect_pct: float) -> str:
    flags = ("*" if c.significant(min_effect_pct) else " ") + ("x" if c.extrapolated else " ")
    return (
        f"  {kind:<6}{c.col:<16}{c.actual_kwh:>9.1f}{c.expected_kwh:>9.1f}{c.delta_pct:>+8.1f}"
        f"  [{c.ci_low_pct:>+6.1f}, {c.ci_high_pct:>+6.1f}]{c.raw_delta_pct:>+8.1f}"
        f"{c.temp_mean_cur:>7.1f}{c.temp_mean_ref:>7.1f}{c.n_cur:>5}{c.n_ref:>5}  {flags}"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=None, help="default: <repo>/data")
    ap.add_argument("--end", default=None, help="last day of the current window (default: last day with data)")
    ap.add_argument("--walk", action="store_true", help="replay every day and report how often insights occur")
    ap.add_argument("--fetch-tail", action="store_true", help="append recent Open-Meteo weather (network)")
    ap.add_argument("--fetch-ha-stats", action="store_true", help="read heat-pump statistics from HA (read-only)")
    ap.add_argument("--digest", type=int, default=0, metavar="DAYS", help="print the last DAYS days the queue showed")
    ap.add_argument("--hdd-base", type=float, default=15.0)
    ap.add_argument("--min-effect", type=float, default=5.0, help="minimum |weather-adjusted delta| in %%")
    args = ap.parse_args(argv)

    data_dir = args.data_dir or DEFAULT_DATA
    if args.fetch_ha_stats:
        print(f"HA statistics written to {fetch_kermi_stats(data_dir)}")
    daily = _load(data_dir, args.fetch_tail, args.hdd_base)
    end = pd.Timestamp(args.end) if args.end else daily.index.max()
    cols = list(KWH_COLS)

    print(f"History: {daily.index.min():%Y-%m-%d} … {daily.index.max():%Y-%m-%d} ({len(daily)} full days)")
    for col in cols[1:]:
        first = daily[col].first_valid_index()
        print(f"  {col:<16} from {first:%Y-%m-%d}" if first is not None else f"  {col:<16} no data")

    print(f"\nComparisons ending {end:%Y-%m-%d}  (* significant, x extrapolated)")
    print(
        f"  {'kind':<6}{'col':<16}{'actual':>9}{'expect':>9}{'delta%':>8}  {'90% CI':^18}{'raw%':>8}"
        f"{'T cur':>7}{'T ref':>7}{'nCur':>5}{'nRef':>5}"
    )
    for kind, (cur, ref) in windows(end).items():
        for col in cols:
            c = compare(daily, col, cur, ref, breaks=KNOWN_BREAKS)
            if c is not None:
                print(_fmt(kind, c, args.min_effect))

    breaks = KNOWN_BREAKS
    w = calibrate(walk(daily.loc[:end], cols, args.min_effect, breaks), min_effect_pct=args.min_effect)
    today = w[w["end"] == end]
    print(f"\nInsights for {end:%Y-%m-%d} (calibrated against this method's own track record):")
    texts = [render_calibrated(r) for _, r in today[today["cal_significant"]].iterrows()]
    texts += [
        render_spc(s)
        for c in SPC_COLS
        if c in daily.columns
        for s in spc_signals(daily, c, end, weather=c not in NO_WEATHER_COLS, breaks=breaks)
    ]
    texts += [render_record(r) for r in find_records(daily, end, list(RECORD_COLS), breaks=breaks)]
    texts += [render_record(r) for r in find_records(daily, end, cols, days=7, breaks=breaks)]
    texts += [render_calendar(c) for c in calendar_comparisons(daily, end, breaks)]
    print("\n".join(f"  - {t}" for t in texts) or "  (none)")
    n_uncal = int((~today["calibrated"]).sum())
    if n_uncal:
        print(f"  ({n_uncal} of {len(today)} comparisons not calibrated yet — too little history of their kind)")

    if args.walk:
        _print_walk(w, daily, cols, args.min_effect, breaks)
    if args.digest:
        ins, shown = queue_history(w, daily, breaks)
        print("\nWeekly digest (what the energy-insights queue would have shown):")
        print("\n".join(digest_lines(ins, shown, end, args.digest)))
    return 0


def _print_walk(w: pd.DataFrame, daily: pd.DataFrame, cols: list[str], min_effect: float, breaks=()) -> None:
    n_days = w["end"].nunique()
    print(f"\nWalk over {n_days} end dates (min effect {min_effect:g}%): raw CI test vs calibrated")
    for kind in (*KINDS, "all"):
        k = w if kind == "all" else w[w["kind"] == kind]
        if k.empty:
            print(f"  {kind:<6} no comparisons")
            continue
        g = k.groupby("end")
        raw, cal = g["significant"].sum(), g["cal_significant"].sum()
        print(
            f"  {kind:<6} days {len(raw):>4}  ≥1 insight raw {100 * (raw > 0).mean():5.1f}%"
            f"  calibrated {100 * (cal > 0).mean():5.1f}%  per day raw {raw.mean():.2f} cal {cal.mean():.2f}"
            f"  (calibrated rows {100 * k['calibrated'].mean():.0f}%)"
        )

    print("\nBias check, heating season (T cur < 12 °C): corr(dT, delta) raw → calibrated (target |corr| < 0.2)")
    for (kind, col), g in w[w["temp_mean_cur"] < 12].groupby(["kind", "col"]):
        c = g[g["calibrated"]]
        if len(g) < 10:
            continue
        raw = np.corrcoef(g["dT"], g["delta_pct"])[0, 1]
        cal = np.corrcoef(c["dT"], c["adj_delta_pct"])[0, 1] if len(c) >= 10 else float("nan")
        print(f"  {kind:<6}{col:<16} n {len(g):>4}  raw {raw:+.2f}  calibrated {cal:+.2f} (n {len(c)})")

    ins, shown = queue_history(w, daily, breaks)
    days = pd.date_range(w["end"].min(), w["end"].max(), freq="D")
    print(f"\nDelivery queue over {len(days)} days: {len(ins)} insights found, {len(shown)} shown")
    print(f"  days with an insight shown {100 * len(shown) / len(days):.1f}%  (vision target ≥ 90%)")
    family = ins["kind"].where(ins["kind"] != "spc", "spc:" + ins["col"].str.split(":").str[-1])
    fam_shown = shown["kind"].where(shown["kind"] != "spc", "spc:" + shown["col"].str.split(":").str[-1])
    for fam in sorted(family.unique()):
        f, sh = ins[family == fam], shown[fam_shown == fam]
        delay = f"  max delay {sh['delay_days'].max()} d" if len(sh) else ""
        print(f"  {fam:<12} found {len(f):>4}  shown {len(sh):>4}{delay}")
    print(
        "  SPC signals per column (all rules):",
        dict(ins[ins["kind"] == "spc"]["col"].str.split(":").str[0].value_counts()),
    )
    if len(shown):
        print("  last 5 shown:")
        for _, r in shown.tail(5).iterrows():
            print(f"    {r['date']:%Y-%m-%d}  {r['text']}")


if __name__ == "__main__":
    sys.exit(main())
