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

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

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
SHELF_DAYS = {"record": 1, "week": 2, "month": 7, "year": 14}
COOLDOWN_DAYS = {"record": 0, "week": 7, "month": 14, "year": 28}
PRIORITY = {"record": 3.0, "week": 2.0, "month": 1.0, "year": 1.0}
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
    *min_hours* target hours are dropped; the rest are scaled to 24 h.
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
    return out[[*KWH_COLS, "hdd", "hdd_s", "temp_mean", "hours"]]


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
) -> Comparison | None:
    """Current window's actual ``col`` vs what the reference window's signature expects at current weather."""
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


def walk(daily: pd.DataFrame, cols: list[str], min_effect_pct: float = 5.0) -> pd.DataFrame:
    """Every end date × kind × col that yields a comparison, with its significance."""
    rows = []
    for end in daily.index:
        for kind, (cur, ref) in windows(end).items():
            for col in cols:
                c = compare(daily, col, cur, ref)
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
    ``|adj|`` exceeds the comparison's own interval half-width (noisy components stay quiet). Trailing only, so
    a walk replays what a live system would have known.
    """
    w = w.sort_values("end").reset_index(drop=True).copy()
    w["adj_delta_pct"] = np.nan
    w["calibrated"] = False
    w["cal_significant"] = False
    gap = pd.Timedelta(days=gap_days)
    has_ci = {"ci_low_pct", "ci_high_pct"} <= set(w.columns)
    half = (w["ci_high_pct"] - w["ci_low_pct"]) / 2 if has_ci else pd.Series(0.0, index=w.index)
    for _, g in w.groupby(["kind", "col"]):
        ends, dts, deltas = g["end"].to_numpy(), g["dT"].to_numpy(float), g["delta_pct"].to_numpy(float)
        for pos, i in enumerate(g.index):
            past = ends <= ends[pos] - gap
            if past.sum() < min_past:
                continue
            X = np.column_stack([np.ones(past.sum()), dts[past]])
            beta, *_ = np.linalg.lstsq(X, deltas[past], rcond=None)
            lo, hi = np.percentile(deltas[past] - X @ beta, band)
            resid = deltas[pos] - (beta[0] + beta[1] * dts[pos])
            usual = max(beta[0] + beta[1] * dts[pos], -99.0)
            adj = 100 * ((1 + deltas[pos] / 100) / (1 + usual / 100) - 1)
            w.loc[i, ["adj_delta_pct", "calibrated"]] = [adj, True]
            beyond_noise = abs(adj) > half[i]
            outside = resid < lo or resid > hi
            w.loc[i, "cal_significant"] = bool(outside and abs(adj) >= min_effect_pct and beyond_noise)
    return w


@dataclass(frozen=True)
class Record:
    col: str
    date: pd.Timestamp
    value: float
    high: bool
    scope: str  # "lifetime" | "365d" | "year"


_SCOPE_TEXT = {"lifetime": "since recording began", "365d": "in the last 365 days", "year": "so far this year"}


def find_records(daily: pd.DataFrame, end: pd.Timestamp, cols: list[str]) -> list[Record]:
    """Highest/lowest day per scope for *end*; mature scopes only, scopes with identical data reported once."""
    scopes = {
        "lifetime": daily.index.min(),
        "365d": end - pd.Timedelta(days=364),
        "year": pd.Timestamp(year=end.year, month=1, day=1),
    }
    out: list[Record] = []
    for col in cols:
        if end not in daily.index or pd.isna(daily.at[end, col]):
            continue
        v = float(daily.at[end, col])
        seen_starts: set[pd.Timestamp] = set()
        for scope, start in scopes.items():
            s = daily.loc[start:end, col].dropna()
            if len(s) < RECORD_MIN_DAYS or s.index.min() in seen_starts:
                continue
            seen_starts.add(s.index.min())
            others = s.drop(end)
            if v > others.max():
                out.append(Record(col, end, v, True, scope))
            elif v < others.min():
                out.append(Record(col, end, v, False, scope))
    return out


def render_record(r: Record) -> str:
    kind = "highest" if r.high else "lowest"
    return (
        f"Yesterday ({r.date:%Y-%m-%d}) was your {kind} {_label(r.col)} day {_SCOPE_TEXT[r.scope]} ({r.value:.1f} kWh)."
    )


def simulate_queue(insights: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Show at most one insight per day: newest replaces older of the same kind/col, short shelf life for
    short-term kinds, highest priority first, no repeat of the same kind/col/sign within its cooldown."""
    queue: dict[tuple[str, str], dict] = {}
    last_shown: dict[tuple[str, str, int], pd.Timestamp] = {}
    shown = []
    by_day = {d: g.to_dict("records") for d, g in insights.groupby("found")} if len(insights) else {}
    for day in days:
        for ins in by_day.get(day, []):
            queue[(ins["kind"], ins["col"])] = ins
        for key in list(queue):
            ins = queue[key]
            expired = day > ins["found"] + pd.Timedelta(days=SHELF_DAYS[ins["kind"]])
            prev = last_shown.get((ins["kind"], ins["col"], ins["sign"]))
            cooling = prev is not None and (day - prev).days < COOLDOWN_DAYS[ins["kind"]]
            if expired or cooling:
                del queue[key]
        if not queue:
            continue
        key = max(queue, key=lambda k: queue[k]["priority"])
        ins = queue.pop(key)
        last_shown[(ins["kind"], ins["col"], ins["sign"])] = day
        shown.append({**ins, "date": day, "delay_days": (day - ins["found"]).days})
    cols = ["date", "found", "kind", "col", "sign", "priority", "text", "delay_days"]
    return pd.DataFrame(shown, columns=cols)


_WINDOW_TEXT = {"week": "Last 7 days", "month": "Last 4 weeks", "year": "Last 4 weeks vs a year ago"}


def render_calibrated(row: pd.Series) -> str:
    """Sentence for a calibrated walk row: the part of the change that is unusual for this weather change."""
    direction = "more" if row["adj_delta_pct"] > 0 else "less"
    return (
        f"{_WINDOW_TEXT[row['kind']]}: {abs(row['adj_delta_pct']):.0f}% {direction} {_label(row['col'])} than usual"
        f" for this weather ({row['temp_mean_cur']:.1f} °C vs {row['temp_mean_ref']:.1f} °C)."
    )


def collect_insights(w_cal: pd.DataFrame, daily: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Queue candidates: calibrated significant comparisons plus records, one row per insight."""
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
        for rec in find_records(daily, pd.Timestamp(end), cols):
            rows.append(
                dict(
                    found=rec.date,
                    kind="record",
                    col=f"{rec.col}:{rec.scope}",
                    sign=1 if rec.high else -1,
                    priority=PRIORITY["record"] + scope_rank[rec.scope],
                    text=render_record(rec),
                )
            )
    return pd.DataFrame(rows, columns=["found", "kind", "col", "sign", "priority", "text"])


# ── CLI ───────────────────────────────────────────────────────────────────────


def _load(data_dir: Path, fetch_tail: bool, hdd_base: float) -> pd.DataFrame:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from backtest import data as bd

    inputs = bd.load_inputs(data_dir)
    weather = bd.load_weather(data_dir, fetch_tail=fetch_tail)

    def opt(name: str) -> pd.DataFrame | None:
        return bd._csv(data_dir, name)[["timestamp", "kwh"]] if (data_dir / name).exists() else None

    appl = [df for df in (opt(n) for n in bd.APPLIANCE_CSVS) if df is not None]
    appliances = pd.concat(appl).groupby("timestamp", as_index=False)["kwh"].sum() if appl else None
    comps = {"heating": opt(HEATING_CSV), "dhw": opt(DHW_CSV), "appliances": appliances}
    return build_daily(inputs.energy, weather, comps, hdd_base=hdd_base)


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
    ap.add_argument("--hdd-base", type=float, default=15.0)
    ap.add_argument("--min-effect", type=float, default=5.0, help="minimum |weather-adjusted delta| in %%")
    args = ap.parse_args(argv)

    data_dir = args.data_dir or Path(__file__).resolve().parents[1] / "data"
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
            c = compare(daily, col, cur, ref)
            if c is not None:
                print(_fmt(kind, c, args.min_effect))

    w = calibrate(walk(daily.loc[:end], cols, args.min_effect), min_effect_pct=args.min_effect)
    today = w[w["end"] == end]
    print(f"\nInsights for {end:%Y-%m-%d} (calibrated against this method's own track record):")
    texts = [render_calibrated(r) for _, r in today[today["cal_significant"]].iterrows()]
    texts += [render_record(r) for r in find_records(daily, end, cols)]
    print("\n".join(f"  - {t}" for t in texts) or "  (none)")
    n_uncal = int((~today["calibrated"]).sum())
    if n_uncal:
        print(f"  ({n_uncal} of {len(today)} comparisons not calibrated yet — too little history of their kind)")

    if args.walk:
        _print_walk(w, daily, cols, args.min_effect)
    return 0


def _print_walk(w: pd.DataFrame, daily: pd.DataFrame, cols: list[str], min_effect: float) -> None:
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

    ins = collect_insights(w, daily, cols)
    days = pd.date_range(w["end"].min(), w["end"].max(), freq="D")
    shown = simulate_queue(ins, days)
    print(f"\nDelivery queue over {len(days)} days: {len(ins)} insights found, {len(shown)} shown")
    print(f"  days with an insight shown {100 * len(shown) / len(days):.1f}%  (vision target ≥ 90%)")
    for kind in ("record", *KINDS):
        s, f = shown[shown["kind"] == kind], ins[ins["kind"] == kind]
        if len(f):
            delay = f"  max delay {s['delay_days'].max()} d" if len(s) else ""
            print(f"  {kind:<6} found {len(f):>4}  shown {len(s):>4}{delay}")
    if len(shown):
        print("  last 5 shown:")
        for _, r in shown.tail(5).iterrows():
            print(f"    {r['date']:%Y-%m-%d}  {r['text']}")


if __name__ == "__main__":
    sys.exit(main())
