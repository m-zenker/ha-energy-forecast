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
    if expected < MIN_EXPECTED_KWH_PER_DAY * len(cur):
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
                    )
                )
    cols_out = ["end", "kind", "col", "delta_pct", "ci_low_pct", "ci_high_pct", "significant", "extrapolated"]
    return pd.DataFrame(rows, columns=cols_out)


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
    sentences = []
    for kind, (cur, ref) in windows(end).items():
        for col in cols:
            c = compare(daily, col, cur, ref)
            if c is None:
                continue
            print(_fmt(kind, c, args.min_effect))
            text = render(kind, c, args.min_effect)
            if text:
                sentences.append(text)
    print("\nInsights:")
    print("\n".join(f"  - {t}" for t in sentences) or "  (none significant)")

    if args.walk:
        w = walk(daily, cols, args.min_effect)
        w["clean"] = w["significant"] & ~w["extrapolated"]
        print(
            f"\nWalk over {w['end'].nunique()} end dates (min effect {args.min_effect:g}%; clean = not extrapolated):"
        )
        for kind in (*KINDS, "all"):
            k = w if kind == "all" else w[w["kind"] == kind]
            if k.empty:
                print(f"  {kind:<6} no comparisons")
                continue
            g = k.groupby("end")
            sig_day, clean_day = g["significant"].sum(), g["clean"].sum()
            print(
                f"  {kind:<6} days {len(sig_day):>4}  with ≥1 insight {100 * (sig_day > 0).mean():5.1f}%"
                f" (clean {100 * (clean_day > 0).mean():5.1f}%)"
                f"  insights per day {sig_day.mean():.2f} (clean {clean_day.mean():.2f})"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
