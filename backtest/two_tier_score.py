"""Score the two-tier programme: build the C arms from stored lean base rows, then apply the pre-registered rules
(backtest/experiments/two_tier_prereg.md).

    /home/jovyan/my_envs/ha-energy-forecast/bin/python -m backtest.two_tier_score data/backtest/two_tier_dev.pkl \\
        --out data/analysis/two-tier-sim/
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable, Sequence
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .arms import Arm
from .daily_anchor import HEAT_BASE_C, daily_table, fit_daily, noise_offset, reconcile
from .runner import _row
from .score import paired_bootstrap
from .wf_score import naive_same_hour_mean

W_PRIMARY = 0.5
W_GRID = (0.25, 0.75, 1.0)
CUR_SEASON = pd.Timestamp("2026-10-01")
DAY_HOURS = np.arange(9, 18)
FINALIST_PCT = -3.0
SEEDS = ("@s1", "@s2")
C_ARMS = ("C-live-prop", "C-live-heat", "C-drift-prop", "C-drift-heat")


def add_c_arms(
    rows: pd.DataFrame,
    inputs,
    weather: pd.DataFrame,
    folds: Sequence,
    holidays: Iterable[date] = (),
    srcs: Sequence[str] = ("base", "base@s1", "base@s2"),
) -> pd.DataFrame:
    """*rows* plus C arms (per seed source), ``@noisy`` and ``~wNN`` sensitivity arms (base only) and ``oracle``.

    Adds ``act`` (24 actuals), ``tmean``, and on base rows ``kwh_day``, ``d_live``, ``d_drift`` (daily-model totals).
    """
    energy = inputs.energy
    actual = energy.drop_duplicates("timestamp", keep="last").set_index("timestamp")["gross_kwh"]
    naive = naive_same_hour_mean(actual)
    table = daily_table(energy, weather, holidays)
    temp = weather.drop_duplicates("timestamp", keep="last").set_index("timestamp")["temp_c"].astype(float)
    fold_of = {f.name: f for f in folds}
    rows = rows.copy()
    rows["d_live"] = rows["d_drift"] = np.nan
    new: list[dict] = []
    for fname, g in rows.groupby("fold", sort=False):
        fold = fold_of.get(fname)
        if fold is None:
            continue
        models = {k: fit_daily(table, fold.start, k) for k in ("live", "drift")}
        for i, r in g.iterrows():
            src = r["arm"]
            if src not in srcs:
                continue
            suffix = src[len("base") :]
            day = pd.Timestamp(r["ts0"])
            idx = pd.date_range(day, periods=24, freq="h")
            a, n = actual.reindex(idx), naive.reindex(idx)
            temps = temp.reindex(idx).to_numpy(dtype=float)
            p_raw = np.asarray(r["pred_raw"], dtype=float)
            trow = table.loc[day] if day in table.index else None

            def emit(name: str, p: np.ndarray, day=day, r=r, a=a, n=n, idx=idx, fold=fold) -> None:
                out = _row(Arm(name), fold, day, r["origin"], r["cold"], a, pd.Series(p, index=idx), n)
                if out:
                    new.append(out)

            for k, m in models.items():
                d = m.predict(trow, temps) if m is not None and trow is not None else None
                if suffix == "":
                    rows.at[i, f"d_{k}"] = np.nan if d is None else d
                for mode in ("prop", "heat"):
                    emit(f"C-{k}-{mode}{suffix}", reconcile(p_raw, temps, d, W_PRIMARY, mode))
                if suffix:
                    continue
                dn = (
                    m.predict(trow, temps, noise_offset(day, r["origin"]))
                    if m is not None and trow is not None
                    else None
                )
                for mode in ("prop", "heat"):
                    emit(f"C-{k}-{mode}@noisy", reconcile(p_raw, temps, dn, W_PRIMARY, mode))
                    for wg in W_GRID:
                        emit(f"C-{k}-{mode}~w{int(wg * 100)}", reconcile(p_raw, temps, d, wg, mode))
            if suffix == "":
                tot = table["kwh"].get(day, np.nan)
                ok = np.isfinite(tot) and np.isfinite(p_raw).all() and p_raw.sum() > 0.1
                emit("oracle", p_raw * tot / p_raw.sum() if ok else p_raw)
    out = pd.concat([rows, pd.DataFrame(new)], ignore_index=True)
    days = pd.to_datetime(out["ts0"])
    out["act"] = [actual.reindex(pd.date_range(d, periods=24, freq="h")).to_numpy(dtype=float) for d in days]
    out["tmean"] = days.map(table["tmean"]).to_numpy()
    out["kwh_day"] = days.map(table["kwh"]).to_numpy()
    return out


def window_bias(df: pd.DataFrame) -> pd.DataFrame:
    """Signed kWh bias per row in the day window (09–17) and the night window (00–08, 18–23)."""
    day_mask = np.isin(np.arange(24), DAY_HOURS)
    err = np.stack(
        [np.asarray(p, dtype=float) - np.asarray(a, dtype=float) for p, a in zip(df["pred"], df["act"], strict=True)]
    )
    return pd.DataFrame(
        {"bias_day": np.nansum(err[:, day_mask], axis=1), "bias_night": np.nansum(err[:, ~day_mask], axis=1)},
        index=df.index,
    )


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    """Add window-bias columns (signed and absolute)."""
    out = df.copy()
    wb = window_bias(out)
    out["bias_day"], out["bias_night"] = wb["bias_day"], wb["bias_night"]
    out["abs_day"], out["abs_night"] = wb["bias_day"].abs(), wb["bias_night"].abs()
    return out


def segment_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    day = pd.to_datetime(df["day"])
    cold = df["cold"].astype(bool)
    cur = day >= CUR_SEASON
    t = df["tmean"].astype(float)
    return {
        "ALL": pd.Series(True, index=df.index),
        "COLD": cold,
        "WARM": ~cold,
        "CUR": cur,
        "CUR_COLD": cur & cold,
        "T<=6": t <= 6,
        "T6-10": (t > 6) & (t <= 10),
    }


def _pct(df, arm, ref, col) -> dict:
    return paired_bootstrap(df, arm, ref, col=col)


def _floor(df: pd.DataFrame, col: str, ref: str = "base") -> float:
    """Largest |Δ%| of the seed arms vs *ref* in *df*; 0 when there are no seed arms."""
    vals = [abs(_pct(df, f"{ref}{s}", ref, col)["pct"]) for s in SEEDS if f"{ref}{s}" in set(df["arm"])]
    vals = [v for v in vals if np.isfinite(v)]
    return max(vals) if vals else 0.0


def _not_worse(df: pd.DataFrame, arm: str, ref: str, col: str) -> dict:
    b = _pct(df, arm, ref, col)
    fl = _floor(df, col, ref)
    ok = (not np.isfinite(b["pct"])) or b["pct"] <= fl
    return {"value": b["pct"], "floor": fl, "n_days": b["n_days"], "pass": bool(ok)}


def _windows(df: pd.DataFrame, arm: str, ref: str) -> dict:
    a = df[df["arm"] == arm][["bias_day", "bias_night"]].mean()
    r = df[df["arm"] == ref][["bias_day", "bias_night"]].mean()
    new_trade = (
        np.sign(a["bias_day"]) * np.sign(a["bias_night"]) < 0 <= np.sign(r["bias_day"]) * np.sign(r["bias_night"])
    )
    d, n = _not_worse(df, arm, ref, "abs_day"), _not_worse(df, arm, ref, "abs_night")
    return {
        "value": {
            "arm": [float(a["bias_day"]), float(a["bias_night"])],
            "ref": [float(r["bias_day"]), float(r["bias_night"])],
            "abs_day_pct": d["value"],
            "abs_night_pct": n["value"],
        },
        "pass": bool(d["pass"] and n["pass"] and not new_trade),
    }


def verdict(df: pd.DataFrame, arm: str, ref: str = "base") -> dict:
    """The pre-registered finalist rule; every check with its value and pass flag."""
    seg = segment_masks(df)
    checks: dict[str, dict] = {}
    b = _pct(df, arm, ref, "mae3")
    checks["primary"] = {
        "value": b["pct"],
        "ci": [b["lo_pct"], b["hi_pct"]],
        "n_days": b["n_days"],
        "pass": bool(np.isfinite(b["pct"]) and b["pct"] <= FINALIST_PCT and np.isfinite(b["hi"]) and b["hi"] < 0),
    }
    for s in ("COLD", "CUR_COLD"):
        checks[f"cold_abs_bias_{s}"] = _not_worse(df[seg[s]], arm, ref, "abs_bias")
    checks["cur_mae3"] = _not_worse(df[seg["CUR"]], arm, ref, "mae3")
    for s in ("ALL", "COLD"):
        checks[f"windows_{s}"] = _windows(df[seg[s]], arm, ref)
    checks["warm_mae3"] = _not_worse(df[seg["WARM"]], arm, ref, "mae3")
    if arm.startswith("C-"):
        vals = []
        for s in SEEDS:
            if f"{arm}{s}" in set(df["arm"]):
                vals.append(_pct(df, f"{arm}{s}", f"{ref}{s}", "mae3")["pct"])
        checks["seeds"] = {"value": vals, "pass": bool(len(vals) == 2 and all(v <= FINALIST_PCT for v in vals))}
        nz = _pct(df, f"{arm}@noisy", ref, "mae3")["pct"] if f"{arm}@noisy" in set(df["arm"]) else np.nan
        checks["noisy"] = {"value": nz, "pass": bool(np.isfinite(nz) and nz < 0)}
    else:
        fl = _floor(df, "mae3", ref)
        checks["beyond_floor"] = {
            "value": b["pct"],
            "floor": fl,
            "pass": bool(np.isfinite(b["pct"]) and abs(b["pct"]) > fl),
        }
    return {"arm": arm, "finalist": all(c["pass"] for c in checks.values()), "checks": checks}


def power_days(df: pd.DataFrame, arm: str, ref: str = "base", shrink: float = 0.5, power: float = 0.8) -> int:
    """Days to detect shrink·Δ (two-sided 5 %) from the day-level paired SD of mae3; at least 28."""
    key = ["fold", "day", "origin"]
    x = df[df["arm"] == arm].set_index(key)["mae3"]
    r = df[df["arm"] == ref].set_index(key)["mae3"]
    diff = (x - r).dropna().groupby(level=["fold", "day"]).mean()
    d, sd = float(diff.mean()), float(diff.std(ddof=1))
    if not np.isfinite(d) or d == 0 or not np.isfinite(sd):
        return 10**6
    z = 1.959964 + {0.8: 0.841621, 0.9: 1.281552}.get(power, 0.841621)
    return max(28, math.ceil((z * sd / (shrink * abs(d))) ** 2))


def daily_check(df: pd.DataFrame) -> dict:
    """C kill rule input: mean |daily error| of base's summed day vs each daily model, complete heating days."""
    b = df[(df["arm"] == "base") & np.isfinite(df["kwh_day"].astype(float)) & (df["tmean"] < HEAT_BASE_C)]
    base_sum = np.array([np.nansum(p) if np.isfinite(p).all() else np.nan for p in b["pred_raw"]])
    out = {"n_rows": len(b), "base": float(np.nanmean(np.abs(base_sum - b["kwh_day"])))}
    for k in ("live", "drift"):
        m = np.isfinite(b[f"d_{k}"].astype(float))
        out[k] = float(np.nanmean(np.abs(b.loc[m, f"d_{k}"] - b.loc[m, "kwh_day"])))
        out[f"base_same_rows_{k}"] = float(np.nanmean(np.abs(base_sum[m.to_numpy()] - b.loc[m, "kwh_day"])))
    return out


def segment_table(df: pd.DataFrame, arms: Sequence[str], ref: str = "base") -> pd.DataFrame:
    out = []
    for name, m in segment_masks(df).items():
        sub = df[m]
        for arm in arms:
            if arm not in set(sub["arm"]):
                continue
            b3, bb = _pct(sub, arm, ref, "mae3"), _pct(sub, arm, ref, "abs_bias")
            out.append(
                dict(
                    seg=name,
                    arm=arm,
                    n_days=b3["n_days"],
                    mae3_pct=b3["pct"],
                    lo=b3["lo_pct"],
                    hi=b3["hi_pct"],
                    abs_bias_pct=bb["pct"],
                    bias=sub.loc[sub["arm"] == arm, "bias"].mean(),
                )
            )
    return pd.DataFrame(out)


def main(argv: Sequence[str] | None = None) -> int:
    from .data import load_config, load_inputs, load_weather, train_defaults
    from .experiments.two_tier import FOLDS

    ap = argparse.ArgumentParser(prog="python -m backtest.two_tier_score")
    ap.add_argument("rows", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    import holidays as hd

    rows = pd.read_pickle(args.rows)
    inputs, weather = load_inputs(), load_weather(fetch_tail=False)
    dfl = train_defaults(load_config())
    years = range(2025, 2028)
    try:
        cal = hd.country_holidays(dfl["country"], subdiv=dfl["canton"], years=years)
    except Exception:  # noqa: BLE001 — unknown subdivision: national calendar, like the model
        cal = hd.country_holidays(dfl["country"], years=years)
    df = enrich(add_c_arms(rows, inputs, weather, FOLDS, holidays=set(cal.keys())))
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_pickle(args.out / "two_tier_scored.pkl")
    cands = [a for a in (*C_ARMS, "B0") if a in set(df["arm"])]
    arms = [
        "base@s1",
        "base@s2",
        "oracle",
        *cands,
        *[f"{c}@noisy" for c in C_ARMS],
        *sorted(a for a in set(df["arm"]) if "~w" in a),
    ]
    tab = segment_table(df, arms)
    verdicts = {a: verdict(df, a) for a in cands}
    report = {
        "daily_check": daily_check(df),
        "verdicts": verdicts,
        "power_days": {a: power_days(df, a) for a in cands},
    }
    (args.out / "two_tier_dev_verdicts.json").write_text(json.dumps(report, indent=1, default=float))
    tab.to_csv(args.out / "two_tier_dev_segments.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(tab.round(2).to_string(index=False))
    print(
        json.dumps(
            {"daily_check": report["daily_check"], "finalists": [a for a, v in verdicts.items() if v["finalist"]]},
            indent=1,
            default=float,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
