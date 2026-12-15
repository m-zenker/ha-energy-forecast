"""Holdout A for the two-tier programme: C finalists on capture-frame walk-forward rows, scored once.

    PYTHONPATH=apps:. /home/jovyan/my_envs/ha-energy-forecast-live/bin/python -m backtest.two_tier_holdout \\
        data/captures data/backtest/wf_two_tier_holdoutA --out data/analysis/two-tier-sim/

C is applied per (origin, full future day) — a calendar day whose 24 hours all lie in that origin's 48 h window —
with the daily model fitted at the row's retrain cutoff; intervals are scaled with p50. Scoring uses the
walk-forward's day-ahead view (lead ≥ 24 h) over 2026-11-16 → 2026-12-13 and the pre-registered pass rule.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .daily_anchor import daily_table, fit_daily, reconcile
from .two_tier_score import DAY_HOURS, W_PRIMARY

FINALISTS = {"C-live-prop": ("live", "prop"), "C-drift-prop": ("drift", "prop")}
HOLDOUT_A = (pd.Timestamp("2026-11-16"), pd.Timestamp("2026-12-13"))


def apply_c_to_wf(
    rows: pd.DataFrame,
    actual: pd.Series,
    weather: pd.DataFrame,
    holidays: Iterable[date] = (),
    arms: Mapping[str, tuple[str, str]] = FINALISTS,
    src: str = "base",
) -> pd.DataFrame:
    """*rows* plus one copy of the *src* rows per C arm, with full future days reconciled."""
    energy = pd.DataFrame({"timestamp": actual.index, "gross_kwh": actual.to_numpy()})
    table = daily_table(energy, weather, holidays)
    temp = weather.drop_duplicates("timestamp", keep="last").set_index("timestamp")["temp_c"].astype(float)
    base = rows[rows["arm"] == src].sort_values(["origin", "ts"]).reset_index(drop=True)
    out = [rows]
    models: dict[tuple, object] = {}
    for name, (weighting, mode) in arms.items():
        c = base.copy()
        c["arm"] = name
        for (cutoff, _origin), g in c.groupby(["cutoff", "origin"], sort=False):
            key = (cutoff, weighting)
            if key not in models:
                models[key] = fit_daily(table, pd.Timestamp(cutoff), weighting)
            m = models[key]
            if m is None:
                continue
            day = g["ts"].dt.normalize()
            for d, gd in g.groupby(day):
                if len(gd) != 24 or gd["ts"].min() != d or d not in table.index:
                    continue
                temps = temp.reindex(gd["ts"]).to_numpy(dtype=float)
                p = gd["p50"].to_numpy(dtype=float)
                new = reconcile(p, temps, m.predict(table.loc[d], temps), W_PRIMARY, mode)
                ratio = np.divide(new, p, out=np.ones_like(new), where=p > 0)
                c.loc[gd.index, "p50"] = new
                for col in ("lo", "hi"):
                    if col in c:
                        c.loc[gd.index, col] = gd[col].to_numpy(dtype=float) * ratio
        out.append(c)
    return pd.concat(out, ignore_index=True)


def window_table(x: pd.DataFrame) -> pd.DataFrame:
    """Signed kWh bias per (arm, day) in the day window (09–17) and the night window (00–08, 18–23)."""
    e = x["p50"] - x["y"]
    is_day = x["ts"].dt.hour.isin(DAY_HOURS)
    g = pd.DataFrame({"arm": x["arm"], "day": x["day"], "d": e.where(is_day, 0.0), "n": e.where(~is_day, 0.0)})
    t = g.groupby(["arm", "day"])[["d", "n"]].sum()
    return t.rename(columns={"d": "bias_day", "n": "bias_night"})


def window_guardrail(win: pd.DataFrame, arm: str, ref: str = "base", floor_arm: str = "jit") -> dict:
    """Guardrail 3: no new opposite-sign day/night pair, and each window's mean |bias| change vs *ref* within that
    window's own *floor_arm* change (the pre-registered "beyond floor" for the same metric)."""

    def mean_abs(name: str, k: str) -> float:
        return float(win.xs(name, level="arm")[k].abs().mean())

    def d_pct(name: str, k: str) -> float:
        return 100 * (mean_abs(name, k) / mean_abs(ref, k) - 1)

    keys = ("bias_day", "bias_night")
    wa, wr = win.xs(arm, level="arm").mean(), win.xs(ref, level="arm").mean()
    trade = bool(
        np.sign(wa["bias_day"]) * np.sign(wa["bias_night"]) < 0 <= np.sign(wr["bias_day"]) * np.sign(wr["bias_night"])
    )
    floors = {k: abs(d_pct(floor_arm, k)) for k in keys}
    d_abs = {k: d_pct(arm, k) for k in keys}
    ok = not trade and all(d_abs[k] <= floors[k] for k in keys)
    return {"arm": wa.to_dict(), "base": wr.to_dict(), "d_abs_pct": d_abs, "floors": floors, "pass": bool(ok)}


def main(argv: Sequence[str] | None = None) -> int:
    import holidays as hd

    from . import wf_score as ws
    from .capture_frame import CaptureFrame
    from .data import load_config, train_defaults

    ap = argparse.ArgumentParser(prog="python -m backtest.two_tier_holdout")
    ap.add_argument("captures_dir", type=Path)
    ap.add_argument("rows_dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    frame = CaptureFrame.from_capture(args.captures_dir)
    actual, weather = frame.actuals(), frame.weather
    dfl = train_defaults(load_config())
    try:
        cal = hd.country_holidays(dfl["country"], subdiv=dfl["canton"], years=range(2025, 2028))
    except Exception:  # noqa: BLE001 — unknown subdivision: national calendar
        cal = hd.country_holidays(dfl["country"], years=range(2025, 2028))
    rows = pd.concat([pd.read_pickle(p) for p in sorted(args.rows_dir.glob("wf_*.pkl"))], ignore_index=True)
    rows = apply_c_to_wf(rows, actual, weather, holidays=set(cal.keys()))
    w = weather.set_index("timestamp")["temp_c"]
    daily_temp = w.groupby(w.index.normalize()).mean()
    x = ws.day_ahead(ws.attach_actuals(rows, actual, daily_temp))
    x = x[(x["day"] >= HOLDOUT_A[0]) & (x["day"] <= HOLDOUT_A[1])]
    table = ws.day_table(x)
    summ = ws.summarize(table)
    win = window_table(x.dropna(subset=["y", "p50"]))
    cold_days = table[table["cold"].astype(bool)]

    def pct(tab, arm, metric):
        r = ws.paired(tab, arm, "base", metric=metric)
        return r or {"pct": np.nan, "lo": np.nan, "hi": np.nan, "days": 0}

    floors = {m: abs(pct(table, "jit", m)["pct"]) for m in ("mae3", "abs_bias")}
    floors["cold_abs_bias"] = abs(pct(cold_days, "jit", "abs_bias")["pct"])
    res: dict = {"floors": floors, "summary": summ.round(3).to_dict(orient="index"), "arms": {}}
    for arm in FINALISTS:
        p3 = pct(table, arm, "mae3")
        cold = pct(cold_days, arm, "abs_bias")
        wg = window_guardrail(win, arm)
        g1 = not np.isfinite(cold["pct"]) or cold["pct"] <= floors["cold_abs_bias"]
        g2 = p3["pct"] <= floors["mae3"]  # holdout A is entirely current season
        g3 = wg["pass"]
        passed = bool(p3["pct"] <= 2.0 and p3["lo"] < 5.0 and g1 and g2 and g3)
        res["arms"][arm] = {
            "mae3": p3,
            "cold_abs_bias": cold,
            "windows": wg,
            "cold_gate": ws.cold_gate(summ.loc[arm]),
            "guardrails": {"g1": bool(g1), "g2": bool(g2), "g3": bool(g3)},
            "pass": passed,
        }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "two_tier_holdoutA.json").write_text(json.dumps(res, indent=1, default=float))
    with pd.option_context("display.width", 200):
        print(summ.round(3).to_string())
    print(
        json.dumps(
            {
                a: {"mae3": v["mae3"], "pass": v["pass"], "guardrails": v["guardrails"], "cold_gate": v["cold_gate"]}
                for a, v in res["arms"].items()
            },
            indent=1,
            default=float,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
