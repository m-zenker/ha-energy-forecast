#!/usr/bin/env python3
"""Cold-onset C gate check (docs/superpowers/plans/2026-10-15-cold-onset-forecast-fixes-index.md §2–4).

Reads data/ (populated by pull_ha_data.py) and the HA recorder (EM_HA_TOKEN) and reports:
  1. Per-target-day bias (Σpred − Σact, scaled to kWh/day) from pred_history.json, using the
     index's fixed hour mask (06/07/20/21 h + EV-charging hours ±1 h); cold day = mean temp < 13.5 °C.
     The mask and the 13.5 °C threshold apply only to this descriptive per-day table. The gate
     verdict is the ROADMAP #118 relative gate from backtest.live_gate (pooled cold-day bias within
     −12 % … +6 % of consumption over ≥ 14 cold days, cold = daily mean ≤ 10 °C, unmasked,
     appliance-free actuals); it replaced the absolute [−3, +1] kWh/day band on 2026-11-15.
  2. Hour-of-day bias profile, pre- vs post-deploy.
  3. 3 h-block band coverage from the `tomorrow` block sensors + their p10/p90 sensors
     (snapshot at --snapshot-hour on the day before each target day).

pred_history keeps the first prediction per hour once it enters the ≤ 25 h horizon, so the lead
is 24–25 h, and hours already stored before the deploy keep their pre-deploy value: "post" counts
from deploy + 24 h (rounded to the hour), not from the deploy itself.

Usage (data/ resolves to the main checkout's, also from a worktree):
  python -I scripts/pull_ha_data.py
  EM_HA_TOKEN=... python -I scripts/check_cold_onset_gate.py [--deploy "2026-10-16 05:51"] \
      [--baseline-from 2026-10-08] [--days 2026-10-17 2026-10-19] [--no-bands]
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import pickle
import sys
import urllib.parse
import urllib.request

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "apps")]  # works under `python -I`

import _share  # noqa: E402

SCRIPT_META = {
    "lifecycle": "check",
    "purpose": "cold-onset C gate: per-day bias, #118 relative gate verdict, 3 h-block band coverage",
    "reads": "data/ (pred_history.json, models/meta.pkl, ev_*.csv), HA REST /api/history/period",
    "writes": "nothing",
    "creds": ["EM_HA_TOKEN (band check only)"],
    "live_writes": False,
}

DATA_DIR = _share.default_data_dir()
HA_URL = os.environ.get("EM_HA_URL", "http://homeassistant:8123")
TZ = "Europe/Zurich"
MASK_HOURS = [6, 7, 20, 21]  # battery counter-reset repair window (plan A)
COLD_BELOW_C = 13.5  # learned heating-season on_below
EV_MIN_KWH = 0.05
BAND_TARGET = 0.90
BLOCKS = [f"{h:02d}_00_{h + 3:02d}_00" for h in range(0, 24, 3)]


# ── Data loading ──────────────────────────────────────────────────────────────


def load_pred_history() -> tuple[pd.Series, pd.Series]:
    ph = json.loads((DATA_DIR / "pred_history.json").read_text())
    pred = pd.Series({pd.Timestamp(k): v for k, v in ph["pred"].items()}).sort_index()
    act = pd.Series({pd.Timestamp(k): v for k, v in ph["actuals"].items()}).sort_index()
    return pred, act


def load_outdoor_temp() -> pd.Series:
    """Hourly outdoor temp from the live model's weather_tail (≈ last 17 days)."""
    with open(DATA_DIR / "models" / "meta.pkl", "rb") as f:
        meta = pickle.load(f)
    return meta["weather_tail"].set_index("timestamp")["temp_c"]


def load_ev_mask() -> set[pd.Timestamp]:
    files = list(DATA_DIR.glob("ev_*.csv"))
    if not files:
        return set()
    ev = pd.read_csv(files[0], parse_dates=["timestamp"])
    hours = set(ev.loc[ev["kwh"] > EV_MIN_KWH, "timestamp"].dt.floor("1h"))
    return {h + pd.Timedelta(hours=k) for h in hours for k in (-1, 0, 1)}


def ha_history(entity_ids: list[str], start: pd.Timestamp, end: pd.Timestamp) -> dict[str, pd.Series]:
    """Recorder history as naive local-time Series. Note: the API defaults to a 1-day window
    when end_time is omitted, so it is always passed."""
    token = os.environ.get("EM_HA_TOKEN")
    if not token:
        raise RuntimeError("EM_HA_TOKEN not set")
    s_utc = start.tz_localize(TZ).tz_convert("UTC").isoformat()
    e_utc = end.tz_localize(TZ).tz_convert("UTC").isoformat()
    q = urllib.parse.urlencode(
        {"end_time": e_utc, "filter_entity_id": ",".join(entity_ids), "minimal_response": "", "no_attributes": ""}
    )
    url = f"{HA_URL}/api/history/period/{urllib.parse.quote(s_utc)}?{q}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.load(r)
    out = {}
    for series in data:
        if not series:
            continue
        idx = [pd.Timestamp(x["last_changed"]).tz_convert(TZ).tz_localize(None) for x in series]
        out[series[0]["entity_id"]] = pd.to_numeric(
            pd.Series([x["state"] for x in series], index=idx), errors="coerce"
        ).sort_index()
    return out


# ── Analysis ──────────────────────────────────────────────────────────────────


def bias_table(pred, act, temp, ev_mask, post_from, baseline_from) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.DataFrame({"pred": pred, "act": act}).dropna()
    df = df[df.index >= baseline_from]
    df["masked"] = df.index.hour.isin(MASK_HOURS) | df.index.isin(ev_mask)
    df["post"] = df.index >= post_from
    rows = []
    for d, g in df.groupby(df.index.date):
        k = g[~g.masked]
        t_mean = temp[temp.index.date == d].mean()
        err = k.pred - k.act
        rows.append(
            {
                "day": str(d),
                "phase": "post" if g.post.all() else ("mixed" if g.post.any() else "pre"),
                "hours": len(g),
                "scored": len(k),
                "ev_h": int(g.index.isin(ev_mask).sum()),
                "t_mean": round(t_mean, 1),
                "cold": bool(t_mean < COLD_BELOW_C),
                "bias_h": round(err.mean(), 3),
                "bias_day": round(err.mean() * 24, 2),
                "mae": round(err.abs().mean(), 3),
                "pred_sum": round(g.pred.sum(), 1),
                "act_sum": round(g.act.sum(), 1),
            }
        )
    return pd.DataFrame(rows).set_index("day"), df


def band_table(act, days, snapshot_hour) -> pd.DataFrame:
    ents = []
    for b in BLOCKS:
        ents += [
            f"sensor.ha_energy_forecast_energy_forecast_tomorrow_{b}",
            f"sensor.ha_energy_forecast_tomorrow_{b}_p10",
            f"sensor.ha_energy_forecast_tomorrow_{b}_p90",
        ]
    start = days[0] - pd.Timedelta(days=1)
    hist = ha_history(ents, start, days[-1] + pd.Timedelta(days=1))
    missing = [e for e in ents if e not in hist]
    if missing:
        print(f"WARNING: no history for {len(missing)} entities, e.g. {missing[0]}", file=sys.stderr)

    def at(eid, snap):
        s = hist.get(eid)
        s = s[s.index <= snap].dropna() if s is not None else None
        return float(s.iloc[-1]) if s is not None and len(s) else float("nan")

    rows = []
    for day in days:
        snap = day - pd.Timedelta(days=1) + pd.Timedelta(hours=snapshot_hour)
        for h, b in zip(range(0, 24, 3), BLOCKS):
            pt = at(f"sensor.ha_energy_forecast_energy_forecast_tomorrow_{b}", snap)
            lo = at(f"sensor.ha_energy_forecast_tomorrow_{b}_p10", snap)
            hi = at(f"sensor.ha_energy_forecast_tomorrow_{b}_p90", snap)
            a = act.reindex(pd.date_range(day + pd.Timedelta(hours=h), periods=3, freq="1h"))
            a_sum = a.sum() if a.notna().all() else None
            rows.append(
                {
                    "day": str(day.date()),
                    "block": b,
                    "pt": round(pt, 2),
                    "p10": round(lo, 2),
                    "p90": round(hi, 2),
                    "act": None if a_sum is None else round(a_sum, 2),
                    "pt_in": lo <= pt <= hi,
                    "act_in": None if a_sum is None else bool(lo <= a_sum <= hi),
                }
            )
    return pd.DataFrame(rows)


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deploy", default="2026-10-16 05:51", help="deploy time (local) of the change under test")
    ap.add_argument("--baseline-from", default="2026-10-08", help="first day of the pre-deploy baseline")
    ap.add_argument("--days", nargs=2, metavar=("FIRST", "LAST"), help="target days for band coverage")
    ap.add_argument("--snapshot-hour", type=int, default=6, help="hour on D-1 to read the tomorrow blocks")
    ap.add_argument("--no-bands", action="store_true", help="skip the HA recorder band check")
    args = ap.parse_args()
    pd.set_option("display.width", 220)

    post_from = (pd.Timestamp(args.deploy) + pd.Timedelta(hours=24)).ceil("1h")
    pred, act = load_pred_history()
    temp = load_outdoor_temp()
    table, df = bias_table(pred, act, temp, load_ev_mask(), post_from, pd.Timestamp(args.baseline_from))

    print(f"deploy {args.deploy} → post-deploy predictions from {post_from}")
    print(f"actuals until {act.index.max()}, weather until {temp.index.max()}\n")
    print("── Per-day bias (masked hours excluded; bias_day = mean bias/h × 24) ──")
    print(table.to_string())

    scored = df[~df.masked]
    cold = set(table.index[table.cold])
    is_cold = pd.Series([str(d) in cold for d in scored.index.date], index=scored.index)
    pre, post = scored[~scored.post & is_cold], scored[scored.post & is_cold]
    print("\n── Pooled cold-day bias ──")
    for name, x in (("pre", pre), ("post", post)):
        if len(x):
            b = (x.pred - x.act).mean()
            print(f"{name:5s} {len(x):4d} h  {b:+.3f} kWh/h  {b * 24:+.2f} kWh/day")

    print("\n── Gate verdict: #118 relative cold-day gate (backtest.live_gate) ──")
    try:
        from backtest import live_gate
    except ImportError:
        print("gate verdict needs backtest.live_gate: run this script from a checkout that has backtest/live_gate.py")
    else:
        live_gate.main([str(DATA_DIR), "--since", args.deploy, "--no-fetch"])

    def prof(x):
        return (x.pred - x.act).groupby(x.index.hour).mean().round(2)

    print("\n── Hour-of-day bias (kWh/h), cold days ──")
    print(
        pd.DataFrame(
            {
                "pre": prof(pre),
                "post": prof(post),
                "post_pred": post.pred.groupby(post.index.hour).mean().round(2),
                "post_act": post.act.groupby(post.index.hour).mean().round(2),
            }
        ).T.to_string()
    )

    if args.no_bands:
        return
    if args.days:
        days = list(pd.date_range(args.days[0], args.days[1]))
    else:
        days = list(pd.date_range(post_from.normalize(), act.index.max().normalize()))
    bands = band_table(act, days, args.snapshot_hour)
    print(f"\n── 3 h-block bands (tomorrow snapshot at {args.snapshot_hour:02d}:00 on D-1) ──")
    print(bands.to_string(index=False))
    pt_cov = bands.pt_in.mean()
    done = bands.dropna(subset=["act"])
    act_cov = done.act_in.astype(bool).mean() if len(done) else float("nan")
    print(
        f"\npoint inside [p10,p90]: {bands.pt_in.sum()}/{len(bands)} = {pt_cov:.1%} "
        f"({'PASS' if pt_cov >= BAND_TARGET else 'FAIL'} vs {BAND_TARGET:.0%})"
    )
    print(f"actual inside [p10,p90]: {int(done.act_in.astype(bool).sum())}/{len(done)} = {act_cov:.1%} (nominal 80%)")
    print("daily block sums:", done.groupby("day")[["pt", "act"]].sum().round(1).to_dict("index"))


if __name__ == "__main__":
    main()
