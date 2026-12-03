"""Score the retrain-cadence phase sweep with its pre-registered rule (docs/analysis/2026-12-02-131-123-...).

    PYTHONPATH=apps:. <hef-live-env>/bin/python -m backtest.experiments.cadence_sweep_score \\
        data/captures --capture-id <id> --ref-out data/backtest/hyg_131_123 --out data/backtest/cadence_sweep
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .. import wf_score as ws
from ..capture_frame import CaptureFrame
from ..env import DATA_DIR
from .hygiene_131_123 import CADENCES, discharge_repair, repaired_actuals
from .hygiene_131_123_score import FIRST_DAY, hygiene_guards


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("captures_dir", type=Path)
    ap.add_argument("--capture-id")
    ap.add_argument("--ref-out", type=Path, required=True, help="dir holding wf_base_*.pkl and wf_s1_*.pkl")
    ap.add_argument("--out", type=Path, required=True, help="dir holding wf_cad*_*.pkl")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR, help="dir with correction_stats_131.csv + caches")
    ap.add_argument("--first-day", default=str(FIRST_DAY.date()))
    args = ap.parse_args(argv)

    frame = CaptureFrame.from_capture(args.captures_dir, args.capture_id)
    actuals = repaired_actuals(frame.actuals(), discharge_repair(args.data_dir))
    w = frame.weather
    daily_temp = w["temp_c"].groupby(pd.to_datetime(w["timestamp"]).dt.normalize()).mean()
    paths = [*args.ref_out.glob("wf_base_1*.pkl"), *args.ref_out.glob("wf_s1_*.pkl"), *args.out.glob("wf_cad*.pkl")]
    weekly = next(args.ref_out.glob("wf_weekly_1*.pkl"), None)
    raw = pd.concat([pd.read_pickle(p) for p in sorted(paths)], ignore_index=True)

    if weekly is not None and (args.out / weekly.name.replace("weekly", "cad7p0")).exists():
        a = pd.read_pickle(weekly).drop(columns="arm")
        b = pd.read_pickle(args.out / weekly.name.replace("weekly", "cad7p0")).drop(columns="arm")
        print(f"cad7p0 reproduces weekly bit for bit: {a.reset_index(drop=True).equals(b.reset_index(drop=True))}")

    rows = ws.attach_actuals(raw, actuals, daily_temp)
    rows = rows[rows["day"] >= pd.Timestamp(args.first_day)]
    table = ws.day_table(ws.add_naive(ws.day_ahead(rows)))
    summary = ws.summarize(table)
    swing = ws.next_day_swing(rows)
    win = ws.em_windows(rows)
    em_sum = ws.em_summary(win)

    d = abs(ws.paired(table, "s1", ref="base", metric="mae3")["pct"])
    print(f"seed distance d = |s1 - base| 3h MAE = {d:.2f} %\n")
    recs = []
    for n in CADENCES:
        for k in range(n):
            arm = f"cad{n}p{k}"
            if arm not in summary.index:
                continue
            p = ws.paired(table, arm, ref="base", metric="mae3")
            v = ws.em_verdict(win, table, swing, arm, ref="base", noise="s1")
            noninf = all(ok for key, ok in v["checks"].items() if key.endswith(":noninf"))
            g = hygiene_guards(summary, swing, em_sum, arm, "base", "s1")
            recs.append(
                dict(
                    n=n, phase=k, arm=arm, d_mae3_pct=p["pct"], lo=p["lo"], hi=p["hi"],
                    mae3=summary.loc[arm, "mae3"], cold_bias=summary.loc[arm, "cold_bias_pct"],
                    noninf=noninf, guards=all(g.values()), em=v["verdict"],
                )
            )  # fmt: skip
    df = pd.DataFrame(recs)
    pd.set_option("display.width", 200)
    print("base:", summary.loc["base", ["mae3", "cold_bias_pct"]].round(3).to_dict())
    print("s1:  ", summary.loc["s1", ["mae3", "cold_bias_pct"]].round(3).to_dict())
    print(df.round(3).to_string(index=False))

    print("\n== pre-registered verdict per N")
    robust = {}
    for n, g in df.groupby("n"):
        a = bool((g["d_mae3_pct"] < 0).all())
        b = g["d_mae3_pct"].mean() < -d
        c = bool(g["noninf"].all())
        e = bool(g["guards"].all())
        robust[n] = a and b and c and e
        print(
            f"N={n}: phases {len(g)}  mean {g['d_mae3_pct'].mean():+.2f} %  range [{g['d_mae3_pct'].min():+.2f}, "
            f"{g['d_mae3_pct'].max():+.2f}]  cold bias mean {g['cold_bias'].mean():+.1f} %  "
            f"(a) all<0 {a} (b) mean<-d {b} (c) noninf {c} (d) guards {e} -> {'ROBUST' if robust[n] else 'not robust'}"
        )
    sel = [n for n, ok in robust.items() if ok]
    if sel:
        best = min(sel, key=lambda n: df[df["n"] == n]["d_mae3_pct"].mean())
        print(f"\nselected for HEF-3: N={best}")
    else:
        print("\nnone robust -> cadence side finding closed (phase luck / noise)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
