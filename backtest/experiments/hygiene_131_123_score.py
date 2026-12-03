"""Score the hygiene_131_123 walk-forward rows with the pre-registered rules (docs/analysis/2026-12-02-131-123-...).

    PYTHONPATH=apps:. /home/jovyan/my_envs/ha-energy-forecast-live/bin/python \\
        -m backtest.experiments.hygiene_131_123_score data/captures --capture-id <id> --out data/backtest/hyg_131_123
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .. import wf_score as ws
from ..capture_frame import CaptureFrame
from ..env import DATA_DIR
from .hygiene_131_123 import discharge_repair, repaired_actuals

FIRST_DAY = pd.Timestamp("2026-10-08")
RECENT_DAY = pd.Timestamp("2026-11-16")
AFFECTED_END = pd.Timestamp("2026-10-16")
EM_ARMS = ("repair131", "keeplag", "keepall", "base_live", "keeplag_head", "keeplag_gap")
WEEKLY = ("weekly_gap", "weekly_gapfix")


def load(out: Path) -> pd.DataFrame:
    return pd.concat([pd.read_pickle(p) for p in sorted(out.glob("wf_*.pkl"))], ignore_index=True)


def accuracy_pass(v: dict) -> bool:
    noninf = [ok for k, ok in v["checks"].items() if k.endswith(":noninf")]
    better = [ok for k, ok in v["checks"].items() if k.endswith(":better")]
    return bool(noninf) and all(noninf) and any(bool(b) for b in better)


def hygiene_guards(
    summary: pd.DataFrame, swing: pd.DataFrame, em_sum: pd.DataFrame, arm: str, ref: str, noise: str = "jit"
) -> dict:
    jit_d = abs(summary.loc[noise, "cold_bias_pct"] - summary.loc["base", "cold_bias_pct"])
    cold = summary.loc[arm, "cold_bias_pct"] - summary.loc[ref, "cold_bias_pct"] <= max(1.0, jit_d) + 1e-9
    sw = swing.loc[arm, "range"] <= max(swing.loc[ref, "range"], swing.loc[noise, "range"]) + 1e-9
    p90a = em_sum.xs(arm, level="arm")["p90_exceed"]
    p90r = em_sum.xs(ref, level="arm")["p90_exceed"]
    p90 = bool(((p90a - p90r) <= 0.03 + 1e-9).all())
    return dict(cold=bool(cold), swing=bool(sw), p90=p90)


def verdict_lines(v: dict) -> list[str]:
    out = [f"  em_verdict {v['verdict']}  score {v['score']:.2f}  days {v['days']}  gate {v['gate_pct']}"]
    for k, m in v["metrics"].items():
        flag = "".join(s for s, key in (("N", f"{k}:noninf"), ("B", f"{k}:better")) if v["checks"].get(key))
        out.append(
            f"    {k:<24} arm {m['arm']:.3f} ref {m['ref']:.3f} diff {m['diff']:+.3f} ci_hi {m['ci_hi']:+.3f} "
            f"noise {m['noise'] if m['noise'] is None else round(m['noise'], 3)} margin {m['margin']:.3f} [{flag}]"
        )
    guards = {k: ok for k, ok in v["checks"].items() if not k.endswith((":noninf", ":better"))}
    out.append(f"    em guards: {guards}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("captures_dir", type=Path)
    ap.add_argument("--capture-id")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--noise", default="jit", help="noise arm for em_verdict and the guards (owner rule: s1)")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR, help="dir with correction_stats_131.csv + caches")
    ap.add_argument("--first-day", default=str(FIRST_DAY.date()), help="first scored target day")
    args = ap.parse_args(argv)

    frame = CaptureFrame.from_capture(args.captures_dir, args.capture_id)
    delta = discharge_repair(args.data_dir)
    actuals = repaired_actuals(frame.actuals(), delta)
    print(
        f"repair: {len(delta)} h, {delta.sum():.1f} kWh; in capture target: "
        f"{int(delta.index.isin(frame.actuals().index).sum())} h"
    )
    w = frame.weather
    daily_temp = w["temp_c"].groupby(pd.to_datetime(w["timestamp"]).dt.normalize()).mean()

    rows = ws.attach_actuals(load(args.out), actuals, daily_temp)
    rows = rows[rows["day"] >= pd.Timestamp(args.first_day)]
    arms = sorted(rows["arm"].unique())
    print("arms:", arms, " origins per arm:", rows.groupby("arm")["origin"].nunique().to_dict())

    table = ws.day_table(ws.add_naive(ws.day_ahead(rows)))
    summary = ws.summarize(table)
    swing = ws.next_day_swing(rows)
    win = ws.em_windows(rows)
    em_sum = ws.em_summary(win)
    pd.set_option("display.width", 200)
    print("\n== day-ahead summary, all scored days\n", summary.round(3).to_string())
    print("\n== next-day swing\n", swing.round(3).to_string())
    print("\n== EM windows\n", em_sum.round(3).to_string())
    for label, lo, hi in (("recent >= 11-16", RECENT_DAY, None), ("affected 10-08..10-16", FIRST_DAY, AFFECTED_END)):
        t = (
            table[table.index.get_level_values("day") >= lo]
            if hi is None
            else table[(table.index.get_level_values("day") >= lo) & (table.index.get_level_values("day") <= hi)]
        )
        if t.empty:
            continue
        cols = ["days", "mae", "mae3", "daily_abs", "bias", "cold_days", "cold_bias_pct"]
        print(f"\n== summary {label}\n", ws.summarize(t)[cols].round(3).to_string())

    print("\n== paired vs base (%, 95 % week-bootstrap CI)")
    for arm in [a for a in arms if a not in ("base", "naive")]:
        ref = "weekly" if arm in WEEKLY else "base"
        for metric in ("mae3", "abs_bias", "mae"):
            p = ws.paired(table, arm, ref=ref, metric=metric)
            if p:
                print(
                    f"  {arm:<14} vs {ref:<7} {metric:<9} {p['pct']:+6.2f} % [{p['lo']:+.2f}, {p['hi']:+.2f}]  "
                    f"worse days {p['worse_days']}/{p['days']}"
                )

    print(f"\n== pre-registered decisions (noise arm: {args.noise})")
    for arm in [a for a in EM_ARMS if a in arms]:
        v = ws.em_verdict(win, table, swing, arm, ref="base", noise=args.noise)
        g = hygiene_guards(summary, swing, em_sum, arm, "base", args.noise)
        print(f"{arm}: EM-accuracy {'PASS' if accuracy_pass(v) else 'no'}  hygiene guards {g}")
        print("\n".join(verdict_lines(v)))
    if {"weekly", "weekly_gap", "weekly_gapfix"} <= set(arms):
        m = em_sum.groupby(level="arm")["mae3"].mean()
        jit_d = abs(m["jit"] - m["base"])
        gap = m["weekly_gap"] - m["weekly"]
        rec = (m["weekly_gap"] - m["weekly_gapfix"]) / gap if gap else float("nan")
        print(
            f"item 2: mean EM 3h MAE weekly {m['weekly']:.3f} gap {m['weekly_gap']:.3f} gapfix "
            f"{m['weekly_gapfix']:.3f}; gap cost {gap:+.3f} vs jit {jit_d:.3f}; gapfix recovers {rec:.0%}"
        )
        for arm in WEEKLY:
            v = ws.em_verdict(win, table, swing, arm, ref="weekly", noise="jit")
            print(f"{arm} vs weekly:")
            print("\n".join(verdict_lines(v)))
    # repair131: how much does the forecast move at all
    if "repair131" in arms:
        j = rows.pivot_table(index=["origin", "ts"], columns="arm", values="p50")[["base", "repair131", "jit"]].dropna()
        print(
            f"\nrepair131 |p50 - base| mean {(j['repair131'] - j['base']).abs().mean():.4f} kWh/h, signed "
            f"{(j['repair131'] - j['base']).mean():+.4f}; jit |p50 - base| {(j['jit'] - j['base']).abs().mean():.4f}"
        )
        for hrs, name in (((20, 21, 22, 23), "20-23 h"), ((6,), "06 h")):
            jj = j[j.index.get_level_values("ts").hour.isin(hrs)]
            print(f"  at {name}: signed {(jj['repair131'] - jj['base']).mean():+.4f} kWh/h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
