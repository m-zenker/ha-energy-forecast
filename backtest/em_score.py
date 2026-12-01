"""Score shadow rows with the EM decision rule (``wf_score.em_verdict``, owner-approved 2026-12-01).

    PYTHONPATH=apps:. python -m backtest.em_score data/captures --out data/backtest/shadow \
        [--out data/backtest/shadow_combo] [--since 2026-11-26]

Reads the rows of one or more shadow output folders (the first folder wins on a duplicate arm/origin), keeps origins
where ``base`` reproduced live and every arm is present, and prints the window summary and one verdict per arm,
ranked by ``score`` (day + night |error| summed over the two decision runs). Kept out of ``shadow.py`` on purpose:
that file is part of the arm-code hash, and editing it would make the running shadow window mixed.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from . import shadow as sh
from . import wf_score as ws


def load_folder(out: Path) -> pd.DataFrame:
    """Rows of a shadow output folder (``rows/*.pkl``) or of a walk-forward folder (``wf_*.pkl``)."""
    out = Path(out)
    if (out / "rows").is_dir():
        return sh.load_rows(out)
    files = sorted(out.glob("wf_*.pkl"))
    return pd.concat([pd.read_pickle(f) for f in files], ignore_index=True) if files else pd.DataFrame()


def merge_rows(parts: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate rows of several folders; the first folder wins on a duplicate (arm, origin, ts)."""
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True).drop_duplicates(["arm", "origin", "ts"], keep="first")


def em_score_rows(
    rows: pd.DataFrame,
    actuals: pd.Series,
    daily_temp: pd.Series,
    since: pd.Timestamp,
    ref: str = "base",
    noise: str = "s1",
    arms: Sequence[str] | None = None,
) -> dict:
    """Window summary and EM verdicts for every arm but *ref* and *noise*, best ``score`` first."""
    res: dict = dict(reason=None, codes=[], origins=0, summary=None, verdicts=[])
    if rows.empty:
        return {**res, "reason": "no rows"}
    if "parity" in rows:
        rows = rows[~rows["origin"].isin(rows.loc[rows["parity"] != "PASS", "origin"].unique())]
    per_origin = rows.groupby("origin")["arm"].nunique()
    rows = rows[rows["origin"].isin(per_origin.index[per_origin == rows["arm"].nunique()])]
    res["codes"] = sorted(rows["code"].unique()) if "code" in rows else []
    if len(res["codes"]) > 1:
        return {**res, "reason": f"rows come from different arm code: {', '.join(res['codes'])}"}
    rows = ws.attach_actuals(rows, actuals, daily_temp)
    rows = rows[rows["day"] >= pd.Timestamp(since)]
    res["origins"] = int(rows["origin"].nunique())
    win = ws.em_windows(rows)
    if win.empty:
        return {**res, "reason": "no complete decision window"}
    table, swing = ws.day_table(ws.day_ahead(rows)), ws.next_day_swing(rows)
    res["summary"] = ws.em_summary(win)
    names = arms or [a for a in win["arm"].unique() if a not in (ref, noise)]
    verdicts = [ws.em_verdict(win, table, swing, a, ref=ref, noise=noise) for a in names]
    res["verdicts"] = sorted(verdicts, key=lambda v: (pd.isna(v["score"]), v["score"]))
    return res


def report(res: dict) -> str:
    if res["reason"]:
        return f"EM rule: no verdict — {res['reason']}"
    lines = [f"origins scored: {res['origins']}  arm code: {', '.join(res['codes'])}", ""]
    lines += [res["summary"].round(2).to_string(), ""]
    for v in res["verdicts"]:
        failed = [k for k, ok in v["checks"].items() if ok is False and not k.endswith(":better")]
        better = [k.removesuffix(":better") for k, ok in v["checks"].items() if k.endswith(":better") and ok]
        days = ", ".join(f"{c} {n}" for c, n in v["days"].items())
        gate = ", ".join(f"{a} {p:+.1f} %" for a, p in v["gate_pct"].items())
        lines.append(f"{v['arm']:<22} {v['verdict']:<12} score {v['score']:.2f} kWh  days [{days}]  bias [{gate}]")
        lines.append(f"{'':<22} better: {', '.join(better) or '—'}   failed: {', '.join(failed) or '—'}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m backtest.em_score", description=__doc__.splitlines()[0])
    ap.add_argument("captures_dir", type=Path)
    ap.add_argument(
        "--out", type=Path, action="append", required=True, help="shadow or walk-forward folder (repeatable)"
    )
    ap.add_argument("--since", default=sh.DEFAULT_SINCE, help="first target day")
    ap.add_argument("--ref", default="base")
    ap.add_argument("--noise", default="s1")
    ap.add_argument("--arms", nargs="+", default=None)
    args = ap.parse_args(argv)
    from .capture_frame import CaptureFrame

    frame = CaptureFrame.from_capture(args.captures_dir)
    weather = frame.weather
    daily_temp = weather["temp_c"].groupby(pd.to_datetime(weather["timestamp"]).dt.normalize()).mean()
    rows = merge_rows([load_folder(o) for o in args.out])
    res = em_score_rows(rows, frame.actuals(), daily_temp, pd.Timestamp(args.since), args.ref, args.noise, args.arms)
    print(report(res))
    return 0 if res["reason"] is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
