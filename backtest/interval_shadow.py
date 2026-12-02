"""Score calibrated vs shipped P10/P90 block bands from live predict captures (#121), with a pre-registered verdict.

    PYTHONPATH=apps:. python -m backtest.interval_shadow data/captures \
        --pred-history data/pred_history.json --since 2026-12-03

Read-only, no HA contact, no credentials. Needs the live env (unpickles captures). Per local day the first predict
capture at/after 06 h and the first at/after 18 h are the two runs; captures whose ``bands`` status is not
``shadow``/``live`` are skipped. Verdict rule (fixed before any data):

    INCONCLUSIVE  if n_days < 14
    PASS          if IS_c <= 0.9 * IS_s and above_c <= 0.15 and below_c <= 0.20 and max_week_above_c <= 0.25
    FAIL          otherwise
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

MIN_DAYS = 14
IS_RATIO = 0.9
MAX_ABOVE = 0.15
MAX_BELOW = 0.20
MAX_WEEK_ABOVE = 0.25
IS_PENALTY = 10.0
RUN_HOURS = (6, 18)
OK_STATUS = ("shadow", "live")
BLOCKS = [f"{h:02d}_{h + 3:02d}" for h in range(0, 24, 3)]


def _capture_mod():
    from energy_forecast import capture

    return capture


def _runs(sidecars: list[dict], now_of) -> list[tuple[pd.Timestamp, int, dict]]:
    """First capture per (local day, run hour); *now_of* returns the capture's naive local now."""
    picked: dict[tuple[pd.Timestamp, int], tuple[pd.Timestamp, dict]] = {}
    for sc in sidecars:
        now = now_of(sc)
        if now is None:
            continue
        day = now.normalize()
        for rh in RUN_HOURS:
            if now.hour >= rh and (day, rh) not in picked:
                picked[(day, rh)] = (now, sc)
    return [(d, rh, sc) for (d, rh), (_, sc) in sorted(picked.items())]


def collect(root: Path, since: pd.Timestamp) -> pd.DataFrame:
    """One row per (run, block): p50 plus shipped (``_s``) and calibrated (``_c``) low/high.

    Tomorrow rows also carry the day totals (``day_*``) for the report-only daily coverage.
    """
    capture = _capture_mod()
    since = pd.Timestamp(since)
    sidecars = capture.list_captures(Path(root), "predict")
    payloads: dict[str, dict] = {}

    def _load(sc):
        if sc["capture_id"] not in payloads:
            payloads[sc["capture_id"]] = capture.load_capture(Path(root), "predict", sc["capture_id"])[0]
        return payloads[sc["capture_id"]]

    def now_of(sc):
        ts = sc.get("ts_utc")
        if ts is None:
            return None
        try:
            now = pd.Timestamp(_load(sc)["now_local"])
        except Exception:
            return None
        return now if now.normalize() >= since.normalize() else None

    rows: list[dict] = []
    seen_runs: set[tuple[pd.Timestamp, int]] = set()
    # first capture at/after each run hour among captures with usable bands
    usable = []
    for sc in sidecars:
        now = now_of(sc)
        if now is None:
            continue
        bands = _load(sc).get("bands")
        if not bands or bands.get("status") not in OK_STATUS or not bands.get("shipped") or not bands.get("calibrated"):
            continue
        usable.append(sc)
    for run_day, run_hour, sc in _runs(usable, now_of):
        if (run_day, run_hour) in seen_runs:
            continue
        seen_runs.add((run_day, run_hour))
        payload = _load(sc)
        now = pd.Timestamp(payload["now_local"])
        pub = payload["published_predictions"]
        p = pd.Series(
            pub["predicted_kwh"].to_numpy(float), index=pd.to_datetime(pub["timestamp"]).dt.floor("h").to_numpy()
        )
        bands = payload["bands"]
        s, c = bands["shipped"], bands["calibrated"]
        tomorrow = run_day + pd.Timedelta(days=1)
        for day, tag, is_tomorrow in ((run_day, "today", False), (tomorrow, "tomorrow", True)):
            for key in BLOCKS:
                start = day + pd.Timedelta(hours=int(key[:2]))
                if not is_tomorrow and start <= now:
                    continue
                hours = pd.date_range(start, periods=3, freq="h")
                p50 = float(p.reindex(hours).sum())
                try:
                    row = dict(
                        run_day=run_day,
                        run_hour=run_hour,
                        block_start=start,
                        p50=p50,
                        lo_s=s[f"blocks_{tag}_low"][key],
                        hi_s=s[f"blocks_{tag}_high"][key],
                        lo_c=c[f"blocks_{tag}_low"][key],
                        hi_c=c[f"blocks_{tag}_high"][key],
                    )
                    if is_tomorrow:
                        row.update(
                            day_lo_s=s["tomorrow_low"],
                            day_hi_s=s["tomorrow_high"],
                            day_lo_c=c["tomorrow_low"],
                            day_hi_c=c["tomorrow_high"],
                        )
                except (KeyError, TypeError):
                    continue
                rows.append(row)
    return pd.DataFrame(rows)


def load_actuals(pred_history_path: Path) -> pd.Series:
    """The ``actuals`` series of pred_history.json (naive local hourly index)."""
    data = json.loads(Path(pred_history_path).read_text())
    act = data.get("actuals") or {}
    s = pd.Series({pd.Timestamp(k): float(v) for k, v in act.items()}, dtype=float)
    return s.sort_index()


def _block_actual(actuals: pd.Series, start: pd.Timestamp, hours: int = 3) -> float:
    vals = actuals.reindex(pd.date_range(start, periods=hours, freq="h"))
    return float(vals.sum()) if vals.notna().all() else np.nan


def _pinball(q: float, y: pd.Series, f: pd.Series) -> float:
    d = y - f
    return float(np.maximum(q * d, (q - 1) * d).mean())


def _side(y: pd.Series, lo: pd.Series, hi: pd.Series, week: pd.Series) -> dict:
    above = y > hi
    below = y < lo
    width = hi - lo
    score = width + IS_PENALTY * (lo - y).clip(lower=0) + IS_PENALTY * (y - hi).clip(lower=0)
    return dict(
        cover=float((~above & ~below).mean()),
        below=float(below.mean()),
        above=float(above.mean()),
        width=float(width.mean()),
        pin10=_pinball(0.1, y, lo),
        pin90=_pinball(0.9, y, hi),
        IS=float(score.mean()),
        max_week_above=float(above.groupby(week).mean().max()),
    )


def score_shadow(rows: pd.DataFrame, actuals: pd.Series) -> dict:
    """Coverage, width and interval score of both sides on rows whose block has all 3 actual hours."""
    res: dict = {"n_days": 0, "n_rows": 0}
    if rows is None or rows.empty:
        return res
    rows = rows.copy()
    rows["y"] = [_block_actual(actuals, b) for b in rows["block_start"]]
    rows = rows[rows["y"].notna()]
    if rows.empty:
        return res
    week = rows["block_start"].dt.strftime("%G-W%V")
    res["n_days"] = int(rows["run_day"].nunique())
    res["n_rows"] = int(len(rows))
    for side in ("s", "c"):
        m = _side(rows["y"], rows[f"lo_{side}"], rows[f"hi_{side}"], week)
        res.update({f"{k}_{side}": v for k, v in m.items() if k != "max_week_above"})
        if side == "c":
            res["max_week_above_c"] = m["max_week_above"]
    if "day_lo_s" in rows:
        t = rows.dropna(subset=["day_lo_s"]).copy()
        t["day"] = t["block_start"].dt.normalize()
        t = t.drop_duplicates(["run_day", "run_hour", "day"])
        t["yd"] = [_block_actual(actuals, d, 24) for d in t["day"]]
        t = t[t["yd"].notna()]
        for side in ("s", "c"):
            res[f"day_cover_{side}"] = (
                float(((t["yd"] >= t[f"day_lo_{side}"]) & (t["yd"] <= t[f"day_hi_{side}"])).mean()) if len(t) else None
            )
        res["n_day_rows"] = int(len(t))
    return res


def verdict(res: dict) -> str:
    """Pre-registered: INCONCLUSIVE below 14 days, PASS only if every criterion holds, else FAIL."""
    if res.get("n_days", 0) < MIN_DAYS:
        return "INCONCLUSIVE"
    ok = (
        res["IS_c"] <= IS_RATIO * res["IS_s"]
        and res["above_c"] <= MAX_ABOVE
        and res["below_c"] <= MAX_BELOW
        and res["max_week_above_c"] <= MAX_WEEK_ABOVE
    )
    return "PASS" if ok else "FAIL"


def report(res: dict) -> str:
    if not res.get("n_rows"):
        return "interval shadow: no scored rows yet\nverdict: INCONCLUSIVE"
    lines = [f"days scored: {res['n_days']}  block rows: {res['n_rows']}", ""]
    lines.append(f"{'':<10}{'shipped':>10}{'calibrated':>12}")
    for k in ("cover", "below", "above", "width", "pin10", "pin90", "IS"):
        lines.append(f"{k:<10}{res[k + '_s']:>10.3f}{res[k + '_c']:>12.3f}")
    lines.append(f"max week above (calibrated): {res['max_week_above_c']:.3f}")
    if res.get("day_cover_s") is not None:
        lines.append(
            f"tomorrow daily coverage (report only): shipped {res['day_cover_s']:.2f}, "
            f"calibrated {res['day_cover_c']:.2f}  (n={res['n_day_rows']})"
        )
    lines += ["", f"verdict: {verdict(res)}"]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="capture root, e.g. data/captures")
    ap.add_argument("--pred-history", type=Path, required=True)
    ap.add_argument("--since", required=True, help="first run day, YYYY-MM-DD")
    args = ap.parse_args(argv)
    rows = collect(args.root, pd.Timestamp(args.since))
    print(report(score_shadow(rows, load_actuals(args.pred_history))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
