"""Does hef's hourly forecast shape split 3 h blocks better than an even split? Pre-registered gate for em.

    PYTHONPATH=apps:. python -m backtest.hourly_shape data/captures \
        --pred-history data/pred_history_archive_target.json

Read-only, no HA contact, no credentials. Needs the live env (unpickles captures). Spec:
``docs/superpowers/specs/2026-12-08-hourly-forecast-sensor-design.md`` §5.4.

Per complete local 3 h block, the predict capture nearest 24 h before the block start supplies the forecast
(``published_predictions``, the frame ``sensor.energy_forecast_hourly`` publishes). One capture per block, not per
hour: em's shares come from one snapshot, and each hour still counts once. Actuals come from the ``actuals`` key of
the pulled pred_history (target basis); the last actuals hour is dropped because it may still be in progress.
Each block's *actual* total is split by the forecast shape and by thirds, so only the shape is scored.

Verdict rule (fixed before the run, owner 2026-12-08):

    INCONCLUSIVE  if n_days < 14
    PASS          if mae_shape <= 0.97 * mae_even   (pooled hourly MAE)
    FAIL          otherwise

The 50/50 blend (P90 shares) and the shape gain at a 6 h lead (em reshapes today's blocks intra-day) are
reported for information only and never change the verdict.
"""

from __future__ import annotations

import argparse
import json
import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

MIN_DAYS = 14
MAX_RATIO = 0.97
LEAD_H = 24.0
INFO_LEAD_H = 6.0
TOL_H = 3.0
SLOTS = range(0, 24, 3)
KINDS = ("even", "shape", "blend")

Cap = tuple[pd.Timestamp, pd.Series]


def shares(f: np.ndarray, kind: str) -> np.ndarray:
    """Hourly shares of one block: even thirds, the forecast shape, or their 50/50 blend. Always sums to 1."""
    even = np.full(3, 1 / 3)
    if kind == "even":
        return even
    total = float(np.sum(f))
    shape = np.asarray(f, dtype=float) / total if total > 0 else even
    if kind == "shape":
        return shape
    if kind == "blend":
        return 0.5 * shape + 0.5 * even
    raise ValueError(kind)


def pick_capture(nows: pd.DatetimeIndex, block_start: pd.Timestamp, lead_h: float = LEAD_H) -> int | None:
    """Index of the capture nearest ``block_start - lead_h``; None when none is within TOL_H."""
    if len(nows) == 0:
        return None
    dist = np.abs((nows - (block_start - pd.Timedelta(hours=lead_h))).total_seconds())
    i = int(np.argmin(dist))
    return i if dist[i] <= TOL_H * 3600 else None


def block_rows(caps: list[Cap], actuals: pd.Series, lead_h: float = LEAD_H) -> pd.DataFrame:
    """One row per complete block: start, y0..y2 (actuals), f0..f2 (forecast from the picked capture)."""
    cols = ["start", "y0", "y1", "y2", "f0", "f1", "f2"]
    actuals = actuals.sort_index().iloc[:-1]  # newest hour may be in progress
    if not caps or actuals.empty:
        return pd.DataFrame(columns=cols)
    nows = pd.DatetimeIndex([c[0] for c in caps])
    first = nows.min().normalize() + pd.Timedelta(days=1)
    rows = []
    for day in pd.date_range(first, actuals.index.max().normalize(), freq="D"):
        for h in SLOTS:
            start = day + pd.Timedelta(hours=h)
            hours = pd.date_range(start, periods=3, freq="h")
            y = actuals.reindex(hours)
            if y.isna().any():
                continue
            i = pick_capture(nows, start, lead_h)
            if i is None:
                continue
            f = caps[i][1].reindex(hours)
            if f.isna().any():
                continue
            rows.append([start, *y.to_numpy(float), *f.to_numpy(float)])
    return pd.DataFrame(rows, columns=cols)


def score(rows: pd.DataFrame) -> dict:
    """Pooled hourly MAE of actual_total × shares for each kind, plus per-slot even/shape MAE."""
    res: dict = {"n_days": 0, "n_blocks": 0, "per_slot": {}}
    if rows is None or rows.empty:
        return res
    y = rows[["y0", "y1", "y2"]].to_numpy(float)
    f = rows[["f0", "f1", "f2"]].to_numpy(float)
    tot = y.sum(axis=1, keepdims=True)
    err = {k: np.abs(tot * np.vstack([shares(r, k) for r in f]) - y) for k in KINDS}
    res["n_days"] = int(pd.DatetimeIndex(rows["start"]).normalize().nunique())
    res["n_blocks"] = int(len(rows))
    for k in KINDS:
        res[f"mae_{k}"] = float(err[k].mean())
    for k in ("shape", "blend"):
        res[f"gain_{k}"] = 1 - res[f"mae_{k}"] / res["mae_even"] if res["mae_even"] > 0 else 0.0
    slot = pd.DatetimeIndex(rows["start"]).hour.to_numpy()
    for h in sorted(set(slot)):
        m = slot == h
        res["per_slot"][int(h)] = (int(m.sum()), float(err["even"][m].mean()), float(err["shape"][m].mean()))
    return res


def verdict(res: dict) -> str:
    """Pre-registered: INCONCLUSIVE below 14 days, PASS if shaped MAE is at least 3 % below even, else FAIL."""
    if res.get("n_days", 0) < MIN_DAYS:
        return "INCONCLUSIVE"
    return "PASS" if res["mae_shape"] <= MAX_RATIO * res["mae_even"] else "FAIL"


def collect(root: Path) -> tuple[list[Cap], dict]:
    """(now_local, hourly p50 Series) per loadable predict capture, sorted by now; stats count unloadable ones."""
    from energy_forecast import capture

    stats = {"unloadable": 0}
    caps: list[Cap] = []
    for sc in capture.list_captures(Path(root), "predict"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)  # library-version drift, one per package
                payload = capture.load_capture(Path(root), "predict", sc["capture_id"])[0]
            now = pd.Timestamp(payload["now_local"])
            pub = payload["published_predictions"]
            p = pd.Series(
                pub["predicted_kwh"].to_numpy(float), index=pd.to_datetime(pub["timestamp"]).dt.floor("h").to_numpy()
            )
        except Exception:
            stats["unloadable"] += 1
            continue
        caps.append((now, p[~p.index.duplicated(keep="first")]))  # none expected; guard only
    caps.sort(key=lambda c: c[0])
    return caps, stats


def report(res: dict, stats: dict | None = None, info_gain: float | None = None) -> str:
    lines = []
    if stats:
        lines.append(f"captures unloadable: {stats.get('unloadable', 0)}")
    if not res.get("n_blocks"):
        return "\n".join([*lines, "hourly shape: no scored blocks", f"verdict: {verdict(res)}"])
    lines.append(f"days scored: {res['n_days']}  blocks: {res['n_blocks']}  lead: {LEAD_H:g} h")
    lines.append("")
    lines.append(f"{'split':<8}{'MAE kWh':>10}{'vs even':>10}")
    lines.append(f"{'even':<8}{res['mae_even']:>10.4f}{'':>10}")
    for k in ("shape", "blend"):
        tag = " (info only)" if k == "blend" else ""
        lines.append(f"{k:<8}{res['mae_' + k]:>10.4f}{-100 * res['gain_' + k]:>9.1f}%{tag}")
    lines.append("")
    lines.append(f"{'slot':<6}{'n':>4}{'even':>9}{'shape':>9}")
    for h, (n, e, s) in res["per_slot"].items():
        lines.append(f"{h:02d}    {n:>4}{e:>9.3f}{s:>9.3f}")
    if info_gain is not None:
        lines.append("")
        lines.append(f"shape vs even at {INFO_LEAD_H:g} h lead (info only): {-100 * info_gain:.1f}%")
    lines += ["", f"verdict: {verdict(res)}"]
    return "\n".join(lines)


def load_actuals(path: Path) -> pd.Series:
    """The ``actuals`` series of a pred_history JSON (naive local hourly index)."""
    act = json.loads(Path(path).read_text()).get("actuals") or {}
    return pd.Series({pd.Timestamp(k): float(v) for k, v in act.items()}, dtype=float).sort_index()


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="capture root, e.g. data/captures")
    ap.add_argument("--pred-history", type=Path, required=True)
    args = ap.parse_args(argv)
    caps, stats = collect(args.root)
    actuals = load_actuals(args.pred_history)
    res = score(block_rows(caps, actuals))
    info = score(block_rows(caps, actuals, INFO_LEAD_H)).get("gain_shape")
    print(report(res, stats, info))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
