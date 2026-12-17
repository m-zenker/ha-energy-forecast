"""Zero-shot Chronos baseline: how far is the tuned LightGBM ahead of a generic pretrained forecaster?

Offline only, no app code changes. Three steps, two envs (torch stays out of both project envs):

    # 1. live env: hourly target + weather from a retrain capture, origins from existing walk-forward rows
    PYTHONPATH=apps:. <live-env python> -m backtest.experiments.chronos_baseline export data/captures \
        --rows data/backtest/rescore_on_fills_0108_0331/base/wf_base_0108_0331.pkl \
               data/backtest/wf_two_tier_holdoutA/wf_base_1109_1213.pkl \
        --out data/backtest/chronos
    # 2. chronos env (/home/jovyan/my_envs/hef-chronos): one rows CSV per arm and window
    PYTHONPATH=. /home/jovyan/my_envs/hef-chronos/bin/python -m backtest.experiments.chronos_baseline run \
        data/backtest/chronos --arms chronos2 bolt
    # 3. live env: em_score + wf_score against base, with the window's noise arm
    PYTHONPATH=apps:. <live-env python> -m backtest.experiments.chronos_baseline score \
        data/backtest/chronos data/captures

Arms: ``chronos2`` (Chronos-2, past target + past/future weather and calendar covariates), ``bolt`` (Chronos-Bolt
small, target history only), ``ens`` (hourly mean of ``base`` and ``chronos2``, built at scoring). Every arm sees
CONTEXT_H hours of history strictly before the origin hour and forecasts HORIZON_H hours from it. Weather is the
capture's archive weather, the same perfect weather the LightGBM arms get.

Pre-registered reading (2026-12-17, before any result): day-ahead mae3 / daily_abs / bias and em_score, paired
against ``base`` with the window's noise arm. ``chronos2`` within 2 % of ``base`` on mae3 in both windows means the
feature engineering is not paying for itself (a finding for the owner, no change); ``base`` clearly better closes
the item; ``ens`` beating ``base`` beyond the noise floor is noted for later only.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

CONTEXT_H = 28 * 24
HORIZON_H = 48
QUANTILES = (0.1, 0.5, 0.9)
WEATHER_COLS = (
    "temp_c",
    "precipitation_mm",
    "sunshine_min",
    "wind_kmh",
    "cloud_cover_pct",
    "direct_radiation_wm2",
    "humidity",
)
CALENDAR_COLS = ("hour_sin", "hour_cos", "weekend")
COVARIATES = WEATHER_COLS + CALENDAR_COLS
MODELS = {"chronos2": "amazon/chronos-2", "bolt": "amazon/chronos-bolt-small"}
SERIES_ID = "house"


# ── pure data preparation (no torch; tested in the project env) ──────────────
def build_inputs(actuals: pd.Series, weather: pd.DataFrame) -> pd.DataFrame:
    """Regular hourly frame ``timestamp, target, <weather>, <calendar>``; missing target hours stay NaN."""
    a = actuals[~actuals.index.duplicated(keep="last")].sort_index()
    w = weather.drop_duplicates("timestamp", keep="last").set_index("timestamp").sort_index()
    start = min(a.index.min(), w.index.min())
    end = max(a.index.max(), w.index.max())
    grid = pd.date_range(start.floor("h"), end.floor("h"), freq="h", name="timestamp")
    out = pd.DataFrame(index=grid)
    out["target"] = a.reindex(grid).astype(float)
    for col in WEATHER_COLS:
        out[col] = w[col].reindex(grid).astype(float).interpolate(limit=3, limit_area="inside")
    hour = grid.hour.to_numpy()
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["weekend"] = (grid.dayofweek >= 5).astype(float)
    return out.reset_index()


def window(
    inputs: pd.DataFrame,
    origin: pd.Timestamp,
    context_h: int = CONTEXT_H,
    horizon_h: int = HORIZON_H,
    min_history_h: int = 7 * 24,
):
    """``(context, future)`` for *origin*: context holds rows strictly before the origin hour (target + covariates),
    future the next *horizon_h* hours with covariates only. Raises if the future weather is incomplete."""
    hour = pd.Timestamp(origin).floor("h")
    ts = inputs["timestamp"]
    context = inputs[(ts >= hour - pd.Timedelta(hours=context_h)) & (ts < hour)].copy()
    future = inputs[(ts >= hour) & (ts < hour + pd.Timedelta(hours=horizon_h))].drop(columns="target").copy()
    if len(future) != horizon_h or future[list(COVARIATES)].isna().any().any():
        raise ValueError(f"incomplete future covariates at {hour}")
    if context["target"].notna().sum() < min_history_h:
        raise ValueError(f"less than {min_history_h} h of target history before {hour}")
    context.insert(0, "id", SERIES_ID)
    future.insert(0, "id", SERIES_ID)
    return context.reset_index(drop=True), future.reset_index(drop=True)


def to_rows(pred: pd.DataFrame, origin: pd.Timestamp, arm: str) -> pd.DataFrame:
    """Walk-forward rows (``ts, lead, p50, lo, hi, arm, origin, cutoff``) from a ``timestamp, 0.1, 0.5, 0.9``
    quantile frame; negative quantiles are clipped to 0 (consumption cannot be negative)."""
    pred = pred.sort_values("timestamp").reset_index(drop=True)
    origin = pd.Timestamp(origin)
    return pd.DataFrame(
        {
            "ts": pd.to_datetime(pred["timestamp"]).to_numpy(),
            "lead": np.arange(len(pred)),
            "p50": pred["0.5"].clip(lower=0).to_numpy(dtype=float),
            "lo": pred["0.1"].clip(lower=0).to_numpy(dtype=float),
            "hi": pred["0.9"].clip(lower=0).to_numpy(dtype=float),
            "arm": arm,
            "origin": origin,
            "cutoff": origin,  # zero-shot: nothing is trained, the "model" sees data up to the origin
        }
    )


def ensemble(a: pd.DataFrame, b: pd.DataFrame, name: str) -> pd.DataFrame:
    """Hourly mean of two arms' rows on their common ``(origin, ts)``; bands are averaged too."""
    keys = ["origin", "ts"]
    m = a.merge(b, on=keys, suffixes=("_a", "_b"))
    out = m[keys].copy()
    out["lead"] = m["lead_a"]
    for col in ("p50", "lo", "hi"):
        out[col] = (m[f"{col}_a"] + m[f"{col}_b"]) / 2
    out["arm"], out["cutoff"] = name, m["cutoff_a"]
    return out[["ts", "lead", "p50", "lo", "hi", "arm", "origin", "cutoff"]]


# ── steps ────────────────────────────────────────────────────────────────────
def _window_name(rows: pd.DataFrame) -> str:
    days = pd.to_datetime(rows["ts"]).dt.normalize()
    return f"{days.min():%m%d}_{days.max():%m%d}"


def cmd_export(args) -> int:
    from backtest.capture_frame import CaptureFrame

    frame = CaptureFrame.from_capture(args.captures, args.capture_id)
    args.out.mkdir(parents=True, exist_ok=True)
    inputs = build_inputs(frame.actuals(), frame.weather)
    inputs.to_csv(args.out / "inputs.csv", index=False)
    windows = {}
    for path in args.rows:
        rows = pd.read_pickle(path)
        windows[path.stem] = {
            "ref": str(path),
            "origins": sorted(str(o) for o in pd.to_datetime(rows["origin"]).unique()),
        }
    (args.out / "windows.json").write_text(json.dumps(windows, indent=1))
    print(
        f"inputs {inputs['timestamp'].min()} .. {inputs['timestamp'].max()}, {len(inputs)} h; windows {list(windows)}"
    )
    return 0


def _forecast(pipeline, arm: str, context: pd.DataFrame, future: pd.DataFrame) -> pd.DataFrame:
    common = dict(
        id_column="id",
        timestamp_column="timestamp",
        target="target",
        prediction_length=HORIZON_H,
        quantile_levels=list(QUANTILES),
    )
    if arm == "bolt":  # univariate: target history only, no future_df
        pred = pipeline.predict_df(context[["id", "timestamp", "target"]], **common)
    else:
        pred = pipeline.predict_df(context, future_df=future, **common)
    pred.columns = [str(c) for c in pred.columns]
    return pred


def cmd_run(args) -> int:
    import torch
    from chronos import BaseChronosPipeline

    torch.set_num_threads(args.threads)
    inputs = pd.read_csv(args.dir / "inputs.csv", parse_dates=["timestamp"])
    windows = json.loads((args.dir / "windows.json").read_text())
    for arm in args.arms:
        pipeline = BaseChronosPipeline.from_pretrained(MODELS[arm], device_map="cpu")
        for name, spec in windows.items():
            parts = []
            for o in spec["origins"]:
                origin = pd.Timestamp(o)
                context, future = window(inputs, origin)
                parts.append(to_rows(_forecast(pipeline, arm, context, future), origin, arm))
            rows = pd.concat(parts, ignore_index=True)
            path = args.dir / f"wf_{arm}_{_window_name(rows)}.csv"  # CSV: the two envs' pandas pickles differ
            rows.to_csv(path, index=False)
            print(f"{arm} {name}: {len(parts)} origins -> {path}")
    return 0


# per window: noise arm (name, rows) and first scored target day, both as the window's own scoring used them
NOISE_ARM = {
    "0107_0402": ("s1", "data/backtest/rescore_on_fills_0108_0331/s1/wf_s1_0108_0331.pkl"),
    "1108_1215": ("jit", "data/backtest/wf_two_tier_holdoutA/wf_jit_1109_1213.pkl"),
}
SCORE_SINCE = {"0107_0402": "2026-01-15", "1108_1215": "2026-11-16"}


def cmd_score(args) -> int:
    from backtest import em_score as es
    from backtest import wf_score as ws
    from backtest.capture_frame import CaptureFrame

    frame = CaptureFrame.from_capture(args.captures, args.capture_id)
    actual = frame.actuals()
    w = frame.weather
    daily_temp = w["temp_c"].groupby(pd.to_datetime(w["timestamp"]).dt.normalize()).mean()
    windows = json.loads((args.dir / "windows.json").read_text())
    for spec in windows.values():
        base = pd.read_pickle(spec["ref"]).assign(arm="base")
        key = _window_name(base)
        noise_name, noise_path = NOISE_ARM[key]
        arms = [base, pd.read_pickle(noise_path).assign(arm=noise_name)]
        for arm in ("chronos2", "bolt"):
            p = args.dir / f"wf_{arm}_{key}.csv"
            if p.exists():
                arms.append(pd.read_csv(p, parse_dates=["ts", "origin", "cutoff"]))
        if any(a["arm"].iloc[0] == "chronos2" for a in arms):
            arms.append(ensemble(base, next(a for a in arms if a["arm"].iloc[0] == "chronos2"), "ens"))
        rows = pd.concat(arms, ignore_index=True)
        since = pd.Timestamp(SCORE_SINCE[key])
        print(f"\n######## window {key}, scored target days from {since:%Y-%m-%d}, noise arm {noise_name}")
        scored = ws.attach_actuals(rows, actual, daily_temp)
        scored = scored[scored["day"] >= since]
        table = ws.day_table(ws.add_naive(ws.day_ahead(scored)))
        print(ws.summarize(table).to_string())
        for arm in sorted(set(rows["arm"]) - {"base"}):
            for metric in ("mae3", "mae", "abs_bias"):
                print(arm, metric, ws.paired(table, arm, metric=metric))
        print(es.report(es.em_score_rows(rows, actual, daily_temp, since, ref="base", noise=noise_name)))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m backtest.experiments.chronos_baseline", description=__doc__.splitlines()[0]
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export")
    ex.add_argument("captures", type=Path)
    ex.add_argument("--capture-id")
    ex.add_argument("--rows", type=Path, nargs="+", required=True, help="walk-forward base rows whose origins to reuse")
    ex.add_argument("--out", type=Path, required=True)
    run = sub.add_parser("run")
    run.add_argument("dir", type=Path)
    run.add_argument("--arms", nargs="+", default=list(MODELS), choices=sorted(MODELS))
    run.add_argument("--threads", type=int, default=4)
    sc = sub.add_parser("score")
    sc.add_argument("dir", type=Path)
    sc.add_argument("captures", type=Path)
    sc.add_argument("--capture-id")
    args = ap.parse_args(argv)
    return {"export": cmd_export, "run": cmd_run, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
