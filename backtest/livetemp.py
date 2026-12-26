"""#134: would a live outdoor temperature improve the first hours of the forecast? Offline replay, no training.

    python -m backtest.livetemp fetch  <station.csv> --entity sensor.<station temperature>      # needs EM_HA_TOKEN
    python -m backtest.livetemp run    data/captures --station <station.csv> --out <folder>
    python -m backtest.livetemp report data/captures --out <folder> --shadow data/backtest/shadow

Every predict capture is served twice by the model that served it live: as captured (``base``) and with the first
hours of ``temp_c`` moved towards the station (``livetemp``). ``run`` only does captures without a rows file. The
decision rule was fixed on 2026-12-26 (docs/superpowers/plans/2026-12-26-134-livetemp-replay.md); do not tune it.
``fetch`` reads HA's long-term statistics and nothing else. ``run`` and ``report`` need the env that matches the HA
host and never contact HA.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from . import capture_replay as cr
from . import shadow as sh
from . import wf_score as ws
from .capture_frame import CaptureFrame, IncompleteModelError, load_model
from .env import TZ, frozen_now

USED_SINCE = pd.Timestamp("2026-11-15")  # window of the 2026-12-12 estimate: information only
FRESH_SINCE = pd.Timestamp("2026-12-13")
MIN_DAYS = 28
MISS_C = 2.0
MIN_MISS_DAYS = 5
MIN_GAIN_PCT = 1.0
SWING_TOL_PCT = 2.0
GATE_TOL_PCT = 0.5
GATE = (-12.0, 6.0)
LEADS = 6  # leads 0-5: the hours the correction can reach
ARM = "livetemp"


# ── station values ───────────────────────────────────────────────────────────


def station_series(stats: Sequence[dict]) -> pd.Series:
    """HA hourly statistics rows (``start`` in ms, ``mean``) as means indexed by naive local hour start."""
    idx = pd.to_datetime([r["start"] for r in stats], unit="ms", utc=True).tz_convert(TZ).tz_localize(None)
    s = pd.Series([r["mean"] for r in stats], index=idx, dtype=float, name="temp_c")
    return s.groupby(level=0).mean()  # the repeated hour when clocks go back


def fetch(entity: str, path: Path, start: str, url: str) -> int:
    import websockets

    async def read() -> dict:
        async with websockets.connect(url, max_size=2**27) as sock:
            await sock.recv()
            await sock.send(json.dumps({"type": "auth", "access_token": os.environ["EM_HA_TOKEN"]}))
            if json.loads(await sock.recv()).get("type") != "auth_ok":
                raise RuntimeError("HA websocket authentication failed")
            request = dict(
                id=1,
                type="recorder/statistics_during_period",
                start_time=f"{start}T00:00:00Z",
                statistic_ids=[entity],
                period="hour",
                types=["mean"],
            )
            await sock.send(json.dumps(request))
            return json.loads(await sock.recv())["result"]

    rows = asyncio.run(read()).get(entity, [])
    if not rows:
        raise RuntimeError("HA has no hourly statistics for this entity")
    series = station_series(rows)
    series.to_csv(path, index_label="timestamp")
    return len(series)


# ── the arm ──────────────────────────────────────────────────────────────────


def station_offset(forecast_df: pd.DataFrame, station: pd.Series, origin: pd.Timestamp) -> float:
    """Station minus served temperature over the last full hour before *origin*; NaN if either is missing."""
    prev = origin - pd.Timedelta(hours=1)
    temp = pd.Series(forecast_df["temp_c"].to_numpy(dtype=float), index=pd.to_datetime(forecast_df["timestamp"]))
    served = temp.reindex([prev, origin]).mean(skipna=False)
    return float(station.get(prev, np.nan)) - float(served)


def correct(forecast_df: pd.DataFrame, offset: float, origin: pd.Timestamp) -> pd.DataFrame:
    """Copy of *forecast_df* with *offset* added to ``temp_c``: full trust first, then fading out."""
    from energy_forecast.const import SENSOR_BLEND_HOURS, SENSOR_FULL_TRUST_HOURS

    out = forecast_df.copy()
    if not np.isfinite(offset):
        return out
    lead = (pd.to_datetime(out["timestamp"]) - origin) / pd.Timedelta(hours=1)
    weight = ((SENSOR_BLEND_HOURS - lead) / (SENSOR_BLEND_HOURS - SENSOR_FULL_TRUST_HOURS)).clip(0.0, 1.0)
    out["temp_c"] = out["temp_c"] + offset * weight.where(lead >= 0, 0.0)
    return out


def _serve(model, payload: dict, tz: str, forecast_df: pd.DataFrame) -> pd.DataFrame:
    kwargs = copy.deepcopy({**payload["predict_kwargs"], "forecast_df": forecast_df})
    with frozen_now(payload["now_local"], tz):
        preds = model.predict(**kwargs, _prepared=model._prepare_prediction_X(**kwargs))
    ts = pd.to_datetime(preds["timestamp"]).dt.tz_localize(None).to_numpy()
    return pd.DataFrame({"ts": ts, "p50": preds["predicted_kwh"].to_numpy(dtype=float)})


def replay(root: Path, sidecar: dict, ref: Path, station: pd.Series, init_cache: dict) -> pd.DataFrame:
    """Rows of both arms for one predict capture. Each arm gets a freshly loaded model."""
    payload, _ = cr._capture_mod().load_capture(root, "predict", sidecar["capture_id"])
    init = cr._model_init_for(root, sidecar.get("last_trained"), init_cache)
    origin = sh._naive_local(payload["now_local"]).floor("h")
    served = payload["predict_kwargs"]["forecast_df"]
    offset = station_offset(served, station, origin)
    parts = []
    for arm, weather in (("base", served), (ARM, correct(served, offset, origin))):
        with tempfile.TemporaryDirectory() as tmp:
            model, _ = load_model(ref, Path(tmp), init)
            parts.append(_serve(model, payload, init.get("timezone", TZ), weather).assign(arm=arm))
    live = payload["model_predictions"]["predicted_kwh"].to_numpy(dtype=float)
    base = parts[0]["p50"].to_numpy()
    same = len(base) == len(live) and np.abs(base - live).max() <= cr.PREDICT_TOL_KWH
    rows = pd.concat(parts, ignore_index=True)
    rows["origin"], rows["offset"], rows["parity"] = origin, offset, "PASS" if same else "FAIL"
    rows["lead"] = ((rows["ts"] - origin) / pd.Timedelta(hours=1)).astype(int)
    return rows


def hourly_captures(sidecars: Sequence[dict], since: pd.Timestamp) -> list[dict]:
    """The first predict capture of each local hour from *since* on that ran without a retrain in progress."""
    slots: dict[pd.Timestamp, dict] = {}
    for sc in sorted(sidecars, key=lambda s: s["ts_utc"]):
        hour = sh._naive_local(sc["ts_utc"]).floor("h")
        if hour >= since and not sc.get("retrain_in_progress"):
            slots.setdefault(hour, sc)
    return list(slots.values())


def run(root: Path, out: Path, station: pd.Series, since: pd.Timestamp, part: tuple[int, int] = (0, 1)) -> dict:
    """Replay every capture without a rows file. *part* ``(i, n)`` takes every n-th capture, for parallel runs."""
    rows_dir = Path(out) / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    status: dict = dict(done=0, waiting=0, no_model=0, other_libraries=0, parity_failed=[], errors={})
    cache: dict = {}
    refs: dict = {}
    todo = hourly_captures(cr._capture_mod().list_captures(root, "predict"), since)[part[0] :: part[1]]
    for sc in todo:
        path = rows_dir / f"{sc['capture_id']}.pkl"
        if path.exists():
            continue
        if sh._naive_local(sc["ts_utc"]).floor("h") > station.index.max() + pd.Timedelta(hours=1):
            status["waiting"] += 1  # station values not fetched yet: do it in a later run
            continue
        want = sc.get("last_trained")
        if want not in refs:
            refs[want] = cr.reference_dir_for(root, sc)
        if refs[want] is None:
            status["no_model"] += 1
            continue
        try:
            rows = replay(root, sc, refs[want], station, cache)
        except IncompleteModelError:  # replay it in the env of its library versions (README, "Library versions")
            status["other_libraries"] += 1
            continue
        except Exception as exc:  # noqa: BLE001  one broken capture must not stop the run
            status["errors"][sc["capture_id"]] = f"{type(exc).__name__}: {exc}"
            continue
        sh._write(rows, path)
        status["done"] += 1
        if rows["parity"].iloc[0] != "PASS":
            status["parity_failed"].append(sc["capture_id"])
    return status


# ── decision ─────────────────────────────────────────────────────────────────


def intraday(rows: pd.DataFrame) -> pd.DataFrame:
    """3 h-block MAE over leads 0-5 per origin: columns ``base``, ``livetemp``, ``offset``. Needs ``y``."""
    x = rows[(rows["lead"] < LEADS) & rows["arm"].isin(["base", ARM])].dropna(subset=["y"])
    x = x.assign(err=x["p50"] - x["y"], block=x["lead"] // 3)
    g = x.groupby(["arm", "origin", "block"])["err"].agg(["sum", "size"])
    full = g["size"].eq(3).groupby(level=["arm", "origin"]).sum().eq(LEADS // 3)
    mae = g["sum"].abs().groupby(level=["arm", "origin"]).mean()[full].unstack("arm")
    return mae.reindex(columns=["base", ARM]).dropna().join(rows.groupby("origin")["offset"].first())


def gain(per: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean intraday MAE of both arms, the change in percent and the upper end of its day-bootstrap 95 % CI (kWh)."""
    if per.empty:
        return dict(n=0, days=0, base=np.nan, arm=np.nan, pct=np.nan, ci_hi=np.nan)
    diff = per[ARM] - per["base"]
    by_day = diff.groupby(per.index.normalize()).agg(["sum", "size"]).to_numpy(dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(by_day), (n_boot, len(by_day)))
    sums = by_day[idx].sum(axis=1)
    base = float(per["base"].mean())
    return dict(
        n=len(per),
        days=len(by_day),
        base=base,
        arm=float(per[ARM].mean()),
        pct=100 * float(diff.mean()) / base,
        ci_hi=float(np.percentile(sums[:, 0] / sums[:, 1], 97.5)),
    )


def _gate_distance(pct: float) -> float:
    return ws._gate_distance(pct, *GATE)


def decide(rows: pd.DataFrame, em: dict, swing: pd.DataFrame) -> dict:
    """The rule of 2026-12-26 on fresh *rows* (with ``y``), the EM verdict dict and the next-day swing table."""
    per = intraday(rows)
    miss = per[per["offset"].abs() > MISS_C]
    counts = dict(days=int(per.index.normalize().nunique()), miss_days=int(miss.index.normalize().nunique()))
    if counts["days"] < MIN_DAYS or counts["miss_days"] < MIN_MISS_DAYS:
        return dict(verdict="INCONCLUSIVE", **counts, checks={}, all=None, miss=None)
    total, missed = gain(per), gain(miss)
    noninf = [v for k, v in em["checks"].items() if k.endswith(":noninf")]
    arm_pct, base_pct = (em["gate_pct"].get(a) for a in (ARM, "base"))
    rng = swing["range"]
    checks: dict[str, bool | None] = {
        "intraday better": bool(total["pct"] <= -MIN_GAIN_PCT and total["ci_hi"] < 0),
        "better on misses": bool(missed["pct"] < 0),
        "EM non-inferior": None if len(noninf) < 6 or None in noninf else all(noninf),
        "swing": bool(rng[ARM] <= rng["base"] * (1 + SWING_TOL_PCT / 100)) if {ARM, "base"} <= set(rng.index) else None,
        "bias gate": None
        if arm_pct is None or base_pct is None
        else bool(_gate_distance(arm_pct) <= _gate_distance(base_pct) + GATE_TOL_PCT),
    }
    verdict = "INCONCLUSIVE" if None in checks.values() else "PASS" if all(checks.values()) else "FAIL"
    return dict(verdict=verdict, **counts, checks=checks, all=total, miss=missed)


def evaluate(rows: pd.DataFrame, noise: pd.DataFrame, actuals: pd.Series, daily_temp: pd.Series, since) -> dict:
    """Attach actuals and the seed arm, then ``decide`` on origins from *since* on."""
    rows = rows[(rows["parity"] == "PASS") & (rows["origin"] >= since)]
    if not noise.empty:
        noise = noise[(noise["arm"] == "s1") & noise["origin"].isin(rows["origin"].unique())]
    both = ws.attach_actuals(pd.concat([rows, noise], ignore_index=True), actuals, daily_temp)
    table = ws.day_table(ws.day_ahead(both))
    swing = ws.next_day_swing(both)
    return decide(both, ws.em_verdict(ws.em_windows(both), table, swing, ARM), swing)


def _line(label: str, g: dict) -> str:
    return (
        f"{label:<22} {g['n']:>5} origins {g['days']:>3} days  base {g['base']:.3f}  livetemp {g['arm']:.3f} kWh  "
        f"{g['pct']:+.1f} %  (CI upper end {g['ci_hi']:+.4f} kWh)"
    )


def report(rows: pd.DataFrame, noise: pd.DataFrame, actuals: pd.Series, daily_temp: pd.Series) -> str:
    failed = rows[(rows["parity"] != "PASS") & (rows["origin"] >= FRESH_SINCE)]["origin"].nunique()
    missing = rows.loc[rows["offset"].isna(), "origin"].nunique()
    n = rows["origin"].nunique()
    lines = [f"origins {n}, fresh ones that do not reproduce live {failed} (left out), no station value {missing}", ""]
    # older app code served part of this window: both arms run on today's code, so the comparison still holds
    used = rows[(rows["origin"] >= USED_SINCE) & (rows["origin"] < FRESH_SINCE)]
    if not used.empty:
        per = intraday(ws.attach_actuals(used, actuals, daily_temp))
        big = per["offset"].abs() > MISS_C
        last = FRESH_SINCE - pd.Timedelta(days=1)
        lines.append(f"used window {USED_SINCE:%m-%d}..{last:%m-%d}, information only (today's app code)")
        lines += [_line("  all", gain(per)), _line(f"  offset > {MISS_C:g} °C", gain(per[big])), ""]
    if not (rows["origin"] >= FRESH_SINCE).any():
        return "\n".join([*lines, "fresh window: no origins yet"])
    res = evaluate(rows, noise, actuals, daily_temp, FRESH_SINCE)
    lines.append(
        f"fresh window since {FRESH_SINCE:%Y-%m-%d}: {res['days']} of {MIN_DAYS} days, offsets above {MISS_C:g} °C "
        f"on {res['miss_days']} of {MIN_MISS_DAYS} days"
    )
    if res["all"] is None:
        return "\n".join([*lines, "INCONCLUSIVE: not enough data, error figures are withheld until then"])
    lines += [_line("  all", res["all"]), _line(f"  offset > {MISS_C:g} °C", res["miss"])]
    lines += [f"  {name}: {ok}" for name, ok in res["checks"].items()]
    return "\n".join([*lines, res["verdict"]])


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m backtest.livetemp", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fetch", help="station hourly means from HA (read-only)")
    p.add_argument("csv", type=Path)
    p.add_argument("--entity", required=True)
    p.add_argument("--start", default="2026-11-01")
    p.add_argument("--url", default="ws://homeassistant:8123/api/websocket")
    p = sub.add_parser("run", help="replay captures")
    p.add_argument("captures_dir", type=Path)
    p.add_argument("--station", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("I", "N"))
    p = sub.add_parser("report", help="used window and verdict")
    p.add_argument("captures_dir", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shadow", type=Path, required=True, help="shadow output folder, for the seed arm s1")
    args = ap.parse_args(argv)
    if args.cmd == "fetch":
        print(f"{fetch(args.entity, args.csv, args.start, args.url)} hourly station values written to {args.csv}")
        return 0
    if args.cmd == "run":
        station = pd.read_csv(args.station, index_col="timestamp", parse_dates=True)["temp_c"]
        status = run(args.captures_dir, args.out, station, USED_SINCE, tuple(args.part))
        print(json.dumps(status, indent=1))
        return 1 if status["errors"] else 0
    rows = sh.load_rows(args.out)
    if rows.empty:
        print("no rows: run first")
        return 1
    frame = CaptureFrame.from_capture(args.captures_dir)
    weather = frame.weather
    daily_temp = weather["temp_c"].groupby(pd.to_datetime(weather["timestamp"]).dt.normalize()).mean()
    print(report(rows, sh.load_rows(args.shadow), frame.actuals(), daily_temp))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
