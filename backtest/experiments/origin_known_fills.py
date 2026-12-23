"""#123 item 3: forecasts with ORIGIN_KNOWN_FILLS on and off, the capture check and the post-deploy holdout.

    PYTHONPATH=apps:. python -m backtest.experiments.origin_known_fills run <captures> --fills off \\
        --start 2026-12-11 --end 2026-12-31 --out <data>/backtest/origin_known_fills
    ... run <captures> --fills on --start ... --end ... --out ...
    ... score <captures> --out ... --since 2026-12-18
    ... replay <captures> --predict-id 20261210T170105000000Z

``run`` is ``backtest.walkforward`` with the live constant patched, one process per setting; ``walkforward.py`` itself
stays untouched because it is part of the hashed shadow arm code. ``score`` prints the EM verdict of ``fills`` (on)
against ``base`` (off) and then the frozen holdout outcome. ``replay`` shows which setting reproduces a live capture.
"""

from __future__ import annotations

import argparse
import contextlib
from collections.abc import Sequence
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from backtest import capture_replay as cr
from backtest import em_score as es
from backtest import shadow as sh
from backtest import walkforward as wf
from backtest import wf_score as ws
from backtest.capture_frame import CaptureFrame

# isort: split
from energy_forecast import model as ef_model  # needs apps/ on sys.path (backtest.env, imported above)

MIN_DAYS = 14
DAY_MISS_RAISE_KWH = 0.5
HIGH_LOAD_KWH = 30.0
CONTEXTS = tuple(ws.EM_CONTEXTS.values())


def fills(on: bool) -> contextlib.AbstractContextManager:
    """ORIGIN_KNOWN_FILLS set to *on*, patched where the model reads it."""
    return mock.patch.object(ef_model, "ORIGIN_KNOWN_FILLS", bool(on))


def load(out: Path) -> pd.DataFrame:
    """Rows of one on/off run: ``off/base`` → ``base``, ``off/s1`` → ``s1``, ``on/base`` → ``fills``."""
    parts = []
    for folder, arm, label in (("off", "base", "base"), ("off", "s1", "s1"), ("on", "base", "fills")):
        files = sorted((Path(out) / folder).glob(f"wf_{arm}_*.pkl"))
        if not files:
            raise FileNotFoundError(f"no wf_{arm}_*.pkl in {Path(out) / folder}")
        if len(files) > 1:
            raise ValueError(f"several wf_{arm}_*.pkl in {Path(out) / folder}: use a new --out folder per window")
        parts.append(pd.read_pickle(files[0]).assign(arm=label))
    return pd.concat(parts, ignore_index=True)


def holdout_outcome(verdict: dict, score_ref: float) -> tuple[str, list[str]]:
    """KEEP, ROLLBACK? or EXTEND for one ``em_verdict`` result, with the reasons (rule frozen in the #123 plan)."""
    days, checks = verdict["days"], verdict["checks"]
    missing = [f"{c}: {days.get(c, 0)} of {MIN_DAYS} days" for c in CONTEXTS if days.get(c, 0) < MIN_DAYS]
    missing += [f"{k}: not computable" for k, ok in checks.items() if ok is None]
    if missing:
        return "EXTEND", missing
    failed = [k for k, ok in checks.items() if not ok and not k.endswith(":better")]
    day = [k for k in failed if k.endswith(":day_abs:noninf")]
    bad = [f"{k} failed" for k in failed if k not in day]
    if not verdict["score"] < score_ref:
        bad.append(f"score {verdict['score']:.2f} is not below {score_ref:.2f} kWh")
    notes = []
    for k in day:
        diff = verdict["metrics"][k.removesuffix(":noninf")]["diff"]
        raise_it = ", raise to the owner" if diff > DAY_MISS_RAISE_KWH else ""
        notes.append(f"{k.split(':')[0]} day window {diff:+.2f} kWh{raise_it}")
    return ("ROLLBACK?", bad + notes) if bad else ("KEEP", notes)


def _run(a: argparse.Namespace) -> int:
    on = a.fills == "on"
    argv = [str(a.captures_dir), "--start", a.start, "--end", a.end, "--out", str(a.out / a.fills)]
    argv += ["--arms", *(a.arms or (["base"] if on else ["base", "s1"]))]
    if a.capture_id:
        argv += ["--capture-id", a.capture_id]
    with fills(on):
        return wf.main(argv)


def _score(a: argparse.Namespace) -> int:
    frame = CaptureFrame.from_capture(a.captures_dir, a.capture_id)
    weather, actuals, since = frame.weather, frame.actuals(), pd.Timestamp(a.since)
    daily_temp = weather["temp_c"].groupby(pd.to_datetime(weather["timestamp"]).dt.normalize()).mean()
    rows = load(a.out)
    res = es.em_score_rows(rows, actuals, daily_temp, since, ref="base", noise="s1")
    print(es.report(res))
    if res["reason"] == "no complete decision window":
        print(f"\nHOLDOUT: EXTEND — {res['reason']}")
        return 0
    if res["reason"]:  # no rows, or rows of different arm code: an input error, not an outcome
        return 1
    verdict = next(v for v in res["verdicts"] if v["arm"] == "fills")
    ref = [
        verdict["metrics"].get(f"{c}:{m}", {}).get("ref", np.nan) for c in CONTEXTS for m in ("day_abs", "night_abs")
    ]
    outcome, reasons = holdout_outcome(verdict, float(np.sum(ref)))
    print(f"\nHOLDOUT: {outcome} — {'; '.join(reasons) or 'all checks hold'}")
    scored = ws.attach_actuals(rows, actuals, daily_temp)
    table = ws.day_table(ws.day_ahead(scored[scored["day"] >= since])).xs("fills", level="arm")
    high = table.loc[table["y"] >= HIGH_LOAD_KWH, ["y", "bias"]]
    print(f"days of {HIGH_LOAD_KWH:.0f} kWh or more (bias = forecast - actual, kWh):")
    print(high.round(2).to_string() if len(high) else "none")
    return 0


def _replay(a: argparse.Namespace) -> int:
    capture = cr._capture_mod()
    sidecar = next(
        (s for s in capture.list_captures(a.captures_dir, "predict") if s["capture_id"] == a.predict_id), None
    )
    if sidecar is None:
        raise SystemExit(f"no predict capture {a.predict_id}")
    ref = cr.reference_dir_for(a.captures_dir, sidecar)
    if ref is None:
        raise SystemExit(f"no reference model for {a.predict_id}")
    payload, _ = capture.load_capture(a.captures_dir, "predict", a.predict_id)
    init = cr._model_init_for(a.captures_dir, sidecar.get("last_trained"))
    live = payload["model_predictions"]["predicted_kwh"].to_numpy(dtype=float)
    matches = []
    for on in (True, False):
        with fills(on):
            rows = sh._forecast(Path(ref), payload, init)
        diff = float(np.abs(rows["p50"].to_numpy() - live).max())
        totals = rows.groupby(rows["ts"].dt.normalize())["p50"].sum().to_numpy()
        name = "fills on" if on else "fills off"
        print(f"{name:<10} max diff to live {diff:.2e} kWh/h   today {totals[0]:.2f}   tomorrow {totals[1]:.2f} kWh")
        if diff <= sh.PARITY_TOL_KWH:
            matches.append(name)
    print(
        f"live = {' and '.join(matches)}" if matches else "live matches neither: compare the sidecar's versions first"
    )
    if a.expect:
        return 0 if f"fills {a.expect}" in matches else 1
    return 0 if matches else 1


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m backtest.experiments.origin_known_fills")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="walk-forward with the fills on or off")
    p.add_argument("--fills", choices=("on", "off"), required=True)
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--arms", nargs="+", help="default: base s1 (off), base (on)")
    p.set_defaults(func=_run)
    s = sub.add_parser("score", help="EM verdict and holdout outcome of one on/off run")
    s.add_argument("--since", required=True, help="first scored target day")
    s.set_defaults(func=_score)
    for x in (p, s):
        x.add_argument("--out", type=Path, required=True)
        x.add_argument("--capture-id")
    r = sub.add_parser("replay", help="compare one live capture with the fills on and off")
    r.add_argument("--predict-id", required=True)
    r.add_argument("--expect", choices=("on", "off"), help="exit 1 unless live matches this setting")
    r.set_defaults(func=_replay)
    for x in (p, s, r):
        x.add_argument("captures_dir", type=Path)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
