"""Guard around a shadow run: check library versions before it, report its exit code to HA after it.

    python -m backtest.shadow_guard check data/captures        # 3 if live's versions differ from this env, else 0
    python -m backtest.shadow_guard report 1 <log> --captures data/captures --out data/backtest/shadow --started <epoch>
                                                               # creates or dismisses an HA notification, always 0

Run by ``shadow_nightly.sh`` in the env that replays the captures, because that is the env being checked. ``report``
needs ``EM_HA_TOKEN`` in the environment; without it nothing is sent. The token is never printed.

A parity failure (exit 2) is not alerted when it is only a rounding difference, see ``rounding_only``. It is decided
here and not in ``shadow``, whose code hash must stay the same during a scoring window. The rows keep parity FAIL.
Backtest modules are imported only there: an import error in them fails the run and must still be reported.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from energy_forecast import capture

VERSION_MISMATCH = 3
SERVICE_URL = "http://homeassistant:8123/api/services/persistent_notification/"
FAILED_ID = "hef_shadow"
PARITY_ID = "hef_shadow_parity"  # never dismissed here: the next good run would hide the failure
LOG_LINES = 5
RTOL = 1e-9  # rounding between live (ARM) and this machine (x86) is about 1e-15, a real input change far larger
MAX_EXPLAINED = 10  # a check takes seconds and shadow_nightly.sh allows 120 s; more failures than this always alert
MODEL_FILES = ("energy_model.pkl", "energy_model_q10.pkl", "energy_model_q90.pkl")
# trained or carried state the point forecast uses, byte-identical across both CPU types
STATE_FILES = (
    "clusterer.pkl",
    "regime_model.pkl",
    "heating_thresholds.json",
    "physics_calibration.json",
    "physics_schedule.json",
)
META_IGNORED = ("last_trained", "library_versions", "last_mae", "last_cv_mae")  # the scores follow the later trees
# per hour, a sanity cap only: on 2026-12-25 last-digit noise moved forecasts by up to 0.65 and so did a planted input
# error, so the training comparison decides, not the size
ROUNDING_MAX_KWH = 1.0
MESSAGES = {
    1: "a capture failed or the pull failed.",
    2: "base did not reproduce what live computed. Dismiss this yourself once it is explained.",
    VERSION_MISMATCH: "library versions differ from live, the run was skipped. "
    'See backtest/README.md, section "Library versions".',
    137: "killed, out of memory.",
}


def check(captures_dir: Path) -> int:
    """Compare this env with the versions the newest predict capture was served with."""
    captures = capture.list_captures(captures_dir, "predict")
    changes = capture.version_changes(captures[-1].get("versions") or {}) if captures else []
    if not changes:
        return 0
    print(f"library versions differ (live -> this env): {', '.join(changes)}")
    return VERSION_MISMATCH


def _same(a, b) -> bool:
    """Equal up to rounding, through dicts, lists and frames."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list | tuple) and isinstance(b, list | tuple):
        return len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, pd.DataFrame) and isinstance(b, pd.DataFrame):
        return _same(a.to_dict("list"), b.to_dict("list"))
    if isinstance(a, float) and isinstance(b, float):
        return bool(np.isclose(a, b, rtol=RTOL, atol=1e-12, equal_nan=True))
    return type(a) is type(b) and bool(a == b or (pd.isna(a) and pd.isna(b)))


def _fingerprint(model_file: Path) -> dict:
    """What a saved LightGBM model tells about its training: settings, feature ranges, first tree, tree count.

    The first tree holds the split, row count, summed weight and weighted target mean of every node, so another target,
    weight or feature value shows up here. Rounding can only change it by moving a row across a split this early, and
    that is rare: the trees split on ever smaller differences. Early stopping sets the number of trees, and rounding can
    change it, so it is kept apart from the other settings.
    """
    model = pickle.loads(model_file.read_bytes())
    dump = model.booster_.dump_model(num_iteration=1)
    settings = model.get_params()
    return {
        "trees": settings.pop("n_estimators"),
        "settings": settings,
        "features": dump["feature_names"],
        "feature ranges": dump["feature_infos"],
        "first tree": dump["tree_info"][0],
    }


def _training_difference(base: Path, ref: Path) -> str | None:
    """The first thing that shows *base* was not trained on what live's model *ref* was trained on.

    The number of trees comes last: rounding alone can change it, but so can an input error that shows nowhere else.
    """
    for name in STATE_FILES:
        mine, live = ((d / name).read_bytes() if (d / name).exists() else None for d in (base, ref))
        if mine != live:
            return name
    mine, live = (pickle.loads((d / "meta.pkl").read_bytes()) for d in (base, ref))
    for key in sorted((mine.keys() | live.keys()) - set(META_IGNORED)):
        if key not in mine or key not in live or not _same(mine[key], live[key]):
            return f"meta.pkl: {key}"
    trees = {}
    for name in MODEL_FILES:
        mine, live = _fingerprint(base / name), _fingerprint(ref / name)
        n_mine, n_live = mine.pop("trees"), live.pop("trees")
        for key in mine:
            if not _same(mine[key], live[key]):
                return f"{name}: {key}"
        trees[name] = n_mine, n_live
    for name, (n_mine, n_live) in trees.items():
        if n_mine != n_live:
            # one number is chosen for all three models, so rounding changes all of them alike
            hint = "; possibly rounding, possibly another input" if len(set(trees.values())) == 1 else ""
            return f"{name}: {n_mine} trees, live has {n_live}{hint}"
    return None


def rounding_only(captures_dir: Path, out: Path, predict_id: str) -> tuple[bool, str]:
    """Whether the parity failure of *predict_id* is only a rounding difference between two CPU types, and why.

    Live trains on ARM and the runner on x86, so features differ in the last digits. Rarely that moves a row across a
    tree split and the retrained ``base`` differs visibly. It is harmless when live's own model still reproduces the
    forecast here, nothing shows that ``base`` was trained differently, and the difference is as small as such noise
    makes it.
    """
    from . import capture_replay as cr
    from .shadow import PARITY_TOL_KWH

    payload, sidecar = loaded = capture.load_capture(captures_dir, "predict", predict_id)
    ref = cr.reference_dir_for(captures_dir, sidecar)
    if ref is None:
        return False, "live's own model was not captured"
    live = payload["model_predictions"]

    def difference(model_dir: Path) -> float:
        preds = cr.replay_predict(captures_dir, predict_id, model_dir, loaded=loaded)
        if not (np.isfinite(preds["predicted_kwh"]).all() and np.isfinite(live["predicted_kwh"]).all()):
            return float("inf")
        return cr._max_abs_diff(preds, live)

    if (served := difference(ref)) > PARITY_TOL_KWH:
        return False, f"live's own model does not reproduce the forecast either (max {served:.3g} kWh/h)"
    base = out / "models" / "base" / ref.name.removesuffix(".ref")
    if changed := _training_difference(base, ref):
        return False, f"base was not trained like live ({changed})"
    if (diff := difference(base)) > ROUNDING_MAX_KWH:
        return False, f"base differs by up to {diff:.3g} kWh/h, more than rounding explains"
    return True, f"rounding difference, max {diff:.3g} kWh/h"


def explain_parity(captures_dir: Path, out: Path, started: float) -> tuple[int, list[str]]:
    """Exit code to report for a run that ended with 2, and one line per failed capture.

    *started* is when that run began (epoch seconds); an older ``status.json`` belongs to another run and is not used.
    2 unless every failure is a rounding difference; then what the run would have returned without them. Anything that
    cannot be checked counts as a real failure.
    """
    try:
        path = out / "status.json"
        if path.stat().st_mtime < started:
            return 2, ["parity not checked: this run wrote no status"]
        status = json.loads(path.read_text())
        failed = [cid for cid, parity in status["parity"].items() if parity == "FAIL"]
    except (OSError, ValueError, KeyError, AttributeError) as exc:
        return 2, [f"parity not checked: {type(exc).__name__}: {exc}"]
    if len(failed) > MAX_EXPLAINED:
        return 2, [f"{len(failed)} parity failures, too many to check here"]
    harmless, lines = bool(failed), []
    for cid in failed:
        try:
            ok, why = rounding_only(captures_dir, out, cid)
        except Exception as exc:  # noqa: BLE001  (a crashed check must not hide the failure)
            ok, why = False, f"not checked: {type(exc).__name__}: {exc}"
        harmless &= ok
        lines.append(f"parity FAIL {cid}: {why}")
    if not harmless:
        return 2, lines
    return (1 if status.get("errors") or status.get("pull_exit") else 0), lines


def _post(service: str, body: dict) -> None:
    token = os.environ.get("EM_HA_TOKEN", "").strip()
    if not token:
        print("EM_HA_TOKEN not set, no alert sent")
        return
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    try:
        req = urllib.request.Request(SERVICE_URL + service, data=json.dumps(body).encode(), headers=headers)
        with urllib.request.urlopen(req, timeout=10):
            pass
    except Exception as exc:  # noqa: BLE001  (an alert must never fail the run)
        # not str(exc): http.client puts an invalid header, i.e. the token, into its message
        detail = getattr(exc, "code", None) or getattr(exc, "reason", "")
        print(f"no alert sent: {type(exc).__name__} {detail}")


def report(
    code: int,
    log_path: Path,
    captures_dir: Path | None = None,
    out: Path | None = None,
    started: float | None = None,
) -> int:
    """Tell HA how the run ended. Never fails. With the last three given, a parity failure is explained first."""
    reasons: list[str] = []
    if code == 2 and captures_dir is not None and out is not None and started is not None:
        code, reasons = explain_parity(captures_dir, out, started)
        print("\n".join([*reasons, *([] if code == 2 else ["only rounding differences, no parity alert"])]))
    if code == 0:
        _post("dismiss", {"notification_id": FAILED_ID})
        return 0
    try:
        tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-LOG_LINES:])
    except OSError:
        tail = "(no log)"
    why = "".join(f"\n- {line}" for line in reasons) if code == 2 else ""
    _post(
        "create",
        {
            "title": "HA Energy Forecast: shadow parity FAIL" if code == 2 else "HA Energy Forecast: shadow run failed",
            "message": f"Shadow run: {MESSAGES.get(code, f'unexpected exit code {code}.')}{why}\n\n```\n{tail}\n```",
            "notification_id": PARITY_ID if code == 2 else FAILED_ID,
        },
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m backtest.shadow_guard", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check")
    p.add_argument("captures_dir", type=Path)
    p = sub.add_parser("report")
    p.add_argument("exit_code", type=int)
    p.add_argument("log_path", type=Path)
    p.add_argument("--captures", type=Path, default=None, help="with --out and --started: explain a parity failure")
    p.add_argument("--out", type=Path, default=None, help="output folder of the shadow run")
    p.add_argument("--started", type=float, default=None, help="start of the shadow run, epoch seconds")
    args = ap.parse_args(argv)
    return (
        check(args.captures_dir)
        if args.cmd == "check"
        else report(args.exit_code, args.log_path, args.captures, args.out, args.started)
    )


if __name__ == "__main__":
    raise SystemExit(main())
