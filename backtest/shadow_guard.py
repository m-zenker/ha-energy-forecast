"""Guard around a shadow run: check library versions before it, report its exit code to HA after it.

    python -m backtest.shadow_guard check data/captures        # 3 if live's versions differ from this env, else 0
    python -m backtest.shadow_guard report 1 <log> --captures data/captures --out data/backtest/shadow
                                                               # creates or dismisses an HA notification, always 0

Run by ``shadow_nightly.sh`` in the env that replays the captures, because that is the env being checked. ``report``
needs ``EM_HA_TOKEN`` in the environment; without it nothing is sent. The token is never printed.

A parity failure (exit 2) is not alerted when it is only a rounding difference, see ``rounding_only``. It is decided
here and not in ``shadow``, whose code hash must stay the same during a scoring window. The rows keep parity FAIL.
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

from . import capture_replay as cr
from .shadow import PARITY_TOL_KWH

VERSION_MISMATCH = 3
SERVICE_URL = "http://homeassistant:8123/api/services/persistent_notification/"
FAILED_ID = "hef_shadow"
PARITY_ID = "hef_shadow_parity"  # never dismissed here: the next good run would hide the failure
LOG_LINES = 5
MEDIAN_RTOL = 1e-9  # rounding between live (ARM) and this machine (x86) is about 1e-15, a real input change far larger
MAX_EXPLAINED = 10  # a check takes seconds and shadow_nightly.sh allows 120 s; more failures than this always alert
MODEL_FILES = ("energy_model.pkl", "energy_model_q10.pkl", "energy_model_q90.pkl")
ROUNDING_MAX_KWH = 0.5  # per hour; last-digit noise on the training input moved forecasts by up to 0.43 (2026-12-25)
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


def _medians(model_dir: Path) -> pd.Series:
    """Training medians of every feature, overall and per hour of week."""
    meta = pickle.loads((model_dir / "meta.pkl").read_bytes())
    flat = {("all", col): v for col, v in meta["feature_medians"].items()}
    for how, medians in meta["feature_medians_by_how"].items():
        flat |= {(how, col): v for col, v in medians.items()}
    if not flat:
        raise ValueError(f"no feature medians in {model_dir}")
    return pd.Series(flat, dtype=float)


def _training(model_file: Path) -> dict:
    """Settings of a saved model and, for LightGBM, the number of rows it was trained on."""
    model = pickle.loads(model_file.read_bytes())
    settings = {"class": type(model).__name__, **model.get_params()}
    if hasattr(model, "booster_"):
        root = model.booster_.dump_model(num_iteration=1)["tree_info"][0]["tree_structure"]
        settings["training rows"] = root.get("internal_count", root.get("leaf_count"))
    return settings


def rounding_only(captures_dir: Path, out: Path, predict_id: str) -> tuple[bool, str]:
    """Whether the parity failure of *predict_id* is only a rounding difference between two CPU types, and why.

    Live trains on ARM and the runner on x86, so features differ in the last digits. Rarely that moves a row across a
    tree split and the retrained ``base`` differs visibly. It is harmless when live's own model still reproduces the
    forecast here, ``base`` was trained with the same settings on as many rows with the same feature medians, and the
    difference is as small as such noise makes it.
    """
    payload, sidecar = loaded = capture.load_capture(captures_dir, "predict", predict_id)
    ref = cr.reference_dir_for(captures_dir, sidecar)
    if ref is None:
        return False, "live's own model was not captured"
    live = payload["model_predictions"]
    served = cr._max_abs_diff(cr.replay_predict(captures_dir, predict_id, ref, loaded=loaded), live)
    if not served <= PARITY_TOL_KWH:
        return False, f"live's own model does not reproduce the forecast either (max {served:.3g} kWh/h)"
    base = out / "models" / "base" / ref.name.removesuffix(".ref")
    ours, theirs = _medians(base), _medians(ref)
    if set(ours.index) != set(theirs.index):
        return False, "base was trained on other features than live"
    same = np.isclose(ours, theirs.reindex(ours.index), rtol=MEDIAN_RTOL, atol=1e-12, equal_nan=True)
    if not same.all():
        return False, f"base was trained on other feature values than live ({ours.index[~same][0][1]})"
    for name in MODEL_FILES:
        mine, live_one = _training(base / name), _training(ref / name)
        if changed := sorted(k for k in mine.keys() | live_one.keys() if mine.get(k) != live_one.get(k)):
            return False, f"{name} was trained with other settings than live ({', '.join(changed)})"
    diff = cr._max_abs_diff(cr.replay_predict(captures_dir, predict_id, base, loaded=loaded), live)
    if not diff <= ROUNDING_MAX_KWH:
        return False, f"base differs by up to {diff:.3g} kWh/h, more than rounding explains"
    return True, f"rounding difference, max {diff:.3g} kWh/h"


def explain_parity(captures_dir: Path, out: Path) -> tuple[int, list[str]]:
    """Exit code to report for a run that ended with 2, and one line per failed capture.

    2 unless every failure is a rounding difference; then what the run would have returned without them. Anything that
    cannot be checked counts as a real failure.
    """
    try:
        status = json.loads((out / "status.json").read_text())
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


def report(code: int, log_path: Path, captures_dir: Path | None = None, out: Path | None = None) -> int:
    """Tell HA how the run ended. Never fails. With both folders a parity failure is explained first."""
    reasons: list[str] = []
    if code == 2 and captures_dir is not None and out is not None:
        code, reasons = explain_parity(captures_dir, out)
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
    p.add_argument("--captures", type=Path, default=None, help="with --out: explain a parity failure before alerting")
    p.add_argument("--out", type=Path, default=None, help="output folder of the shadow run")
    args = ap.parse_args(argv)
    return (
        check(args.captures_dir)
        if args.cmd == "check"
        else report(args.exit_code, args.log_path, args.captures, args.out)
    )


if __name__ == "__main__":
    raise SystemExit(main())
