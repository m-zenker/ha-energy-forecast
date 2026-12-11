"""Guard around a shadow run: check library versions before it, report its exit code to HA after it.

    python -m backtest.shadow_guard check data/captures        # 3 if live's versions differ from this env, else 0
    python -m backtest.shadow_guard report 1 <log>             # creates or dismisses an HA notification, always 0

Run by ``shadow_nightly.sh`` in the env that replays the captures, because that is the env being checked. ``report``
needs ``EM_HA_TOKEN`` in the environment; without it nothing is sent. The token is never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path

from energy_forecast import capture

VERSION_MISMATCH = 3
SERVICE_URL = "http://homeassistant:8123/api/services/persistent_notification/"
FAILED_ID = "hef_shadow"
PARITY_ID = "hef_shadow_parity"  # never dismissed here: the next good run would hide the failure
LOG_LINES = 5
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


def report(code: int, log_path: Path) -> int:
    """Tell HA how the run ended. Never fails."""
    if code == 0:
        _post("dismiss", {"notification_id": FAILED_ID})
        return 0
    try:
        tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-LOG_LINES:])
    except OSError:
        tail = "(no log)"
    _post(
        "create",
        {
            "title": "HA Energy Forecast: shadow parity FAIL" if code == 2 else "HA Energy Forecast: shadow run failed",
            "message": f"Shadow run: {MESSAGES.get(code, f'unexpected exit code {code}.')}\n\n```\n{tail}\n```",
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
    args = ap.parse_args(argv)
    return check(args.captures_dir) if args.cmd == "check" else report(args.exit_code, args.log_path)


if __name__ == "__main__":
    raise SystemExit(main())
