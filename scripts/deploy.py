#!/usr/bin/env python3
"""Deploy HA Energy Forecast to the live HA instance via Samba.

Uploads app source files, patches apps.yaml with any missing entries,
then restarts the AppDaemon add-on and waits (bounded, max 180 s) for it to report
started before scanning the post-restart log (`--no-wait` skips both).

Deploys the checkout it is run from (its apps/energy_forecast/). Credentials come from the environment only:
EM_SMB_USER, EM_SMB_PASSWORD (no defaults) and EM_HA_TOKEN. Writes go to the live share without a backup.
"""

from __future__ import annotations

import argparse
import datetime
import io
import json
import os
import pathlib
import re
import sys
import time
import urllib.error
import urllib.request
import zoneinfo
from collections.abc import Callable

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT / "scripts")]  # works under `python -I`

import _share  # noqa: E402

SCRIPT_META = {
    "lifecycle": "ops",
    "purpose": "upload hef's app files, append its apps.yaml entry if missing, restart AppDaemon",
    "reads": "Samba apps.yaml, local apps/, HA REST (config time zone, AppDaemon add-on log after the restart)",
    "writes": "Samba addon_configs (app files, apps.yaml append; no backup), AppDaemon restart via HA REST",
    "creds": ["EM_SMB_USER", "EM_SMB_PASSWORD", "EM_HA_TOKEN"],
    "live_writes": True,
}

# ── Constants ─────────────────────────────────────────────────────────────────

HA_HOST = _share.SMB_HOST
HA_PORT = 8123
SMB_SHARE = _share.SMB_SHARE
AD_BASE = _share.AD_BASE  # path inside the share

TOKEN = os.getenv("EM_HA_TOKEN")

# App to deploy: (local_dir, remote_subdir, app_name)
APP_LOCAL = REPO_ROOT / "apps" / "energy_forecast"
APP_REMOTE = f"{AD_BASE}/energy_forecast"
APP_NAME = "energy_forecast"

# New app entry to inject into the live apps.yaml if absent
REPO_APPS_YAML = REPO_ROOT / "apps" / "apps.yaml"

# ── SMB helpers ───────────────────────────────────────────────────────────────


def _smb_connect():
    return _share.connect("deploy-script")


def _ensure_dir(conn, remote_dir: str) -> None:
    """Create remote_dir (and parents) if they don't already exist."""
    from smb.smb_structs import OperationFailure  # lazy: importing this module needs no pysmb

    parts = remote_dir.strip("/").split("/")
    for i in range(1, len(parts) + 1):
        path = "/".join(parts[:i])
        try:
            conn.createDirectory(SMB_SHARE, path)
        except OperationFailure:
            pass  # STATUS_OBJECT_NAME_COLLISION — directory already exists


def _smb_read(conn, remote_path: str) -> bytes:
    buf = io.BytesIO()
    conn.retrieveFile(SMB_SHARE, remote_path, buf)
    return buf.getvalue()


def _smb_write(conn, remote_path: str, data: bytes) -> None:
    conn.storeFile(SMB_SHARE, remote_path, io.BytesIO(data))


# ── Deploy steps ──────────────────────────────────────────────────────────────


def upload_app_files(conn) -> None:
    _ensure_dir(conn, APP_REMOTE)
    # Recursively upload all .py files, preserving directory structure
    for local_file in APP_LOCAL.rglob("*.py"):
        # Skip checkpoint directories
        if ".ipynb_checkpoints" in local_file.parts:
            continue
        # Calculate relative path from APP_LOCAL
        rel_path = local_file.relative_to(APP_LOCAL)
        remote_path = f"{APP_REMOTE}/{rel_path}".replace("\\", "/")
        # Create parent directory on remote if needed
        remote_parent = remote_path.rsplit("/", 1)[0]
        _ensure_dir(conn, remote_parent)
        _smb_write(conn, remote_path, local_file.read_bytes())
        print(f"  uploaded {remote_path}")


def patch_apps_yaml(conn) -> None:
    remote_path = f"{AD_BASE}/apps.yaml"
    live_yaml = _smb_read(conn, remote_path).decode("utf-8")
    live_data: dict = yaml.safe_load(live_yaml) or {}

    if APP_NAME in live_data:
        print(f"  apps.yaml — {APP_NAME} entry already present, no changes needed")
        return

    # Append the entry from the repo file
    repo_text = REPO_APPS_YAML.read_text()

    block = _extract_yaml_block(repo_text, APP_NAME)
    if not block:
        print(f"  apps.yaml — WARNING: {APP_NAME} not found in repo apps.yaml, skipping patch")
        return

    appended = live_yaml.rstrip("\n") + "\n\n" + block
    _smb_write(conn, remote_path, appended.encode("utf-8"))
    print(f"  apps.yaml — appended entry: {APP_NAME}")


def _extract_yaml_block(yaml_text: str, top_key: str) -> str:
    """Return the YAML block starting at `top_key:` up to the next top-level key."""
    lines = yaml_text.splitlines(keepends=True)
    start = None
    for i, line in enumerate(lines):
        if line.startswith(f"{top_key}:"):
            start = i
            break
    if start is None:
        return ""
    end = len(lines)
    for i in range(start + 1, len(lines)):
        line = lines[i]
        # next top-level key (non-blank, non-comment, no leading space)
        if line and not line.startswith(" ") and not line.startswith("#") and not line.startswith("\n"):
            end = i
            break
    return "".join(lines[start:end])


def restart_appdaemon() -> None:
    if not TOKEN:
        raise RuntimeError("EM_HA_TOKEN environment variable not set")
    url = f"http://{HA_HOST}:{HA_PORT}/api/services/hassio/addon_restart"
    payload = json.dumps({"addon": "a0d7b954_appdaemon"}).encode()
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Authorization": f"Bearer {TOKEN}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = resp.read().decode()
            print(f"  restart triggered (HTTP {resp.status}): {body or '[]'}")
    except urllib.error.HTTPError as e:
        print(f"  restart failed: HTTP {e.code}", file=sys.stderr)
        raise


# ── Post-restart check (same logic as ha-energy-manager's deploy.py) ─────────

# AppDaemon line format: "<date> <time>.<us> <LEVEL> <app>: <message>". Levels are matched on
# this field only, never as substrings of the message.
_LOG_LINE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\S* (\w+) ")
_LOG_FLAG_LEVELS = ("ERROR", "CRITICAL")
_READY_MARKER = "App initialization complete"  # AppDaemon's own line once every app's initialize() ran
_WAIT_POLL_S = 10
_WAIT_MAX_S = 180


def _ha_time_zone() -> str:
    """HA's configured timezone — AppDaemon log timestamps are local time, not UTC."""
    req = urllib.request.Request(f"http://{HA_HOST}:{HA_PORT}/api/config", headers={"Authorization": f"Bearer {TOKEN}"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.load(resp)["time_zone"]
    except (urllib.error.HTTPError, urllib.error.URLError, OSError, KeyError, ValueError) as e:
        print(f"  could not read HA time_zone ({e}) — assuming UTC for log timestamps", file=sys.stderr)
        return "UTC"


def _line_time(ln: str, tz: zoneinfo.ZoneInfo) -> tuple[datetime.datetime, str] | None:
    """(tz-aware timestamp, level) of an AppDaemon log line; None for continuation/garbage lines."""
    m = _LOG_LINE_RE.match(ln)
    if not m:
        return None
    try:
        return datetime.datetime.fromisoformat(m.group(1)).replace(tzinfo=tz), m.group(2)
    except ValueError:
        return None


def _flag_post_restart_lines(lines: list[str], restart_time: datetime.datetime, time_zone: str) -> list[str]:
    """Lines at ERROR/CRITICAL level timestamped at or after restart_time (tz-aware)."""
    tz = zoneinfo.ZoneInfo(time_zone)
    flagged = []
    for ln in lines:
        parsed = _line_time(ln, tz)
        if parsed and parsed[1] in _LOG_FLAG_LEVELS and parsed[0] >= restart_time:
            flagged.append(ln)
    return flagged


def _ready_after(lines: list[str], restart_time: datetime.datetime, time_zone: str) -> bool:
    """True once AppDaemon logged its init-complete line at or after restart_time (tz-aware)."""
    tz = zoneinfo.ZoneInfo(time_zone)
    for ln in lines:
        if _READY_MARKER in ln:
            parsed = _line_time(ln, tz)
            if parsed and parsed[0] >= restart_time:
                return True
    return False


def _fetch_addon_logs() -> list[str] | None:
    """The AppDaemon add-on log buffer as lines; None (with a message) when it can't be read."""
    url = f"http://{HA_HOST}:{HA_PORT}/api/hassio/addons/a0d7b954_appdaemon/logs"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {TOKEN}"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.read().decode(errors="replace").splitlines()
    except (urllib.error.HTTPError, urllib.error.URLError, OSError) as e:
        print(f"  could not fetch logs: {e}", file=sys.stderr)
        return None


def _wait_for_appdaemon(
    restart_time: datetime.datetime,
    time_zone: str,
    fetch: Callable[[], list[str] | None],
    sleep: Callable[[float], None],
    clock: Callable[[], float],
    max_wait_s: float = _WAIT_MAX_S,
    poll_s: float = _WAIT_POLL_S,
) -> tuple[bool, list[str] | None]:
    """Poll the add-on log until AppDaemon reports init complete after the restart.

    Returns (ready, last lines read). Bounded: gives up after max_wait_s with ready=False.
    """
    start = clock()
    lines: list[str] | None = None
    while True:
        sleep(poll_s)
        fetched = fetch()
        if fetched is not None:
            lines = fetched
            if _ready_after(lines, restart_time, time_zone):
                return True, lines
        if clock() - start >= max_wait_s:
            return False, lines


def check_post_restart_logs(restart_time: datetime.datetime) -> None:
    """Wait (bounded) for AppDaemon to come back, then scan post-restart logs for problems.

    Prints `AppDaemon started` or `NOT READY after <n>s` (exit 0 either way: a slow start is
    inconclusive, not a failed deploy); exits 1 on a CRITICAL line.
    """
    time_zone = _ha_time_zone()
    print(f"  waiting for AppDaemon to start (poll {_WAIT_POLL_S}s, max {_WAIT_MAX_S}s) …", flush=True)
    ready, lines = _wait_for_appdaemon(restart_time, time_zone, _fetch_addon_logs, time.sleep, time.monotonic)
    elapsed = int((datetime.datetime.now(datetime.UTC) - restart_time).total_seconds())
    if ready:
        print(f"  AppDaemon started ({_READY_MARKER!r} after ~{elapsed}s).")
    else:
        print(f"  NOT READY after {_WAIT_MAX_S}s — no {_READY_MARKER!r} line since the restart; check the add-on log.")
    if lines is None:
        return
    flagged = _flag_post_restart_lines(lines, restart_time, time_zone)
    if not flagged:
        print("  No errors found in post-restart AppDaemon logs.")
        return
    print(
        f"  ⚠ {len(flagged)} issue(s) found (the add-on is shared: lines may come from ha-energy-manager apps):",
        file=sys.stderr,
    )
    for ln in flagged:
        print(f"    {ln}", file=sys.stderr)
    if any(_LOG_LINE_RE.match(ln).group(2) == "CRITICAL" for ln in flagged):
        sys.exit(1)


# ── Main ──────────────────────────────────────────────────────────────────────


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--no-wait",
        action="store_true",
        dest="no_wait",
        help="Trigger the AppDaemon restart and exit: skip waiting for it to start and the post-restart log scan.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    print("Connecting to HA via SMB …")
    conn = _smb_connect()
    try:
        print("\n[1/4] Uploading app source files …")
        upload_app_files(conn)

        print("\n[2/4] Patching apps.yaml …")
        patch_apps_yaml(conn)
    finally:
        conn.close()

    print("\n[3/4] Restarting AppDaemon …")
    restart_time = datetime.datetime.now(datetime.UTC)
    restart_appdaemon()

    if args.no_wait:
        print("\n[4/4] Skipping the start wait and log check (--no-wait). AppDaemon will be ready in ~2 minutes.")
    else:
        print("\n[4/4] Waiting for AppDaemon, then checking its logs for errors …")
        check_post_restart_logs(restart_time)
    print("\nDone.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
