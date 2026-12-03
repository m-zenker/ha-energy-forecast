#!/usr/bin/env python3
"""Deploy HA Energy Forecast to the live HA instance via Samba.

Uploads app source files, patches apps.yaml with any missing entries,
then restarts the AppDaemon add-on.

Deploys the checkout it is run from (its apps/energy_forecast/). Credentials come from the environment only:
EM_SMB_USER, EM_SMB_PASSWORD (no defaults) and EM_HA_TOKEN. Writes go to the live share without a backup.
"""

from __future__ import annotations

import io
import json
import os
import pathlib
import sys
import urllib.error
import urllib.request

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT / "scripts")]  # works under `python -I`

import _share  # noqa: E402

SCRIPT_META = {
    "lifecycle": "ops",
    "purpose": "upload hef's app files, append its apps.yaml entry if missing, restart AppDaemon",
    "reads": "Samba apps.yaml, local apps/",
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


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    print("Connecting to HA via SMB …")
    conn = _smb_connect()
    try:
        print("\n[1/3] Uploading app source files …")
        upload_app_files(conn)

        print("\n[2/3] Patching apps.yaml …")
        patch_apps_yaml(conn)
    finally:
        conn.close()

    print("\n[3/3] Restarting AppDaemon …")
    restart_appdaemon()

    print("\nDone. AppDaemon will be ready in ~2 minutes.")
    print("Run `python scripts/check_ha_logs.py` afterwards to verify.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
