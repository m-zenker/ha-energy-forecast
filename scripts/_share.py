"""Read-only Samba access to the AppDaemon add-on share, for hef's operator scripts.

One place for the host, the share, hef's remote paths, the credentials and the pysmb import. Credentials come
from the environment only (EM_SMB_USER, EM_SMB_PASSWORD) and have no defaults. pysmb is imported inside
`connect()`, so tests can patch `sys.modules["smb.SMBConnection"]` and CI needs no pysmb. The same pattern lives
in ha-energy-manager's scripts/_share.py; the repos share no code.
"""

from __future__ import annotations

import io
import os
import subprocess
from pathlib import Path

SCRIPT_META = {
    "lifecycle": "lib",
    "purpose": "Samba read helpers, atomic local writes, data-dir resolution",
    "reads": "Samba addon_configs (listPath, retrieveFile)",
    "writes": "local files given by the caller only",
    "creds": ["EM_SMB_USER", "EM_SMB_PASSWORD"],
    "live_writes": False,
}

SMB_HOST = "homeassistant"
SMB_SHARE = "addon_configs"
AD_BASE = "a0d7b954_appdaemon/apps"
FORECAST_REMOTE = f"{AD_BASE}/energy_forecast"
MODELS_REMOTE = f"{FORECAST_REMOTE}/models"
CAPTURES_REMOTE = f"{FORECAST_REMOTE}/captures"
ROOT = Path(__file__).resolve().parents[1]


class ShareError(RuntimeError):
    """Connection, credential or dependency failure; the message is printable as-is."""


class NoCredential(ShareError):
    pass


def credentials() -> tuple[str, str]:
    user, password = os.environ.get("EM_SMB_USER"), os.environ.get("EM_SMB_PASSWORD")
    if not user or not password:
        raise NoCredential("NO-CREDENTIAL: EM_SMB_USER and EM_SMB_PASSWORD must be set")
    return user, password


def connect(client: str = "hef-script", timeout: int = 30):
    user, password = credentials()
    try:
        from smb.SMBConnection import SMBConnection
    except ImportError as exc:
        raise ShareError(f"pysmb not available: {exc}") from exc
    try:
        conn = SMBConnection(user, password, client, SMB_HOST, use_ntlm_v2=True)
        if not conn.connect(SMB_HOST, 445, timeout=timeout):
            raise RuntimeError("connect() returned False")
    except Exception as exc:  # noqa: BLE001 - any pysmb/socket failure is a connection failure
        raise ShareError(f"SMB connection to {SMB_HOST}:445 failed: {exc}") from exc
    return conn


def retrieve(conn, path: str) -> bytes:
    buf = io.BytesIO()
    conn.retrieveFile(SMB_SHARE, path, buf)
    return buf.getvalue()


def list_entries(conn, remote_dir: str) -> list[tuple[str, int, bool]] | None:
    """(name, size, is_dir) per entry, without `.`/`..`; None when the directory does not exist."""
    try:
        entries = conn.listPath(SMB_SHARE, remote_dir)
    except Exception:  # noqa: BLE001 - pysmb raises OperationFailure for a missing path
        return None
    return [
        (e.filename, getattr(e, "file_size", 0), bool(e.isDirectory)) for e in entries if e.filename not in (".", "..")
    ]


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_bytes(data)
    os.replace(part, path)


def default_data_dir(root: Path = ROOT) -> Path:
    """`<main worktree>/data`: a run from `.worktrees/<x>` uses the same data/ as the main checkout (and the shadow
    runner). Falls back to `<root>/data` outside git."""
    try:
        common = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return Path(root) / "data"
    return Path(common).parent / "data"
