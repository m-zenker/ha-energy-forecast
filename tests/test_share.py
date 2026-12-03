"""Tests for scripts/_share.py (read-only Samba helper, credentials from the environment only)."""

from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys
import types
from unittest import mock

import pytest

from tests.smb_fake import SizedFakeSMBConnection

ROOT = pathlib.Path(__file__).resolve().parent.parent


@pytest.fixture
def share(monkeypatch):
    monkeypatch.setenv("EM_SMB_USER", "u")
    monkeypatch.setenv("EM_SMB_PASSWORD", "p")
    spec = importlib.util.spec_from_file_location("_share", ROOT / "scripts" / "_share.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _patch_pysmb(monkeypatch, cls):
    monkeypatch.setitem(sys.modules, "smb", types.ModuleType("smb"))
    monkeypatch.setitem(sys.modules, "smb.SMBConnection", types.SimpleNamespace(SMBConnection=cls))


def test_missing_user_raises_no_credential(share, monkeypatch):
    monkeypatch.delenv("EM_SMB_USER")
    with pytest.raises(share.NoCredential) as e:
        share.connect()
    assert str(e.value).startswith("NO-CREDENTIAL")


def test_missing_pysmb_raises_share_error(share, monkeypatch):
    monkeypatch.setitem(sys.modules, "smb.SMBConnection", None)
    with pytest.raises(share.ShareError, match="pysmb"):
        share.connect()


def test_connection_failure_raises_share_error(share, monkeypatch):
    _patch_pysmb(monkeypatch, mock.MagicMock(side_effect=OSError("unreachable")))
    with pytest.raises(share.ShareError, match="SMB connection"):
        share.connect()


def test_connect_returns_connection(share, monkeypatch):
    fake = SizedFakeSMBConnection()
    _patch_pysmb(monkeypatch, mock.MagicMock(return_value=fake))
    assert share.connect() is fake


def test_list_entries_and_missing_dir(share):
    fake = SizedFakeSMBConnection()
    fake.files[f"{share.FORECAST_REMOTE}/a.csv"] = b"abc"
    fake.files[f"{share.FORECAST_REMOTE}/models/m.pkl"] = b"x"
    entries = share.list_entries(fake, share.FORECAST_REMOTE)
    assert ("a.csv", 3, False) in entries and ("models", 0, True) in entries
    assert all(name not in (".", "..") for name, _, _ in entries)
    assert share.list_entries(fake, f"{share.FORECAST_REMOTE}/nope") is None
    assert share.retrieve(fake, f"{share.FORECAST_REMOTE}/a.csv") == b"abc"


def test_write_atomic_leaves_no_part(share, tmp_path):
    target = tmp_path / "sub" / "f.json"
    share.write_atomic(target, b"{}")
    assert target.read_bytes() == b"{}" and not list(tmp_path.rglob("*.part"))


def test_default_data_dir_from_worktree(share, tmp_path):
    main = tmp_path / "main"
    main.mkdir()
    run = lambda *a, cwd=main: subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True)  # noqa: E731
    run("init", "-q")
    run("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", "i")
    run("worktree", "add", "-q", str(main / ".worktrees" / "w"), "-b", "w")
    assert share.default_data_dir(main / ".worktrees" / "w") == main / "data"
    assert share.default_data_dir(main) == main / "data"
    assert share.default_data_dir(tmp_path / "not-a-repo") == tmp_path / "not-a-repo" / "data"
