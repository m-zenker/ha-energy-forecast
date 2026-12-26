"""Characterization tests for scripts/deploy.py (apps.yaml patching), plus import without pysmb (CI has none)."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

from tests.smb_fake import SizedFakeSMBConnection

ROOT = pathlib.Path(__file__).resolve().parent.parent


@pytest.fixture
def deploy(monkeypatch):
    monkeypatch.setitem(sys.modules, "smb", None)  # no pysmb: the module must still import
    monkeypatch.setitem(sys.modules, "smb.SMBConnection", None)
    monkeypatch.setitem(sys.modules, "smb.smb_structs", None)
    spec = importlib.util.spec_from_file_location("hef_deploy", ROOT / "scripts" / "deploy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


REPO_YAML = "other_app:\n  module: x\n\nenergy_forecast:\n  module: energy_forecast\n  class: EnergyForecast\n\nnext_app:\n  a: 1\n"


def test_import_without_pysmb(deploy):
    assert callable(deploy.patch_apps_yaml)


def test_extract_yaml_block_stops_at_next_top_level_key(deploy):
    block = deploy._extract_yaml_block(REPO_YAML, "energy_forecast")
    assert block == "energy_forecast:\n  module: energy_forecast\n  class: EnergyForecast\n\n"
    assert deploy._extract_yaml_block(REPO_YAML, "missing") == ""


def test_patch_apps_yaml_appends_missing_block_only(deploy, tmp_path, monkeypatch):
    repo = tmp_path / "apps.yaml"
    repo.write_text(REPO_YAML)
    monkeypatch.setattr(deploy, "REPO_APPS_YAML", repo)
    fake = SizedFakeSMBConnection()
    remote = f"{deploy.AD_BASE}/apps.yaml"
    fake.files[remote] = b"em_app:\n  module: em\n"
    deploy.patch_apps_yaml(fake)
    assert (
        fake.files[remote]
        == b"em_app:\n  module: em\n\nenergy_forecast:\n  module: energy_forecast\n  class: EnergyForecast\n\n"
    )
    before = fake.files[remote]
    deploy.patch_apps_yaml(fake)  # present now: byte-identical
    assert fake.files[remote] == before


# ── Post-restart wait + log scan ──────────────────────────────────────────────

import datetime  # noqa: E402

_RESTART = datetime.datetime(2026, 12, 7, 18, 0, 0, tzinfo=datetime.UTC)  # 19:00 CET
_TZ = "Europe/Zurich"
_OLD_READY = "2026-12-07 18:40:00.000000 INFO AppDaemon: App initialization complete"  # previous run
_NEW_READY = "2026-12-07 19:01:10.000000 INFO AppDaemon: App initialization complete"


def _run_wait(deploy, responses, max_wait_s=180, poll_s=10):
    now = [0.0]
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        now[0] += s

    it = iter(responses)
    ready, lines = deploy._wait_for_appdaemon(
        _RESTART, _TZ, lambda: next(it, responses[-1]), sleep, lambda: now[0], max_wait_s=max_wait_s, poll_s=poll_s
    )
    return ready, lines, sleeps


def test_flag_matches_level_field_only_and_post_restart_local_time(deploy):
    info = "2026-12-07 19:05:00.000000 INFO notification_app: targets={'critical': 'x'}"
    warn = "2026-12-07 19:05:00.000000 WARNING energy_forecast: retry after transient error"
    err = "2026-12-07 19:05:00.000000 ERROR energy_forecast: boom"
    old = "2026-12-07 18:30:00.000000 ERROR energy_forecast: before restart"  # 17:30 UTC
    assert deploy._flag_post_restart_lines(
        [info, warn, err, old, "Traceback (most recent call last):"], _RESTART, _TZ
    ) == [err]


def test_ready_line_before_restart_does_not_count(deploy):
    assert deploy._ready_after([_OLD_READY], _RESTART, _TZ) is False
    assert deploy._ready_after([_NEW_READY], _RESTART, _TZ) is True


def test_wait_returns_ready_on_third_poll(deploy):
    ready, lines, sleeps = _run_wait(deploy, [[_OLD_READY], None, [_OLD_READY, _NEW_READY]])
    assert ready is True
    assert lines[-1] == _NEW_READY
    assert sleeps == [10, 10, 10]


def test_wait_gives_up_after_max(deploy):
    ready, lines, sleeps = _run_wait(deploy, [[_OLD_READY]])
    assert ready is False
    assert lines == [_OLD_READY]
    assert sum(sleeps) == 180


def test_check_prints_not_ready_and_does_not_exit(deploy, monkeypatch, capsys):
    monkeypatch.setattr(deploy, "_ha_time_zone", lambda: _TZ)
    monkeypatch.setattr(deploy, "_wait_for_appdaemon", lambda *a, **k: (False, []))
    deploy.check_post_restart_logs(_RESTART)
    assert "NOT READY after 180s" in capsys.readouterr().out


def test_check_exits_1_on_critical_after_restart(deploy, monkeypatch):
    crit = "2026-12-07 19:02:00.000000 CRITICAL AppDaemon: dead"
    monkeypatch.setattr(deploy, "_ha_time_zone", lambda: _TZ)
    monkeypatch.setattr(deploy, "_wait_for_appdaemon", lambda *a, **k: (True, [crit]))
    with pytest.raises(SystemExit) as exc:
        deploy.check_post_restart_logs(_RESTART)
    assert exc.value.code == 1


def _stub_live_calls(deploy, monkeypatch, calls):
    class _Conn:
        def close(self):
            pass

    monkeypatch.setattr(deploy, "_smb_connect", lambda: _Conn())
    monkeypatch.setattr(deploy, "upload_app_files", lambda conn: calls.append("upload"))
    monkeypatch.setattr(deploy, "patch_apps_yaml", lambda conn: calls.append("patch"))
    monkeypatch.setattr(deploy, "restart_appdaemon", lambda: calls.append("restart"))
    monkeypatch.setattr(deploy, "check_post_restart_logs", lambda t: calls.append("check"))


def test_main_waits_and_checks_after_restart(deploy, monkeypatch):
    calls = []
    _stub_live_calls(deploy, monkeypatch, calls)
    deploy.main([])
    assert calls == ["upload", "patch", "restart", "check"]


def test_main_no_wait_skips_check(deploy, monkeypatch):
    calls = []
    _stub_live_calls(deploy, monkeypatch, calls)
    deploy.main(["--no-wait"])
    assert calls == ["upload", "patch", "restart"]
