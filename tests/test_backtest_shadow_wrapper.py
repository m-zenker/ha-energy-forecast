"""backtest/shadow_nightly.sh with stubbed pull and run commands."""

import fcntl
import os
import stat
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "backtest" / "shadow_nightly.sh"


def _stub(path: Path, body: str) -> str:
    path.write_text(f"#!/bin/bash\n{body}\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


def _call(tmp_path, pull="exit 0", run="exit 0", guard="exit 0"):
    data = tmp_path / "data"
    (data / "captures").mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "SHADOW_DATA": str(data),
        "SHADOW_PULL": _stub(tmp_path / "pull", f'echo pulled >> "{tmp_path}/calls"; {pull}'),
        "SHADOW_RUN": _stub(tmp_path / "run", f'echo "ran $*" >> "{tmp_path}/calls"; {run}'),
        "SHADOW_GUARD": _stub(tmp_path / "guard", f'echo "guard $*" >> "{tmp_path}/calls"; {guard}'),
    }
    res = subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True, timeout=60)
    calls = (tmp_path / "calls").read_text().splitlines() if (tmp_path / "calls").exists() else []
    return res, calls, data


def _ran(calls: list[str]) -> list[str]:
    return [c for c in calls if c.startswith("ran ")]


def test_success_pulls_checks_runs_then_reports(tmp_path):
    res, calls, data = _call(tmp_path)
    (log,) = (data / "backtest/shadow/log").glob("*.log")
    assert res.returncode == 0
    *before, report = calls
    assert before == [
        "pulled",
        f"guard check {data}/captures",
        f"ran run {data}/captures --out {data}/backtest/shadow --pull-exit 0",
    ]
    args, started = report.split(" --started ")
    assert args == f"guard report 0 {log} --captures {data}/captures --out {data}/backtest/shadow"
    assert 0 <= log.stat().st_mtime - int(started) < 60


def test_version_mismatch_skips_run(tmp_path):
    res, calls, data = _call(tmp_path, guard='[ "$1" = check ] && echo "sklearn 2 -> 1" && exit 3; exit 0')
    assert res.returncode == 3 and not _ran(calls)
    assert any(c.startswith("guard report 3 ") for c in calls)
    assert "sklearn 2 -> 1" in next((data / "backtest/shadow/log").glob("*.log")).read_text()


def test_guard_crash_does_not_block_run(tmp_path):
    res, calls, _ = _call(tmp_path, guard="exit 1")
    assert res.returncode == 0 and len(_ran(calls)) == 1


@pytest.mark.parametrize("pull, run, code", [("exit 7", "exit 0", 1), ("exit 0", "exit 2", 2), ("exit 0", "exit 0", 0)])
def test_exit_code_is_reported(tmp_path, pull, run, code):
    res, calls, _ = _call(tmp_path, pull=pull, run=run)
    assert any(c.startswith(f"guard report {code} ") for c in calls) and res.returncode == code


def test_alert_without_explanation_when_explaining_fails(tmp_path):
    """A crash or timeout while explaining a parity failure must not swallow the alert."""
    res, calls, data = _call(tmp_path, run="exit 2", guard='[[ "$*" == *--captures* ]] && exit 124; exit 0')
    (log,) = (data / "backtest/shadow/log").glob("*.log")
    assert calls[-1] == f"guard report 2 {log}" and res.returncode == 2


def test_report_output_is_logged(tmp_path):
    _, _, data = _call(tmp_path, guard="echo guard-output-$1")
    text = next((data / "backtest/shadow/log").glob("*.log")).read_text()
    assert text.index("guard-output-check") < text.index("done: pull 0, run 0") < text.index("guard-output-report")


def test_failed_pull_still_runs_and_is_reported(tmp_path):
    res, calls, data = _call(tmp_path, pull="exit 7")
    assert res.returncode == 1 and _ran(calls)[0].endswith("--pull-exit 7")
    assert "pull failed" in next((data / "backtest/shadow/log").glob("*.log")).read_text()


@pytest.mark.parametrize("pull", ["exit 0", "exit 7"])
def test_run_exit_code_wins(tmp_path, pull):
    assert _call(tmp_path, pull=pull, run="exit 2")[0].returncode == 2


def test_busy_lock_does_nothing(tmp_path):
    shadow = tmp_path / "data" / "backtest" / "shadow"
    shadow.mkdir(parents=True)
    with open(shadow / ".lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        res, calls, _ = _call(tmp_path)
    assert res.returncode == 0 and calls == []


def test_keeps_thirty_logs(tmp_path):
    log = tmp_path / "data" / "backtest" / "shadow" / "log"
    log.mkdir(parents=True)
    for i in range(40):
        (log / f"2026-01-{i:02d}.log").write_text("x")
    _call(tmp_path)
    names = sorted(p.name for p in log.iterdir())
    assert len(names) == 30 and "2026-01-00.log" not in names


def test_credentials_are_not_logged(tmp_path, monkeypatch):
    monkeypatch.setenv("EM_SMB_PASSWORD", "s3cret-value")
    _, _, data = _call(tmp_path)
    assert "s3cret-value" not in next((data / "backtest/shadow/log").glob("*.log")).read_text()


def test_shadow_wrapper_passes_data_dir():
    """The container runs the train worktree's copy; the pull must write where the runner reads ($DATA)."""
    text = SCRIPT.read_text()
    assert '"$CODE/scripts/pull_ha_data.py" --only captures --data-dir "$DATA"' in text
    assert "pull_captures.py" not in text
