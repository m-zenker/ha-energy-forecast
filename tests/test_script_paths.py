"""Tracked scripts run from worktrees (e.g. .worktrees/train); they must read and write the main checkout's
data/ and logs/, not a worktree-local copy."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load(name):
    spec = importlib.util.spec_from_file_location(f"_paths_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"_paths_{name}"] = mod  # dataclasses resolve the module through sys.modules
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def main_data():
    return _load("_share").default_data_dir()


def test_cold_onset_gate_reads_main_data(main_data):
    assert _load("check_cold_onset_gate").DATA_DIR == main_data


def test_log_checkers_write_main_logs(main_data, monkeypatch):
    monkeypatch.setenv("EM_HA_TOKEN", "t")
    assert _load("check_ha_logs").LOG_FILE.parent == main_data.parent / "logs"
    assert _load("check_ha_status").STATUS_FILE.parent == main_data.parent / "logs"


@pytest.mark.parametrize("name", ["analyze_energy_signature", "check_regime_stability", "backtest_regime"])
def test_score_scripts_default_to_main_data(name, main_data):
    assert _load(name).DEFAULT_DATA == main_data
