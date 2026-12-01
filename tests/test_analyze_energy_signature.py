"""Tests for scripts/analyze_energy_signature.py (pure functions on synthetic frames, no network)."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

_REPO_ROOT = pathlib.Path(__file__).parent.parent


@pytest.fixture(scope="module")
def sig():
    script_path = _REPO_ROOT / "scripts" / "analyze_energy_signature.py"
    spec = importlib.util.spec_from_file_location("analyze_energy_signature", script_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["analyze_energy_signature"] = mod
    spec.loader.exec_module(mod)
    yield mod
    del sys.modules["analyze_energy_signature"]


def _hourly(start: str, hours: int, value: float, col: str = "gross_kwh") -> pd.DataFrame:
    ts = pd.date_range(start, periods=hours, freq="h")
    return pd.DataFrame({"timestamp": ts, col: value})


def _weather(days: dict[str, float]) -> pd.DataFrame:
    frames = [pd.DataFrame({"timestamp": pd.date_range(d, periods=24, freq="h"), "temp_c": t}) for d, t in days.items()]
    return pd.concat(frames, ignore_index=True)


_NO_COMPONENTS = {"heating": None, "dhw": None, "appliances": None}


# ── Task 1: build_daily ───────────────────────────────────────────────────────


def test_build_daily_sums_and_hdd(sig):
    energy = _hourly("2026-01-05", 48, 1.0)
    weather = _weather({"2026-01-05": 5.0, "2026-01-06": 20.0})
    d = sig.build_daily(energy, weather, _NO_COMPONENTS)
    assert list(d["total_kwh"]) == [24.0, 24.0]
    assert list(d["hdd"]) == [10.0, 0.0]
    assert list(d["temp_mean"]) == [5.0, 20.0]
    assert d.index.name == "date"


def test_build_daily_drops_thin_days(sig):
    energy = pd.concat([_hourly("2026-01-05", 19, 1.0), _hourly("2026-01-06", 20, 1.0)], ignore_index=True)
    weather = _weather({"2026-01-05": 5.0, "2026-01-06": 5.0})
    d = sig.build_daily(energy, weather, _NO_COMPONENTS)
    assert list(d.index) == [pd.Timestamp("2026-01-06")]
    assert d.loc["2026-01-06", "total_kwh"] == 24.0
    assert d.loc["2026-01-06", "hours"] == 20


def test_build_daily_dst_short_day_scaled(sig):
    # 2026-03-29 has 23 local hours (spring forward); naive local timestamps skip 02:00
    ts = [t for t in pd.date_range("2026-03-29", periods=24, freq="h") if t.hour != 2]
    energy = pd.DataFrame({"timestamp": ts, "gross_kwh": 1.0})
    weather = _weather({"2026-03-29": 10.0})
    d = sig.build_daily(energy, weather, _NO_COMPONENTS)
    assert d.loc["2026-03-29", "total_kwh"] == pytest.approx(24.0)


def test_build_daily_component_nan_before_start(sig):
    energy = _hourly("2026-01-05", 48, 1.0)
    weather = _weather({"2026-01-05": 5.0, "2026-01-06": 5.0})
    heating = _hourly("2026-01-06", 24, 0.5, col="kwh")
    d = sig.build_daily(energy, weather, {"heating": heating, "dhw": None, "appliances": None})
    assert np.isnan(d.loc["2026-01-05", "heating_kwh"])
    assert np.isnan(d.loc["2026-01-05", "rest_kwh"])
    assert d.loc["2026-01-06", "heating_kwh"] == 12.0


def test_build_daily_rest_is_total_minus_components(sig):
    energy = _hourly("2026-01-05", 24, 1.0)
    weather = _weather({"2026-01-05": 5.0})
    comps = {
        "heating": _hourly("2026-01-05", 24, 0.25, col="kwh"),
        "dhw": _hourly("2026-01-05", 24, 0.125, col="kwh"),
        "appliances": _hourly("2026-01-05", 24, 0.0, col="kwh"),
    }
    d = sig.build_daily(energy, weather, comps)
    assert d.loc["2026-01-05", "rest_kwh"] == pytest.approx(24.0 - 6.0 - 3.0)


def test_build_daily_appliances_added_to_total(sig):
    energy = _hourly("2026-01-05", 24, 1.0)
    weather = _weather({"2026-01-05": 5.0})
    appl = pd.DataFrame({"timestamp": [pd.Timestamp("2026-01-05 10:00")], "kwh": [0.5]})
    d = sig.build_daily(energy, weather, {"heating": None, "dhw": None, "appliances": appl})
    assert d.loc["2026-01-05", "total_kwh"] == pytest.approx(24.5)
