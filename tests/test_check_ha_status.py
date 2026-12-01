"""Tests for scripts/check_ha_status.py's pure filter/classify/render functions.

Only pure functions are tested here — no network I/O. Follows the same
importlib module-loading idiom used in ha-energy-manager's test suite.
"""

from __future__ import annotations

import datetime
import importlib.util
import pathlib
import sys

import pytest

_REPO_ROOT = pathlib.Path(__file__).parent.parent


@pytest.fixture
def status_module(monkeypatch):
    monkeypatch.setenv("EM_HA_TOKEN", "test-token")
    script_path = _REPO_ROOT / "scripts" / "check_ha_status.py"
    if not script_path.exists():
        pytest.skip("scripts/check_ha_status.py is gitignored/local-only and not present in this checkout")
    spec = importlib.util.spec_from_file_location("check_ha_status", script_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["check_ha_status"] = mod
    spec.loader.exec_module(mod)
    yield mod
    del sys.modules["check_ha_status"]


def _state(entity_id: str, state: str, attributes: dict | None = None) -> dict:
    return {"entity_id": entity_id, "state": state, "attributes": attributes or {}}


class TestIndexByEntityId:
    def test_indexes_by_entity_id(self, status_module):
        states = [_state("sensor.a", "1")]
        assert status_module.index_by_entity_id(states) == {"sensor.a": states[0]}


class TestCheckAddonState:
    def test_reads_state_from_addon_info(self, status_module):
        assert status_module.check_addon_state({"data": {"state": "started"}}) == "started"

    def test_unknown_when_missing(self, status_module):
        assert status_module.check_addon_state({}) == "unknown"


class TestCheckAddonStateFallback:
    def test_reports_registered_addon_from_update_entity(self, status_module):
        states_by_id = status_module.index_by_entity_id(
            [
                _state(
                    "update.appdaemon_update",
                    "off",
                    {"installed_version": "0.18.5", "in_progress": False},
                )
            ]
        )
        # last_updated isn't part of `attributes`, it's a top-level state field —
        # patch it in directly to match the real HA REST API shape.
        states_by_id["update.appdaemon_update"]["last_updated"] = "2026-08-27T11:28:25+00:00"
        result = status_module.check_addon_state_fallback(states_by_id)
        assert result == ("registered, installed=0.18.5, update_in_progress=False, last_seen=2026-08-27T11:28:25+00:00")

    def test_none_when_update_entity_missing(self, status_module):
        assert status_module.check_addon_state_fallback({}) is None


class TestCheckForecastFreshness:
    _NOW = datetime.datetime(2026, 12, 1, 16, 0, tzinfo=datetime.UTC)

    def _states(self, status_module, last_updated: str) -> dict:
        states_by_id = status_module.index_by_entity_id([_state(status_module.FORECAST_ENTITY, "12.3")])
        states_by_id[status_module.FORECAST_ENTITY]["last_updated"] = last_updated
        return states_by_id

    def test_fresh_forecast(self, status_module):
        result = status_module.check_forecast_freshness(
            self._states(status_module, "2026-12-01T15:30:00+00:00"), self._NOW
        )
        assert result == "12.3 kWh, updated 30 min ago"

    def test_stale_forecast_flagged(self, status_module):
        result = status_module.check_forecast_freshness(
            self._states(status_module, "2026-12-01T13:00:00+00:00"), self._NOW
        )
        assert result == "12.3 kWh, updated 180 min ago — STALE"

    def test_clock_skew_noted(self, status_module):
        result = status_module.check_forecast_freshness(
            self._states(status_module, "2026-12-01T16:05:00+00:00"), self._NOW
        )
        assert result == "12.3 kWh, updated 0 min ago (clock skew: HA ahead of this host)"

    def test_unreadable_last_updated(self, status_module):
        result = status_module.check_forecast_freshness(self._states(status_module, "garbage"), self._NOW)
        assert result == "12.3 (last_updated unreadable)"

    def test_not_found_when_entity_missing(self, status_module):
        assert status_module.check_forecast_freshness({}, self._NOW) == "not_found"


class TestCheckSetupStatus:
    def test_reads_setup_status_state(self, status_module):
        states_by_id = status_module.index_by_entity_id(
            [_state("sensor.ha_energy_forecast_energy_forecast_setup_status", "ok")]
        )
        assert status_module.check_setup_status(states_by_id) == "ok"

    def test_not_found_when_missing(self, status_module):
        assert status_module.check_setup_status({}) == "not_found"


class TestRenderStatusSection:
    def test_renders_all_fields(self, status_module):
        section = status_module.render_status_section(
            run_ts="2026-07-13 14:32",
            addon_state="started",
            forecast="12.3 kWh, updated 30 min ago",
            setup_status="ok",
        )
        assert "## 2026-07-13 14:32" in section
        assert "**AppDaemon add-on**: started" in section
        assert "**forecast_today**: 12.3 kWh, updated 30 min ago" in section
        assert "**setup_status**: ok" in section

    def test_renders_not_found(self, status_module):
        section = status_module.render_status_section(
            run_ts="2026-07-13 14:32", addon_state="started", forecast="not_found", setup_status="not_found"
        )
        assert "**forecast_today**: not_found" in section
        assert "**setup_status**: not_found" in section
