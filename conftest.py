"""Pytest configuration — makes the AppDaemon apps directory importable."""

import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import pytest

# Add apps/ to sys.path so tests can import energy_forecast as a package
# without installing it, mirroring how AppDaemon loads it at runtime.
sys.path.insert(0, str(Path(__file__).parent / "apps"))

# Stub out the `hassapi` module before any test imports energy_forecast.py.
# Without this stub, the top-level `import hassapi as hass` in energy_forecast.py
# raises an ImportError because the hassapi package is only available inside an
# AppDaemon process.  Tests that need real AppDaemon behaviour should mock the
# specific methods (e.g. self.set_state, self.log) at a higher level.
if "hassapi" not in sys.modules:
    _hassapi_stub = ModuleType("hassapi")
    _hassapi_stub.Hass = MagicMock  # type: ignore[attr-defined]
    sys.modules["hassapi"] = _hassapi_stub


@pytest.fixture(autouse=True)
def _clear_srg_caches():
    """Clear SRG OAuth token and geolocation caches before each test.

    Module-level caches in weather.py (_srg_token, _srg_geo_id) must be cleared
    between tests to prevent cache pollution and ensure each test is independent.
    """
    from energy_forecast import weather

    yield  # Run the test

    # Clear caches after the test
    weather._srg_token = None
    weather._srg_token_expires_at = 0.0
    weather._srg_geo_id.clear()


@pytest.fixture(autouse=True)
def _restore_module_loggers():
    """initialize() puts the app's logger into every module; in tests that is a MagicMock, which would
    break caplog assertions in all later tests."""
    from energy_forecast import capture, clustering, ha_data, heating_season, model, physics, settings, storage, weather
    from energy_forecast import energy_forecast as ef_mod

    modules = (ef_mod, capture, clustering, ha_data, heating_season, model, physics, settings, storage, weather)
    loggers = [m._LOGGER for m in modules]
    yield
    for module, logger in zip(modules, loggers):
        module._LOGGER = logger


@pytest.fixture(autouse=True)
def _heating_thresholds_to_tmp(tmp_path, monkeypatch):
    """Tests that run the real initialize()+_retrain() resolve the real apps/.../models path —
    redirect heating_season.save_thresholds into tmp_path so no test writes into the repo."""
    from energy_forecast import heating_season

    real_save = heating_season.save_thresholds
    monkeypatch.setattr(heating_season, "save_thresholds", lambda t, path: real_save(t, tmp_path / path.name))


@pytest.fixture(autouse=True)
def _isolate_regime_log(tmp_path, monkeypatch):
    """Redirect the append-only regime log so no test can write the real runtime file."""
    from energy_forecast import energy_forecast as ef_mod

    monkeypatch.setattr(ef_mod, "REGIME_LOG_PATH", tmp_path / "regime_log.jsonl")


@pytest.fixture(autouse=True)
def _isolate_capture_dir(tmp_path, monkeypatch):
    """Redirect live-input captures so no test can write the real runtime directory."""
    from energy_forecast import energy_forecast as ef_mod

    monkeypatch.setattr(ef_mod, "CAPTURE_DIR", tmp_path / "captures")
