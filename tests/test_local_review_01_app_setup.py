"""Local review 01 (app setup): config values and setup status behave as the README documents."""

from __future__ import annotations

import json
import threading
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from energy_forecast import energy_forecast as ef_module
from energy_forecast.energy_forecast import EnergyForecast
from energy_forecast.heating_season import HeatingThresholds

from tests.test_energy_forecast import _FakeMqttSelf
from tests.test_energy_forecast_physics_config import _make_app


@pytest.mark.parametrize(("threshold", "expected"), [(0.0, []), (2.0, [1])])
def test_adaptive_retrain_threshold_zero_disables(threshold, expected):
    app = MagicMock()
    app._ml_model.last_cv_mae = 0.5
    app._adaptive_retrain_threshold = threshold
    app._last_adaptive_retrain = pd.Timestamp("2024-01-01")
    app._timezone = "Europe/Zurich"
    app._lock = threading.Lock()
    calls: list[int] = []
    app._run_retrain = lambda: calls.append(1)
    app._rollback_holds.return_value = False
    with patch.object(ef_module, "_compute_live_mae", return_value=(999.0, 100)):
        EnergyForecast._maybe_adaptive_retrain(app, pd.DataFrame(columns=["timestamp", "gross_kwh"]))
    assert calls == expected


@pytest.mark.parametrize(
    ("physics", "cop"),
    [
        ({"cop_formula": {"a": 3.0}}, {"a": 3.0, "b": 0.07}),
        ({"cop_formula": {"a": 3.0, "b": None}}, {"a": 3.0, "b": 0.07}),
        ({"cop_formula": None, "dhw_tank_volume_l": None, "dhw_power_w": None}, {"a": 2.5, "b": 0.07}),
        ({"cop_formula": {"a": 3.0, "b": 0.1}}, {"a": 3.0, "b": 0.1}),
    ],
)
def test_blank_or_partial_physics_keys_fall_back_to_defaults(physics, cop):
    app = _make_app({"physics": physics})
    app.initialize()
    assert app._physics_config["cop_formula"] == cop
    assert app._physics_config["dhw_tank_volume_l"] == 200
    assert app._physics_config["dhw_power_w"] == 4000
    ts = pd.date_range("2026-01-15", periods=3, freq="1h")
    delta = app._physics_model.compute_serving_override_delta(ts, pd.Series([5.0] * 3), 50.0)
    assert len(delta) == 3


@pytest.mark.parametrize(
    ("source", "expected"), [("config", (12.0, 16.0, "default")), ("learned", (10.0, 14.0, "learned"))]
)
def test_removed_heating_override_is_not_restored_from_disk(source, expected):
    saved = HeatingThresholds(10.0, 14.0, source, "meter", 200, 0.05)
    app = _make_app({})
    with patch.object(ef_module.heating_season, "load_thresholds", return_value=saved):
        app.initialize()
    t = app._heating_thresholds
    assert (t.on_below, t.off_above, t.source) == expected
    assert t.label_source == "meter"


def test_mqtt_setup_status_lists_missing_packages():
    import builtins

    real_import = builtins.__import__

    def failing_import(name, *args, **kwargs):
        if name == "holidays":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    fake = _FakeMqttSelf()
    fake._mqtt_publish_sensor_attributes = lambda *a, **k: EnergyForecast._mqtt_publish_sensor_attributes(fake, *a, **k)
    fake._unsupported_units = {}
    fake._setup_status = lambda: EnergyForecast._setup_status(fake)
    fake._publish_setup_status = lambda: EnergyForecast._publish_setup_status(fake)
    with patch.object(builtins, "__import__", side_effect=failing_import):
        EnergyForecast._check_setup(fake)
    topic = "homeassistant/energy_forecast/sensor/energy_forecast_setup_status/attributes"
    attrs = [json.loads(p["payload"]) for p in fake._publishes if p["topic"] == topic]
    assert attrs == [{"missing_packages": ["holidays"], "unsupported_units": {}}]


def test_mqtt_setup_status_discovery_names_the_attributes_topic():
    fake = MagicMock()
    fake._mqtt_discovery_prefix = "homeassistant"
    EnergyForecast._mqtt_publish_all_discovery(fake)
    call = next(c for c in fake._mqtt_publish_discovery.call_args_list if c.args[0] == "energy_forecast_setup_status")
    assert call.kwargs["json_attributes_topic"] == (
        "homeassistant/energy_forecast/sensor/energy_forecast_setup_status/attributes"
    )
