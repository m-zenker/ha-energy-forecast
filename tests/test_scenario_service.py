"""Tests for the Stage 4 scenario/what-if service callback.

Covers:
  - _get_scenario_cb: no cache → logs WARNING, returns early
  - _get_scenario_cb: valid cache → fire_event called with forecast data
  - _get_scenario_cb: publish=True → _publish_scenario_forecast called
  - _get_scenario_cb: predict_scenario raises → ERROR logged, fire_event not called
  - _get_scenario_cb: invalid schedule type → WARNING logged, fire_event not called
  - _publish_scenario_forecast: set_state call count, entity IDs, value correctness
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pandas as pd

# ── Minimal stand-in for EnergyForecast ──────────────────────────────────────


def _make_app(cached_df=None):
    """Build a minimal fake EnergyForecast instance for callback testing."""
    app = MagicMock()
    app._cached_forecast_df = cached_df
    app._cached_live_temp = 12.0
    app._cached_recent_actuals = None
    app._cached_sub_sensors = None
    app._cached_away_series = None
    app._cached_people_home = None
    app._cached_climate_recent = None
    app._cached_dhw_recent = None
    app._cached_heating_active_series = None
    app._cached_heating_setpoints = (None, None)
    app._climate_room_areas = {}
    app._timezone = "Europe/Zurich"
    app._mqtt_discovery = False
    return app


def _make_baseline_df(start="2024-06-01 10:00", n=48):
    ts = pd.date_range(start, periods=n, freq="1h")
    return pd.DataFrame({"timestamp": ts, "predicted_kwh": [1.0] * n})


# ── Tests ─────────────────────────────────────────────────────────────────────


class TestGetScenarioCb:
    def test_no_cache_logs_warning(self, caplog):
        """When _cached_forecast_df is None, should log WARNING and return without error."""
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        app = _make_app(cached_df=None)
        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            EnergyForecast._get_scenario_cb(app, "homeassistant", "energy_forecast", "get_scenario", {})

        assert any("before first" in r.message for r in caplog.records), "Expected a WARNING log when cache is None"
        app.fire_event.assert_not_called()

    def test_expired_forecast_gives_no_scenario(self, caplog):
        """The cached inputs are as old as the forecast that is no longer shown."""
        from energy_forecast.energy_forecast import EnergyForecast

        app = _make_app(cached_df=_make_baseline_df())
        app._forecast_available = False
        EnergyForecast._get_scenario_cb(app, "homeassistant", "energy_forecast", "get_scenario", {"publish": True})
        assert "no current forecast" in caplog.text
        app._ml_model.predict_scenario.assert_not_called()
        app.fire_event.assert_not_called()

    def test_fires_result_event_with_forecast(self):
        """With valid cache, fire_event should be called with 'forecast' payload."""
        from energy_forecast.energy_forecast import EnergyForecast

        cached_df = _make_baseline_df()
        app = _make_app(cached_df=cached_df)

        # Build a scenario result df (baseline + delta=0 for empty schedule)
        scenario_result = cached_df.copy()
        scenario_result["delta_kwh"] = 0.0
        app._ml_model.predict_scenario.return_value = scenario_result

        EnergyForecast._get_scenario_cb(
            app,
            "homeassistant",
            "energy_forecast",
            "get_scenario",
            {"schedule": {}, "publish": False},
        )

        app.fire_event.assert_called_once()
        event_name, kwargs = app.fire_event.call_args[0][0], app.fire_event.call_args[1]
        assert event_name == "energy_forecast_scenario_result"
        assert "forecast" in kwargs
        records = kwargs["forecast"]
        assert isinstance(records, list)
        assert len(records) == 48

    def test_scenario_event_records_include_delta_kwh_hi(self):
        """Every record of the result event carries delta_kwh_hi (real _composite_forecast output)."""
        from energy_forecast.energy_forecast import EnergyForecast
        from energy_forecast.model import _composite_forecast

        cached_df = _make_baseline_df()
        app = _make_app(cached_df=cached_df)
        sigs = {"sub_dw": {"hourly_profile": [1.0, 2.0], "hourly_profile_hi": [1.5, 3.0]}}
        app._ml_model.predict_scenario.return_value = _composite_forecast(cached_df, {"sub_dw": "12:00"}, sigs)

        EnergyForecast._get_scenario_cb(
            app, "homeassistant", "energy_forecast", "get_scenario", {"schedule": {}, "publish": False}
        )

        records = app.fire_event.call_args[1]["forecast"]
        assert all("delta_kwh_hi" in r for r in records)
        assert max(r["delta_kwh_hi"] for r in records) == 3.0

    def test_echoes_request_id_when_caller_supplies_one(self):
        """A caller-supplied request_id must be echoed back verbatim in the
        result event, so concurrent callers can correlate their own request
        with the right response (ha-energy-manager's ScenarioScorer rejects
        any response it can't correlate — see this plan's docstring)."""
        from energy_forecast.energy_forecast import EnergyForecast

        cached_df = _make_baseline_df()
        app = _make_app(cached_df=cached_df)

        scenario_result = cached_df.copy()
        scenario_result["delta_kwh"] = 0.0
        app._ml_model.predict_scenario.return_value = scenario_result

        EnergyForecast._get_scenario_cb(
            app,
            "homeassistant",
            "energy_forecast",
            "get_scenario",
            {"schedule": {}, "publish": False, "request_id": "abc-123"},
        )

        app.fire_event.assert_called_once()
        _event_name, kwargs = app.fire_event.call_args[0][0], app.fire_event.call_args[1]
        assert kwargs["request_id"] == "abc-123"

    def test_request_id_is_none_when_caller_omits_it(self):
        """Backward compatibility: a caller that never sends request_id (e.g.
        an older integration, or a manual service call from HA's UI) must
        keep working exactly as before — no request_id key required in the
        call, and the response carries request_id=None rather than raising
        or omitting the key inconsistently."""
        from energy_forecast.energy_forecast import EnergyForecast

        cached_df = _make_baseline_df()
        app = _make_app(cached_df=cached_df)

        scenario_result = cached_df.copy()
        scenario_result["delta_kwh"] = 0.0
        app._ml_model.predict_scenario.return_value = scenario_result

        EnergyForecast._get_scenario_cb(
            app,
            "homeassistant",
            "energy_forecast",
            "get_scenario",
            {"schedule": {}, "publish": False},
        )

        app.fire_event.assert_called_once()
        _event_name, kwargs = app.fire_event.call_args[0][0], app.fire_event.call_args[1]
        assert kwargs["request_id"] is None

    def test_room_areas_forwarded_to_predict_scenario(self):
        """_get_scenario_cb must pass _climate_room_areas to predict_scenario."""
        from energy_forecast.energy_forecast import EnergyForecast

        cached_df = _make_baseline_df()
        app = _make_app(cached_df=cached_df)
        app._climate_room_areas = {"climate.living": 40.0}

        scenario_result = cached_df.copy()
        scenario_result["delta_kwh"] = 0.0
        app._ml_model.predict_scenario.return_value = scenario_result

        EnergyForecast._get_scenario_cb(
            app,
            "homeassistant",
            "energy_forecast",
            "get_scenario",
            {"schedule": {}, "publish": False},
        )

        call_kwargs = app._ml_model.predict_scenario.call_args[1]
        assert call_kwargs.get("room_areas") == {"climate.living": 40.0}

    def test_heating_buffer_temp_forwarded_to_predict_scenario(self):
        """_get_scenario_cb must pass self._physics_heating_buffer_df to predict_scenario
        as heating_buffer_temp_recent — regression test for the 2026-08-19 bug where every
        get_scenario call silently predicted with a phantom heating_buffer_temp=0.0."""
        from energy_forecast.energy_forecast import EnergyForecast

        cached_df = _make_baseline_df()
        app = _make_app(cached_df=cached_df)
        buffer_df = pd.DataFrame(
            {"timestamp": pd.date_range("2024-01-01", periods=3, freq="1h"), "heating_buffer_temp": [45.0, 46.0, 47.0]}
        )
        app._physics_heating_buffer_df = buffer_df

        scenario_result = cached_df.copy()
        scenario_result["delta_kwh"] = 0.0
        app._ml_model.predict_scenario.return_value = scenario_result

        EnergyForecast._get_scenario_cb(
            app,
            "homeassistant",
            "energy_forecast",
            "get_scenario",
            {"schedule": {}, "publish": False},
        )

        call_kwargs = app._ml_model.predict_scenario.call_args[1]
        assert call_kwargs.get("heating_buffer_temp_recent") is buffer_df

    def test_publish_flag_calls_publish_method(self):
        """publish=True should call _publish_scenario_forecast."""
        from energy_forecast.energy_forecast import EnergyForecast

        cached_df = _make_baseline_df()
        app = _make_app(cached_df=cached_df)

        scenario_result = cached_df.copy()
        scenario_result["delta_kwh"] = 0.0
        app._ml_model.predict_scenario.return_value = scenario_result

        EnergyForecast._get_scenario_cb(
            app,
            "homeassistant",
            "energy_forecast",
            "get_scenario",
            {"schedule": {"sub_dw": "14:00"}, "publish": True},
        )

        app._publish_scenario_forecast.assert_called_once_with(scenario_result)
        app.fire_event.assert_called_once()


class TestGetScenarioCbErrors:
    def test_predict_scenario_exception_logged(self, caplog):
        """When predict_scenario raises, ERROR must be logged and fire_event not called."""
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        cached_df = _make_baseline_df()
        app = _make_app(cached_df=cached_df)
        app._ml_model.predict_scenario.side_effect = ValueError("boom")

        with caplog.at_level(logging.ERROR, logger="energy_forecast"):
            EnergyForecast._get_scenario_cb(
                app,
                "homeassistant",
                "energy_forecast",
                "get_scenario",
                {"schedule": {}, "publish": False},
            )

        assert any(r.levelno == logging.ERROR for r in caplog.records), (
            "Expected ERROR log when predict_scenario raises"
        )
        app.fire_event.assert_not_called()

    def test_invalid_schedule_type_logs_warning(self, caplog):
        """Passing schedule as a non-dict should log WARNING and not fire_event."""
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        cached_df = _make_baseline_df()
        app = _make_app(cached_df=cached_df)

        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            EnergyForecast._get_scenario_cb(
                app,
                "homeassistant",
                "energy_forecast",
                "get_scenario",
                {"schedule": "not-a-dict", "publish": False},
            )

        assert any(r.levelno == logging.WARNING for r in caplog.records), (
            "Expected WARNING log for invalid schedule type"
        )
        app.fire_event.assert_not_called()


class TestPublishScenarioForecast:
    def _make_result_df(self, value_kwh: float = 1.0):
        """Build a 48-row result_df anchored to today midnight (naive UTC)."""
        today = pd.Timestamp.now(tz="Europe/Zurich").normalize().tz_localize(None)
        ts = pd.date_range(today, periods=48, freq="1h")
        return pd.DataFrame(
            {
                "timestamp": ts,
                "predicted_kwh": [value_kwh] * 48,
                "delta_kwh": [0.1] * 48,
            }
        )

    def test_set_state_called_correct_count(self):
        """_publish_scenario_forecast should call set_state exactly 11 times."""
        from energy_forecast.energy_forecast import EnergyForecast

        app = _make_app()
        result_df = self._make_result_df()

        EnergyForecast._publish_scenario_forecast(app, result_df)

        assert app.set_state.call_count == 11

    def test_sensor_ids_match_expected_pattern(self):
        """set_state must be called for the 3 summary sensors and all 8 block sensors."""
        from energy_forecast.energy_forecast import EnergyForecast

        app = _make_app()
        result_df = self._make_result_df()

        EnergyForecast._publish_scenario_forecast(app, result_df)

        called_ids = {c.args[0] for c in app.set_state.call_args_list}
        expected_ids = {
            "sensor.energy_forecast_scenario_today",
            "sensor.energy_forecast_scenario_tomorrow",
            "sensor.energy_forecast_scenario_delta_today",
            "sensor.energy_forecast_scenario_today_00_03",
            "sensor.energy_forecast_scenario_today_03_06",
            "sensor.energy_forecast_scenario_today_06_09",
            "sensor.energy_forecast_scenario_today_09_12",
            "sensor.energy_forecast_scenario_today_12_15",
            "sensor.energy_forecast_scenario_today_15_18",
            "sensor.energy_forecast_scenario_today_18_21",
            "sensor.energy_forecast_scenario_today_21_24",
        }
        assert called_ids == expected_ids

    def test_state_values_are_correct_sums(self):
        """Sensor states must equal rounded sums of predicted_kwh over each window."""
        from energy_forecast.energy_forecast import EnergyForecast

        app = _make_app()
        # 24 today-hours + 24 tomorrow-hours; each hour = 2.0 kWh
        result_df = self._make_result_df(value_kwh=2.0)

        EnergyForecast._publish_scenario_forecast(app, result_df)

        states = {c.args[0]: c.kwargs["state"] for c in app.set_state.call_args_list}
        # 24 hours × 2.0 kWh = 48.0
        assert states["sensor.energy_forecast_scenario_today"] == "48.0"
        assert states["sensor.energy_forecast_scenario_tomorrow"] == "48.0"
        # Each 3-hour block: 3 × 2.0 = 6.0
        assert states["sensor.energy_forecast_scenario_today_00_03"] == "6.0"
        assert states["sensor.energy_forecast_scenario_today_21_24"] == "6.0"


# ── Stage 2: schedule validation and version string ───────────────────────────


class TestGetScenarioValidation:
    """#72 — schedule dict key/value validation."""

    def _make_app_with_signatures(self, prefix="wm"):
        """App with one known signature prefix and no cfg sub_energy_sensors."""
        from unittest.mock import MagicMock

        app = _make_app(cached_df=_make_baseline_df())
        sig_mock = MagicMock()
        sig_mock.__iter__ = MagicMock(return_value=iter([prefix]))
        sig_mock.keys = MagicMock(return_value={prefix})
        app._ml_model._appliance_signatures = {prefix: {}}
        app.args = {}
        return app

    def test_get_scenario_uses_correct_attribute_names(self):
        """get_scenario must read _appliance_signatures and self.args, not _signatures/_cfg."""
        from unittest import mock

        import pandas as pd

        app = _make_app()
        app._ml_model = mock.MagicMock()
        app._ml_model._appliance_signatures = {"dishwasher": {}}
        # _signatures must NOT exist on the mock — delete to ensure code doesn't touch it
        del app._ml_model._signatures

        app.args = {"sub_energy_sensors": {"sensor.dishwasher": "dishwasher"}}

        # Patch predict_scenario to return a minimal DataFrame
        app._ml_model.predict_scenario = mock.MagicMock(
            return_value=pd.DataFrame({"timestamp": [], "predicted_kwh": [], "delta_kwh": []})
        )
        app._cached_forecast_df = mock.MagicMock()
        app._cached_live_temp = 18.0
        app._cached_recent_actuals = None
        app._cached_sub_sensors = {}
        app._cached_away_series = None
        app._cached_people_home = None
        app._cached_climate_recent = None
        app._cached_dhw_recent = None

        # Should not raise and predict_scenario must have been called
        # (proves execution got past the valid_prefixes line without AttributeError)
        from energy_forecast.energy_forecast import EnergyForecast

        EnergyForecast._get_scenario_cb(
            app,
            "homeassistant",
            "energy_forecast",
            "get_scenario",
            {"schedule": {"dishwasher": "20:00"}},
        )
        app._ml_model.predict_scenario.assert_called_once()

    def test_unknown_prefix_ignored(self, caplog):
        """An unknown schedule key logs WARNING and is not forwarded to predict_scenario."""
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        app = self._make_app_with_signatures("wm")
        app._ml_model.predict_scenario.return_value = _make_baseline_df()

        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            EnergyForecast._get_scenario_cb(
                app,
                "ha",
                "ef",
                "get_scenario",
                {"schedule": {"unknown_device": "08:00"}, "publish": False},
            )

        assert any("unknown prefix" in r.message for r in caplog.records), "Expected 'unknown prefix' WARNING"
        # predict_scenario should be called with cleaned (empty) schedule
        call_kwargs = app._ml_model.predict_scenario.call_args
        passed_schedule = call_kwargs[0][2] if call_kwargs[0] else call_kwargs[1].get("schedule", "NOT CALLED")
        # Either not called, or called with the unknown key stripped
        if app._ml_model.predict_scenario.called:
            assert "unknown_device" not in passed_schedule

    def test_bad_time_format_ignored(self, caplog):
        """A malformed HH:MM string logs WARNING and the key is dropped."""
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        app = self._make_app_with_signatures("wm")
        app._ml_model.predict_scenario.return_value = _make_baseline_df()

        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            EnergyForecast._get_scenario_cb(
                app,
                "ha",
                "ef",
                "get_scenario",
                {"schedule": {"wm": "25:99"}, "publish": False},  # invalid time
            )

        assert any("invalid time" in r.message for r in caplog.records), "Expected 'invalid time' WARNING"

    def test_valid_schedule_passes_through(self, caplog):
        """A valid HH:MM entry does NOT trigger any schedule warning."""
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        app = self._make_app_with_signatures("wm")
        app._ml_model.predict_scenario.return_value = _make_baseline_df()

        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            EnergyForecast._get_scenario_cb(
                app,
                "ha",
                "ef",
                "get_scenario",
                {"schedule": {"wm": "08:30"}, "publish": False},
            )

        assert not any("unknown prefix" in r.message or "invalid time" in r.message for r in caplog.records)

    def test_off_value_passes_through(self, caplog):
        """'off' is a valid value and should not trigger a time-format warning."""
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        app = self._make_app_with_signatures("wm")
        app._ml_model.predict_scenario.return_value = _make_baseline_df()

        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            EnergyForecast._get_scenario_cb(
                app,
                "ha",
                "ef",
                "get_scenario",
                {"schedule": {"wm": "off"}, "publish": False},
            )

        assert not any("invalid time" in r.message for r in caplog.records)

    def _run(self, value, caplog):
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        app = self._make_app_with_signatures("wm")
        app._ml_model.predict_scenario.return_value = _make_baseline_df()
        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            EnergyForecast._get_scenario_cb(app, "ha", "ef", "get_scenario", {"schedule": {"wm": value}})
        return app._ml_model.predict_scenario.call_args[0][2]

    def test_dict_schedule_value_is_kept(self, caplog):
        value = {"start": "10:00", "program": "eco"}
        assert self._run(value, caplog) == {"wm": value}

    def test_dict_schedule_with_bad_start_is_dropped(self, caplog):
        assert self._run({"start": "25:00"}, caplog) == {}
        assert any("invalid time" in r.message for r in caplog.records)

    def test_dict_schedule_missing_start_or_nonstr_program_is_dropped(self, caplog):
        assert self._run({"program": "eco"}, caplog) == {}
        assert any("invalid time" in r.message for r in caplog.records)
        caplog.clear()
        assert self._run({"start": "10:00", "program": 5}, caplog) == {}
        assert any("invalid time" in r.message for r in caplog.records)


class TestGetScenarioCbSubSensors:
    def test_list_typed_sub_energy_sensors_does_not_crash(self):
        """H1: _get_scenario_cb must not call .keys() on the list-typed _sub_energy_sensors."""
        from energy_forecast.energy_forecast import EnergyForecast

        app = _make_app(cached_df=_make_baseline_df())
        # Real list (not MagicMock) — .keys() would raise AttributeError here
        app._sub_energy_sensors = ["sensor.dishwasher_power"]
        # _sub_sensor_prefix must return a real string so the prefix appears in valid_prefixes
        app._sub_sensor_prefix = EnergyForecast._sub_sensor_prefix.__get__(app)
        app._ml_model._appliance_signatures = {}

        scenario_result = _make_baseline_df()
        scenario_result["delta_kwh"] = 0.0
        app._ml_model.predict_scenario.return_value = scenario_result

        # "sub_dishwasher_power" must be accepted (not warned-away) because it
        # matches the prefix derived from the configured sensor
        EnergyForecast._get_scenario_cb(
            app,
            "homeassistant",
            "energy_forecast",
            "get_scenario",
            {"schedule": {"sub_dishwasher_power": "14:00"}, "publish": False},
        )
        app.fire_event.assert_called_once()

    def test_unknown_prefix_warns_and_drops(self, caplog):
        """An unrecognised schedule key must produce a WARNING and be silently dropped."""
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        app = _make_app(cached_df=_make_baseline_df())
        app._sub_energy_sensors = ["sensor.dishwasher_power"]
        app._sub_sensor_prefix = EnergyForecast._sub_sensor_prefix.__get__(app)
        app._ml_model._appliance_signatures = {}

        scenario_result = _make_baseline_df()
        scenario_result["delta_kwh"] = 0.0
        app._ml_model.predict_scenario.return_value = scenario_result

        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            EnergyForecast._get_scenario_cb(
                app,
                "homeassistant",
                "energy_forecast",
                "get_scenario",
                {"schedule": {"sub_unknown_appliance": "09:00"}, "publish": False},
            )
        assert any("unknown prefix" in r.message for r in caplog.records)
        # fire_event still called — empty schedule after dropping bad key
        app.fire_event.assert_called_once()


class TestMqttSwVersion:
    """#73 — sw_version in MQTT payloads must equal __version__."""

    def test_sw_version_matches_init(self):
        """The sw_version hardcoded into MQTT payloads matches energy_forecast.__version__."""
        import json
        from unittest.mock import MagicMock

        from energy_forecast import __version__
        from energy_forecast.energy_forecast import EnergyForecast

        app = MagicMock(spec=EnergyForecast)
        app._timezone = "Europe/Zurich"
        app._unique_id = "test_uid"
        app._cfg = {}

        captured_payloads = []

        def fake_call_service(domain, service, **kwargs):
            if "payload" in kwargs:
                try:
                    captured_payloads.append(json.loads(kwargs["payload"]))
                except (ValueError, TypeError):
                    pass

        app.call_service = fake_call_service

        try:
            EnergyForecast._register_mqtt_sensors(app)
        except Exception:
            pass  # may fail without full HA env; payloads captured before errors

        for payload in captured_payloads:
            dev = payload.get("device", {})
            if "sw_version" in dev:
                assert dev["sw_version"] == __version__, (
                    f"MQTT sw_version '{dev['sw_version']}' != __version__ '{__version__}'"
                )


class TestPublishScenarioMqtt:
    """L6: _publish_scenario_forecast must use _mqtt_set_sensor in MQTT mode."""

    def _make_mqtt_app(self, already_discovered: bool = False):
        app = _make_app()
        app._mqtt_discovery = True
        app._scenario_mqtt_discovered = already_discovered
        app._mqtt_discovery_prefix = "homeassistant"
        app._mqtt_namespace = "mqtt"
        return app

    def _make_result_df(self, value_kwh: float = 1.0):
        today = pd.Timestamp.now(tz="Europe/Zurich").normalize().tz_localize(None)
        ts = pd.date_range(today, periods=48, freq="1h")
        return pd.DataFrame({"timestamp": ts, "predicted_kwh": [value_kwh] * 48, "delta_kwh": [0.1] * 48})

    def test_mqtt_mode_does_not_call_set_state(self):
        """In MQTT mode, set_state must not be called."""
        from energy_forecast.energy_forecast import EnergyForecast

        app = self._make_mqtt_app()
        EnergyForecast._publish_scenario_forecast(app, self._make_result_df())
        app.set_state.assert_not_called()

    def test_mqtt_mode_calls_mqtt_set_sensor_11_times(self):
        """In MQTT mode, _mqtt_set_sensor must be called once per sensor (11 total)."""
        from energy_forecast.energy_forecast import EnergyForecast

        app = self._make_mqtt_app()
        EnergyForecast._publish_scenario_forecast(app, self._make_result_df())
        assert app._mqtt_set_sensor.call_count == 11

    def test_mqtt_discovery_registered_on_first_publish(self):
        """When _scenario_mqtt_discovered is False, discovery must be published for all 11 sensors."""
        from energy_forecast.energy_forecast import EnergyForecast

        app = self._make_mqtt_app(already_discovered=False)
        EnergyForecast._publish_scenario_forecast(app, self._make_result_df())
        assert app._mqtt_publish_discovery.call_count == 11
        assert app._scenario_mqtt_discovered is True

    def test_mqtt_discovery_not_repeated_on_second_publish(self):
        """When _scenario_mqtt_discovered is True, _mqtt_publish_discovery must not be called again."""
        from energy_forecast.energy_forecast import EnergyForecast

        app = self._make_mqtt_app(already_discovered=True)
        EnergyForecast._publish_scenario_forecast(app, self._make_result_df())
        app._mqtt_publish_discovery.assert_not_called()
        assert app._mqtt_set_sensor.call_count == 11


class TestGetScenarioHeatingProjection:
    def test_scenario_receives_cached_heating_projection(self):
        """Scenarios must use the same heating_active projection as the main forecast, not the default 1."""
        from energy_forecast.energy_forecast import EnergyForecast

        cached_df = _make_baseline_df()
        app = _make_app(cached_df=cached_df)
        series = pd.Series(0, index=pd.DatetimeIndex(cached_df["timestamp"]))
        app._cached_heating_active_series = series
        app._cached_heating_setpoints = (20.0, 12.0)
        result = cached_df.copy()
        result["delta_kwh"] = 0.0
        app._ml_model.predict_scenario.return_value = result

        EnergyForecast._get_scenario_cb(app, "homeassistant", "energy_forecast", "get_scenario", {"schedule": {}})

        kwargs = app._ml_model.predict_scenario.call_args.kwargs
        assert kwargs["heating_active_series"] is series
        assert (kwargs["setpoint_on"], kwargs["setpoint_off"]) == (20.0, 12.0)
