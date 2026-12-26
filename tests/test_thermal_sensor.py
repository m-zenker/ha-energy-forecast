"""The thermal pressure sensor shows the demand of the rooms as they are now (p05)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from energy_forecast import model as mm
from energy_forecast.energy_forecast import EnergyForecast
from energy_forecast.model import RoomNow, current_thermal_pressure

NOON = pd.Timestamp("2026-12-20 13:10")
UID = "energy_forecast_thermal_pressure_net"


def _forecast(radiation=0.0, hours=48) -> pd.DataFrame:
    times = pd.date_range(NOON.floor("1h"), periods=hours, freq="1h")
    return pd.DataFrame({"timestamp": times, "temp_c": 5.0, "direct_radiation_wm2": radiation})


class App:
    """Rooms as {entity: (state, current temperature, setpoint)}; None = Home Assistant does not know the entity."""

    def __init__(self, rooms, mqtt, areas=None):
        self._climate_entities, self._rooms = list(rooms), rooms
        self._climate_room_areas = areas or {}
        self._mqtt_discovery = mqtt
        self._mqtt_discovery_prefix = "homeassistant"
        self._ml_model = SimpleNamespace(_tau_hours=12.0)
        self.sent, self.states = {}, {}

    def __getattr__(self, name):
        try:
            return EnergyForecast.__dict__[name].__get__(self)
        except KeyError:
            raise AttributeError(name) from None

    def get_state(self, entity, attribute=None):
        assert attribute == "all"
        room = self._rooms[entity]
        if room is None:
            return None
        if isinstance(room, Exception):
            raise room
        state, current, setpoint = room
        return {"state": state, "attributes": {"current_temperature": current, "temperature": setpoint}}

    def _mqtt_send(self, topic, payload, retain=True):
        self.sent[topic.rsplit("/", 1)[1]] = payload

    def set_state(self, entity, state, attributes):
        assert entity == f"sensor.{UID}"
        self.states = {"state": state, "attributes": attributes}

    def published(self, forecast=None):
        """(state text, attributes) after an update."""
        self._publish_thermal_pressure(None, _forecast() if forecast is None else forecast, NOON)
        if self._mqtt_discovery:
            return self.sent["state"], json.loads(self.sent["attributes"])
        return self.states["state"], self.states["attributes"]


@pytest.fixture(params=[True, False], ids=["mqtt", "states"])
def mqtt(request):
    return request.param


def test_steady_cold_room_counts(mqtt):
    """The state in Home Assistant has no age limit: a room can stay 1 °C too cold for hours."""
    state, attrs = App({"climate.a": ("heat", 20.0, 21.0)}, mqtt).published()
    assert float(state) == 1.0
    assert (attrs["rooms_used"], attrs["rooms_total"], attrs["unit_of_measurement"]) == (1, 1, "°C")
    assert attrs["tau_hours"] == 12.0


@pytest.mark.parametrize(
    "missing",
    [
        None,
        ("unavailable", 15.0, 21.0),
        ("unknown", 15.0, 21.0),
        ("off", 15.0, None),
        ("heat", None, 21.0),
        ("heat", "nan", 21.0),
        TimeoutError(),
    ],
)
def test_room_without_readings_is_left_out(mqtt, missing):
    """With its area: the others would look too warm otherwise."""
    app = App({"climate.a": ("heat", 20.0, 21.0), "climate.b": missing}, mqtt, areas={"climate.b": 100.0})
    state, attrs = app.published()
    assert float(state) == 1.0
    assert (attrs["rooms_used"], attrs["rooms_total"]) == (1, 2)


def test_no_usable_room_is_unknown(mqtt):
    state, attrs = App({"climate.a": ("unavailable", None, None)}, mqtt).published()
    assert state == ("None" if mqtt else "unavailable")
    assert (attrs["rooms_used"], attrs["rooms_total"]) == (0, 1)


@pytest.mark.parametrize("off", [("off", 15.0, 21.0), ("off", 15.0, None)])
def test_switched_off_room_wants_no_heat(mqtt, off):
    """It is below its old target, but nobody wants it heated. If all are off, the demand is 0, not unknown."""
    app = App({"climate.a": ("heat", 20.0, 21.0), "climate.b": off}, mqtt, areas={"climate.b": 100.0})
    state, attrs = app.published()
    assert float(state) == 1.0
    assert (attrs["rooms_used"], attrs["rooms_total"]) == (1, 2)
    state, attrs = App({"climate.a": off}, mqtt).published()
    assert float(state) == 0.0
    assert (attrs["rooms_used"], attrs["rooms_total"]) == (0, 1)


def test_off_and_unreadable_rooms_together_are_unknown(mqtt):
    rooms = {"climate.a": ("off", 15.0, 21.0), "climate.b": ("unavailable", None, None)}
    assert App(rooms, mqtt).published()[0] == ("None" if mqtt else "unavailable")


@pytest.mark.parametrize("gap", ["value", "row", "column", "empty"])
def test_radiation_missing_for_this_hour(mqtt, gap):
    """No typical value instead: the sensor shows the demand without the sun, and says so."""
    forecast = _forecast(100.0)
    if gap == "value":
        forecast.loc[0, "direct_radiation_wm2"] = np.nan
    elif gap == "row":
        forecast = forecast.iloc[1:]
    elif gap == "column":
        forecast = forecast.drop(columns="direct_radiation_wm2")
    else:
        forecast = pd.DataFrame()
    state, attrs = App({"climate.a": ("heat", 19.0, 21.0)}, mqtt).published(forecast)
    assert float(state) == 2.0
    assert attrs["solar_known"] is False


def test_sun_reduces_the_demand(mqtt):
    state, attrs = App({"climate.a": ("heat", 19.0, 21.0)}, mqtt).published(_forecast(100.0))
    assert float(state) == 1.0
    assert (attrs["gross"], attrs["solar_known"]) == (2.0, True)


def test_no_climate_entities(mqtt):
    state, attrs = App({}, mqtt).published()
    assert float(state) == 0.0
    assert attrs["rooms_total"] == 0


def test_same_value_as_before_for_fresh_rooms():
    """Only steady, missing and unknown rooms change."""
    rooms = {"a": (19.2, 21.0), "b": (22.0, 20.0), "c": (17.5, 18.1)}
    areas = {"a": 40.0, "b": 12.0}  # c: default
    hour = NOON.floor("1h")
    df = _forecast(60.0, hours=1).assign(
        gross_kwh=1.0, precipitation_mm=0.0, sunshine_min=0.0, wind_kmh=5.0, cloud_cover_pct=50.0
    )
    climate = {
        eid: pd.DataFrame({"timestamp": [hour], "current_temp": [now], "setpoint": [target]})
        for eid, (now, target) in rooms.items()
    }
    weather = df.drop(columns="gross_kwh")
    before = mm._engineer_features(df[["timestamp", "gross_kwh"]], weather, None, climate_dfs=climate, room_areas=areas)
    result = current_thermal_pressure({eid: RoomNow(*r) for eid, r in rooms.items()}, areas, 60.0, hour.hour)
    assert before["thermal_pressure_net"].iloc[0] > 0
    assert result.net == pytest.approx(before["thermal_pressure_net"].iloc[0], abs=1e-6)
    assert result.gross == pytest.approx(before["thermal_pressure"].iloc[0], abs=1e-6)


@pytest.mark.parametrize("hour, factor", [(8, 0), (10, 0), (11, 0), (12, 0.7071), (13, 1), (14, 0.7071), (15, 0)])
def test_sun_factor_is_the_one_of_the_model(hour, factor):
    assert mm.sun_factor(hour) == pytest.approx(factor, abs=1e-4)


def test_value_does_not_depend_on_drop_features(tmp_path):
    """The model may be trained without these features; the sensor stays (#120)."""
    app = App({"climate.a": ("heat", 20.0, 21.0)}, False)
    app._ml_model = mm.EnergyForecastModel(tmp_path)
    app._ml_model.feature_cols, app._ml_model._drop_features = ["hour"], ("thermal_pressure_net",)
    assert float(app.published()[0]) == 1.0


def test_uncalibrated_time_constant_stays_empty(mqtt):
    app = App({}, mqtt)
    app._ml_model._tau_hours = None
    assert app.published()[1]["tau_hours"] is None


def test_an_update_publishes_the_live_value(tmp_path, monkeypatch):
    """The whole path of an update, with the radiation of the current hour."""
    from tests.test_energy_forecast import TestUpdateSensorsWeatherOutage as Setup

    helper = Setup()
    noon = pd.Timestamp("2026-12-02 13:05")
    stub = helper._setup(tmp_path, monkeypatch, helper._good_frame(), now=noon)  # 100 W/m² at every hour
    stub._read_live_rooms = lambda: {"climate.a": RoomNow(18.0, 21.0)}
    EnergyForecast._update_sensors(stub)
    (state,) = [c["state"] for c in stub.set_state_calls if c["entity_id"] == f"sensor.{UID}"]
    assert float(state) == 2.0


def test_an_error_here_does_not_stop_the_forecast(tmp_path, monkeypatch, caplog):
    from tests.test_energy_forecast import TestUpdateSensorsWeatherOutage as Setup

    helper = Setup()
    stub = helper._setup(tmp_path, monkeypatch, helper._good_frame())

    def broken():
        raise RuntimeError("odd thermostat")

    stub._read_live_rooms = broken
    EnergyForecast._update_sensors(stub)
    assert "sensor.energy_forecast_today" in {c["entity_id"] for c in stub.set_state_calls}
    assert "Thermal pressure" in caplog.text


def test_unit_in_mqtt_discovery():
    from tests.test_energy_forecast_physics_config import _make_app

    app = _make_app({"mqtt_discovery": True})
    app.initialize()
    EnergyForecast._mqtt_publish_all_discovery(app)
    (call,) = [c for c in app._mqtt_publish_discovery.call_args_list if c.args[0] == UID]
    assert call.args[2] == "°C"
