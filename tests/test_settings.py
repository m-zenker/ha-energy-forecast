"""Settings mean what the README says (01.11, 01.13 to 01.16)."""

from __future__ import annotations

import pytest
from energy_forecast.energy_forecast import EnergyForecast

from tests.test_energy_forecast_physics_config import _make_app

ROOM = {"climate_entity": "climate.a", "temp_sensor": "sensor.a", "area_m2": 20}


def _start(args: dict):
    app = _make_app(args)
    app._validate_config = EnergyForecast._validate_config.__get__(app, type(app))
    app.initialize()
    return app


def _warnings(app) -> list[str]:
    return [c.args[0] % c.args[1:] for c in app.logger.warning.call_args_list]


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, []),
        ("", []),
        ("  ", []),
        ("a", ["a"]),
        ("a, b,", ["a", "b"]),
        ({"entity_id": "a"}, [{"entity_id": "a"}]),
        (["a", "b"], ["a", "b"]),
        (("a",), ["a"]),
        (["a", None, ""], ["a"]),
        (5, [5]),
    ],
)
def test_as_list(value, expected):
    from energy_forecast.settings import as_list

    assert as_list(value) == expected


def test_one_value_works_like_a_list():
    app = _start(
        {
            "drop_feature_groups": "heating_buffer",
            "sub_energy_sensors": "sensor.dryer",
            "baseline_included_sensors": "sensor.dryer",
            "climate_entities": "climate.a, climate.b",
            "presence_sensors": "person.a",
            "physics": {"room_thermostats": ROOM},
        }
    )
    assert app._drop_feature_groups == ["heating_buffer"]
    assert app._presence_sensors == ["person.a"]
    assert app._sub_energy_sensors == ["sensor.dryer"]
    assert app._baseline_included_sensors == ["sensor.dryer"]
    assert app._climate_entities == ["climate.a", "climate.b"]
    assert [r["climate_entity"] for r in app._room_thermostats] == ["climate.a"]


def test_one_sub_sensor_with_a_program():
    app = _start({"sub_energy_sensors": {"entity_id": "sensor.dryer", "program_sensor": "sensor.program"}})
    assert app._sub_energy_sensors == ["sensor.dryer"]
    assert app._program_sensors == {"sensor.dryer": "sensor.program"}


@pytest.mark.parametrize("physics", [None, {}, True, {"dhw_power_w": 3000}])
def test_physics_on(physics):
    app = _start({"physics": physics})
    assert app._physics_model is not None
    assert not any("physics" in w for w in _warnings(app))


@pytest.mark.parametrize(
    "physics, warned", [(False, False), ("off", True), ("yes", True), (0, True), (1, True), ([], True)]
)
def test_physics_off(physics, warned):
    app = _start({"physics": physics})
    assert app._physics_model is None
    services = [c.args[0] for c in app.register_service.call_args_list]
    assert services == ["energy_forecast/get_scenario"]
    found = [w for w in _warnings(app) if w.startswith("physics")]
    assert len(found) == warned and all(repr(physics) in w for w in found)


def test_physics_absent_is_off():
    assert _start({})._physics_model is None


def test_halflife_zero_is_allowed():
    assert _start({"weight_halflife_days": 0})._weight_halflife == 0


@pytest.mark.parametrize("value", [-1, float("nan")])
def test_halflife_must_not_be_negative(value):
    with pytest.raises(ValueError, match="weight_halflife_days"):
        _start({"weight_halflife_days": value})


def test_included_sensor_without_sub_sensor_is_reported():
    subs = ["sensor.heat_pump", {"entity_id": "sensor.dryer"}]
    included = ["sensor.heat_pmup", "sensor.dryer"]
    app = _start({"sub_energy_sensors": subs, "baseline_included_sensors": included})
    found = [w for w in _warnings(app) if "baseline_included_sensors" in w]
    assert len(found) == 1 and "sensor.heat_pmup" in found[0] and "sensor.dryer" not in found[0]


def test_swapped_heating_thresholds_stop_the_start():
    with pytest.raises(ValueError, match=r"heating_temp_on.*16\.0.*heating_temp_off.*12\.0"):
        _start({"heating_temp_on": 16, "heating_temp_off": 12})


@pytest.mark.parametrize("on, off", [(12, 16), (14, 14)])
def test_valid_heating_thresholds(on, off):
    app = _start({"heating_temp_on": on, "heating_temp_off": off})
    assert (app._heating_temp_on_cfg, app._heating_temp_off_cfg) == (on, off)


@pytest.mark.parametrize(
    "value, expected",
    [
        ({"entity_id": "climate.a"}, ["climate.a"]),
        ([{"entity_id": "climate.a"}, "climate.b"], ["climate.a", "climate.b"]),
        ({"climate.a": None, "climate.b": None}, ["climate.a", "climate.b"]),
        (["climate.a", 5, {"name": "x"}], ["climate.a"]),
    ],
)
@pytest.mark.parametrize(
    "key, attribute",
    [("climate_entities", "_climate_entities"), ("baseline_included_sensors", "_baseline_included_sensors")],
)
def test_entity_lists_hold_only_ids(key, attribute, value, expected):
    app = _start({key: value})
    assert getattr(app, attribute) == expected
    skipped = [w for w in _warnings(app) if w.startswith(key) and "is not an entity id" in w]
    assert len(skipped) == (2 if 5 in value else 0)


def test_every_module_writes_to_the_app_log():
    """Messages of a module with its own logger would not appear in the log of the app."""
    import importlib
    import pkgutil

    import energy_forecast

    app = _start({})
    names = [m.name for m in pkgutil.iter_modules(energy_forecast.__path__) if m.name != "energy_history_backfill"]
    modules = [importlib.import_module(f"energy_forecast.{name}") for name in names]
    silent = [m.__name__ for m in modules if hasattr(m, "_LOGGER") and m._LOGGER is not app.logger]
    assert silent == []


@pytest.mark.parametrize(
    ("args", "expected"), [({}, True), ({"x": None}, True), ({"x": True}, True), ({"x": False}, False)]
)
def test_as_bool(args, expected):
    from energy_forecast.settings import as_bool

    assert as_bool(args, "x", default=True) is expected


@pytest.mark.parametrize("value", ["false", "off", 0, []])
def test_regime_temp_gate_must_be_true_or_false(value):
    with pytest.raises(ValueError, match="regime_temp_gate"):
        _start({"regime_temp_gate": value})


def test_regime_temp_gate_setting():
    assert _start({})._regime_temp_gate is True
    assert _start({"regime_temp_gate": False})._regime_temp_gate is False
