"""Units of energy meters and temperature sensors (p11)."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest
from energy_forecast import ha_data
from energy_forecast.energy_forecast import EnergyForecast
from energy_forecast.units import UnsupportedUnit, energy_factor, to_celsius


@pytest.mark.parametrize(
    "unit, one_kwh",
    [
        ("mWh", 1e6),
        ("Wh", 1000),
        ("kWh", 1),
        ("MWh", 0.001),
        ("GWh", 1e-6),
        ("J", 3.6e6),
        ("kJ", 3600),
        ("MJ", 3.6),
        ("GJ", 0.0036),
        ("wh", 1000),
        ("KWH", 1),
        (" kWh ", 1),
    ],
)
def test_energy_table(unit, one_kwh):
    assert one_kwh * energy_factor(unit) == pytest.approx(1.0)


def test_milli_and_mega_differ():
    assert energy_factor("MWh") == pytest.approx(1e9 * energy_factor("mWh"))


@pytest.mark.parametrize("unit", ["mwh", "MWH"])
def test_ambiguous_spelling_is_unsupported(unit):
    with pytest.raises(UnsupportedUnit):
        energy_factor(unit)


@pytest.mark.parametrize("unit", [None, "", "  ", 5])
def test_no_unit_is_kwh(unit):
    assert energy_factor(unit) == 1.0
    assert to_celsius(21.5, unit) == 21.5


@pytest.mark.parametrize("unit", ["kW", "W", "m³", "°C"])
def test_power_unit_is_unsupported(unit):
    with pytest.raises(UnsupportedUnit, match=unit):
        energy_factor(unit)


@pytest.mark.parametrize(
    "value, unit, celsius", [(21.5, "°C", 21.5), (32, "°F", 0), (212, "°F", 100), (273.15, "K", 0)]
)
def test_temperature_table(value, unit, celsius):
    assert to_celsius(value, unit) == pytest.approx(celsius)


@pytest.mark.parametrize("unit", ["kWh", "%", "C"])
def test_unknown_temperature_unit(unit):
    with pytest.raises(UnsupportedUnit):
        to_celsius(20.0, unit)


def test_kwh_and_celsius_are_exact():
    """Not multiplied by something close to 1: stored values must stay the same to the last digit."""
    assert energy_factor("kWh") == 1.0 and to_celsius(0.1 + 0.2, "°C") == 0.1 + 0.2


# ── History rows ─────────────────────────────────────────────────────────────

NOW = pd.Timestamp.now(tz="Europe/Zurich").floor("1h")
KWH = [100.0, 101.5, 101.5, 104.0, 0.5, 2.25]  # with an idle hour and a counter restart
CELSIUS = [20.0, 21.5, 19.0, 45.5, 50.0, 48.0]


class App:
    """One entity with one reading per hour; unit = one for all rows, or one per row (None: row without a unit)."""

    def __init__(self, values, unit, current=None, system="°C", climate=False):
        units = unit if isinstance(unit, list) else [unit] * len(values)
        self.current, self.system = current if current is not None else units[-1], system
        self.rows = []
        for i, (value, u) in enumerate(zip(values, units, strict=True)):
            attributes = {} if u is None else {"unit_of_measurement": u}
            if climate:
                attributes = {"current_temperature": value, "temperature": value + 1, "heating_power_request": 40}
            stamp = NOW - pd.Timedelta(hours=len(values) - i) + pd.Timedelta(minutes=5)
            self.rows.append(
                {"state": "heat" if climate else str(value), "attributes": attributes, "last_updated": stamp}
            )

    def get_history(self, entity_id, days=None, start_time=None, end_time=None):
        if start_time is None:
            return [self.rows]
        naive = [r["last_updated"].tz_localize(None) for r in self.rows]
        return [[r for r, t in zip(self.rows, naive, strict=True) if start_time <= t < end_time]]

    def get_state(self, entity_id, attribute=None):
        assert attribute == "unit_of_measurement"
        return self.current

    def get_plugin_config(self):
        return {"unit_system": {"temperature": self.system}}


def _energy(column):
    return {
        "history": lambda app, path, **k: ha_data.fetch_energy_history(app, "sensor.x", path, **k),
        "recent": lambda app, path, **k: ha_data.fetch_recent_energy(app, "sensor.x", path, **k),
        "15m": lambda app, path, **k: ha_data.fetch_energy_history_15m(app, "sensor.x", path, **k),
        "sub": lambda app, path: ha_data.fetch_sub_sensor_history(app, "sensor.x", path),
        "recent_sub": lambda app, path: ha_data.fetch_recent_sub_sensor(app, "sensor.x", path),
    }[column]


@pytest.mark.parametrize("reader", ["history", "recent", "15m", "sub", "recent_sub"])
@pytest.mark.parametrize("unit, factor", [("Wh", 1000), ("MWh", 0.001), ("MJ", 3.6)])
def test_every_energy_reader_converts(tmp_path, reader, unit, factor):
    expected = _energy(reader)(App(KWH, "kWh"), tmp_path / "a.csv")
    result = _energy(reader)(App([v * factor for v in KWH], unit), tmp_path / "b.csv")
    assert len(expected) > 2
    pd.testing.assert_frame_equal(result, expected, atol=1e-9)


@pytest.mark.parametrize("fetch", [ha_data.fetch_generic_sensor_history, ha_data.fetch_recent_generic_sensor])
@pytest.mark.parametrize("column", ["buffer_temp", "heating_buffer_temp"])
def test_tank_and_buffer_convert(tmp_path, fetch, column):
    expected = fetch(App(CELSIUS, "°C"), "sensor.x", tmp_path / "a.csv", column_name=column)
    result = fetch(App([v * 1.8 + 32 for v in CELSIUS], "°F"), "sensor.x", tmp_path / "b.csv", column_name=column)
    pd.testing.assert_frame_equal(result, expected, atol=1e-9)


@pytest.mark.parametrize("fetch", [ha_data.fetch_climate_history, ha_data.fetch_recent_climate])
def test_climate_uses_the_unit_of_home_assistant(tmp_path, fetch):
    fahrenheit = App([68.0, 70.0, 72.0], None, system="°F", climate=True)
    result = fetch(fahrenheit, "climate.x", tmp_path / "a.csv")
    assert result["current_temp"].tolist() == pytest.approx([20.0, 21.111111, 22.222222])
    assert (result["setpoint"] - result["current_temp"]).tolist() == pytest.approx([1 / 1.8] * 3)
    assert set(result["heating_power_request"]) == {40.0}  # percent


@pytest.mark.parametrize("column", ["heating_active", "value"])
def test_other_sensors_are_not_converted(tmp_path, column):
    result = ha_data.fetch_generic_sensor_history(App([1, 0, 1], "°F"), "x", tmp_path / "a.csv", column_name=column)
    assert result[column].tolist() == [1, 0, 1]


def test_unit_change_inside_window(tmp_path):
    values = [v * f for v, f in zip(KWH, [1000] * 3 + [1] * 3, strict=True)]
    result = ha_data.fetch_energy_history(App(values, ["Wh"] * 3 + ["kWh"] * 3), "sensor.x", tmp_path / "a.csv")
    expected = ha_data.fetch_energy_history(App(KWH, "kWh"), "sensor.x", tmp_path / "b.csv")
    pd.testing.assert_frame_equal(result, expected, atol=1e-9)


def test_rows_without_a_unit_take_the_last_one_then_the_current_one(tmp_path):
    values = [v * 1000 for v in KWH]
    app = App(values, [None, "Wh", None, None, "Wh", None], current="Wh")
    result = ha_data.fetch_energy_history(app, "sensor.x", tmp_path / "a.csv")
    expected = ha_data.fetch_energy_history(App(KWH, "kWh"), "sensor.x", tmp_path / "b.csv")
    pd.testing.assert_frame_equal(result, expected, atol=1e-9)


def test_meter_without_any_unit_counts_as_kwh_and_warns_once(tmp_path, caplog):
    for name in ("a.csv", "b.csv"):
        app = App(KWH, None, current=None)
        result = ha_data.fetch_energy_history(app, "sensor.unitless", tmp_path / name)
    assert result["gross_kwh"].max() == 2.5
    assert sum("has no unit" in r.getMessage() for r in caplog.records) == 1


def test_unsupported_unit_now(tmp_path):
    with pytest.raises(UnsupportedUnit):
        ha_data.fetch_energy_history(App(KWH, ["kWh"] * 5 + ["kW"]), "sensor.x", tmp_path / "a.csv")
    assert not (tmp_path / "a.csv").exists()


def test_rows_from_before_a_repaired_unit_are_dropped(tmp_path):
    """Otherwise a corrected sensor would stay unusable for 30 days."""
    result = ha_data.fetch_energy_history(App(KWH, ["kW"] * 2 + ["kWh"] * 4), "sensor.x", tmp_path / "a.csv")
    assert result["gross_kwh"].iloc[0] == 2.5  # 101.5 to 104, the first two kWh readings


def test_setting_wins_over_the_sensor(tmp_path):
    result = ha_data.fetch_energy_history(App(KWH, "kWh"), "sensor.x", tmp_path / "a.csv", energy_unit="Wh")
    assert result["gross_kwh"].max() == pytest.approx(0.0025)


@pytest.mark.parametrize(
    "state, unit, expected",
    [("50", "°F", 10.0), ("10", "°C", 10.0), ("10", None, 10.0), ("283.15", "K", 10.0), ("10", "kWh", None)],
)
def test_live_outdoor_temperature(state, unit, expected):
    app = SimpleNamespace(
        _outdoor_sensor="sensor.outdoor", get_state=lambda e, attribute=None: unit if attribute else state
    )
    result = EnergyForecast._read_live_temp(app)
    assert result == (pytest.approx(expected) if expected is not None else None)


def test_live_rooms_in_fahrenheit():
    full = {"state": "heat", "attributes": {"current_temperature": 68.0, "temperature": 71.6}}
    app = SimpleNamespace(
        _climate_entities=["climate.a"],
        get_state=lambda e, attribute: full,
        get_plugin_config=lambda: {"unit_system": {"temperature": "°F"}},
    )
    room = EnergyForecast._read_live_rooms(app)["climate.a"]
    assert (room.current_temp, room.setpoint) == (pytest.approx(20.0), pytest.approx(22.0))


def test_shared_tank_frame_converted_once(tmp_path):
    """The physics model reuses the frame of the hot-water sensor instead of reading it again."""
    frame = ha_data.fetch_recent_generic_sensor(
        App([122.0], "°F"), "sensor.x", tmp_path / "a.csv", column_name="buffer_temp"
    )
    app = SimpleNamespace(
        _physics_model=object(),
        _physics_config={"dhw_tank_temp_sensor": "sensor.x"},
        _dhw_buffer_sensor="sensor.x",
        _physics_dhw_tank_df=None,
        _timezone="Europe/Zurich",
    )
    EnergyForecast._fetch_physics_sensor_histories(app, recent_only=True, dhw_df=frame)
    assert app._physics_dhw_tank_df["buffer_temp"].tolist() == pytest.approx([50.0])


@pytest.mark.parametrize("setting, expected", [({}, None), ({"energy_unit": "Wh"}, "Wh")])
def test_only_a_given_setting_counts(setting, expected):
    from tests.test_energy_forecast_physics_config import _make_app

    app = _make_app(setting)
    app.initialize()
    assert app._energy_unit == expected


def test_invalid_setting_stops_the_start():
    from tests.test_energy_forecast_physics_config import _make_app

    with pytest.raises(UnsupportedUnit, match="energy_unit"):
        _make_app({"energy_unit": "kW"}).initialize()
