"""Units of energy meters and temperature sensors (p11)."""

from __future__ import annotations

import pytest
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
