"""Units Home Assistant uses for energy and temperature, and their conversion to kWh and °C.

The spelling is that of Home Assistant. Case matters, because mWh and MWh differ by a factor of a billion; it is
ignored only for kWh and Wh, which cannot be mistaken for anything else.
"""

from __future__ import annotations

from typing import Any

ENERGY_TO_KWH: dict[str, float] = {
    "mWh": 1e-6,
    "Wh": 0.001,
    "kWh": 1.0,
    "MWh": 1000.0,
    "GWh": 1e6,
    "J": 1 / 3.6e6,
    "kJ": 1 / 3600,
    "MJ": 1 / 3.6,
    "GJ": 1000 / 3.6,
}
TEMPERATURE_UNITS = ("°C", "°F", "K")


class UnsupportedUnit(ValueError):
    """The unit is known not to be an energy (or temperature) unit this app can convert."""


def clean(unit: Any) -> str:
    """The unit as text; empty if there is none."""
    return unit.strip() if isinstance(unit, str) else ""


def energy_factor(unit: Any) -> float:
    """Factor from *unit* to kWh; 1 without a unit."""
    text = clean(unit)
    if not text:
        return 1.0
    text = {"kwh": "kWh", "wh": "Wh"}.get(text.lower(), text)
    if text not in ENERGY_TO_KWH:
        raise UnsupportedUnit(f"{text!r} is not a supported energy unit ({', '.join(ENERGY_TO_KWH)})")
    return ENERGY_TO_KWH[text]


def to_celsius(value: Any, unit: Any) -> Any:
    """*value* (number, array or Series) in °C; unchanged without a unit."""
    text = clean(unit)
    if text in ("", "°C"):
        return value
    if text == "°F":
        return (value - 32) / 1.8
    if text == "K":
        return value - 273.15
    raise UnsupportedUnit(f"{text!r} is not a supported temperature unit ({', '.join(TEMPERATURE_UNITS)})")
