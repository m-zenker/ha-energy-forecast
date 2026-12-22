"""Local review 13 (physics): malformed hot-water overrides are skipped, never raised."""

from __future__ import annotations

import pandas as pd
import pytest
from energy_forecast.physics import ThermalPhysicsModel, verify_override_history


@pytest.mark.parametrize(
    "override",
    [
        {"legionella": ["2026-01-05", 24]},
        {"legionella": ["2026-01-05", -1]},
        {"legionella": ["2026-01-05", None]},
        {"legionella": ["soon", 14]},
        {"comfort_boost": ["2026-01-05", "abc", 50.0]},
        {"comfort_boost": ["2026-01-05", 14, float("nan")]},
    ],
)
def test_commit_skips_an_unusable_time_or_temperature(tmp_path, caplog, override):
    model = ThermalPhysicsModel(tmp_path, {"dhw_tank_volume_l": 200, "dhw_power_w": 4000})
    with caplog.at_level("WARNING", logger="energy_forecast"):
        model.commit_dhw_schedule({"legionella": ["2026-01-04", 13]})
        model.commit_dhw_schedule(override)
    assert model._schedule["committed_override"] == {"legionella": ["2026-01-04", 13]}
    assert len(model._schedule["override_history"]) == 1
    assert "skipping" in caplog.text


def test_history_check_passes_a_non_numeric_target_through():
    entry = {
        "kind": "legionella",
        "date": "2026-01-05",
        "hour": 14,
        "target_c": "x",
        "committed_at": "2026-01-05T08:00:00+00:00",
    }
    hours = pd.date_range("2026-01-05 10:00", periods=10, freq="1h")
    tank = pd.DataFrame({"timestamp": hours, "buffer_temp": [45.0] * 4 + [60.0] * 6})
    assert verify_override_history([entry], tank).entries == [entry]
