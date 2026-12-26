"""A missing pandas or numpy is shown in the setup status instead of stopping the import (01.12)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

APPS = Path(__file__).parents[1] / "apps"

# Runs in its own process: the packages must not have been imported before.
SCRIPT = """
import json, logging, sys, types

for name in sys.argv[2].split(","):
    sys.modules[name] = None  # "import name" raises ImportError
calls = []


class Hass:
    def __init__(self, args):
        self.args, self.logger = args, logging.getLogger("test")

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        if name == "entity_exists":
            return lambda entity: True
        return lambda *a, **k: calls.append([name, [str(x) for x in a], {n: str(v) for n, v in k.items()}])


sys.modules["hassapi"] = types.SimpleNamespace(Hass=Hass)
from energy_forecast.energy_forecast import EnergyForecast

app = EnergyForecast({"energy_sensor": "sensor.a", "latitude": 1, "longitude": 2, "mqtt_discovery": sys.argv[1] == "mqtt"})
app.initialize()
app.terminate()
print(json.dumps(calls))
"""


def _start(mode: str, blocked: str) -> list:
    run = subprocess.run(
        [sys.executable, "-c", SCRIPT, mode, blocked],
        capture_output=True,
        text=True,
        timeout=120,
        env={"PYTHONPATH": str(APPS), "PATH": ""},
    )
    assert run.returncode == 0, run.stderr[-2000:]
    return json.loads(run.stdout.splitlines()[-1])


@pytest.mark.parametrize("blocked", ["pandas", "numpy", "numpy,pandas"])
@pytest.mark.parametrize("mode", ["mqtt", "states"])
def test_missing_pandas_is_reported(mode, blocked):
    calls = _start(mode, blocked)
    names = [c[0] for c in calls]
    assert not [n for n in names if n.startswith("run_") or n == "register_service"]
    if mode == "states":
        states = {c[1][0]: c[2] for c in calls if c[0] == "set_state"}
        status = states["sensor.energy_forecast_setup_status"]
        assert status["state"] == "missing_packages"
        assert all(name in status["attributes"] for name in blocked.split(","))
        for name in ("today", "hourly", "today_06_09", "tomorrow_low", "thermal_pressure_net", "scenario_today"):
            assert states[f"sensor.energy_forecast_{name}"]["state"] == "unavailable"
        return
    sent = [(c[2]["topic"], c[2]["payload"]) for c in calls if c[1] == ["mqtt/publish"]]
    base = "homeassistant/energy_forecast"
    last = dict(sent[:-1])  # without the message at the end of the app
    assert last[f"{base}/sensor/energy_forecast_setup_status/state"] == "missing_packages"
    listed = json.loads(last[f"{base}/sensor/energy_forecast_setup_status/attributes"])["missing_packages"]
    assert set(blocked.split(",")) <= set(listed)
    assert last[f"{base}/availability"] == "online"
    assert last[f"{base}/forecast/availability"] == "offline"
    topics = [topic for topic, _ in sent]  # first the forecast away, then the app there
    assert topics.index(f"{base}/forecast/availability") < topics.index(f"{base}/availability")
    assert "homeassistant/sensor/energy_forecast_setup_status/config" in last
    assert "listen_event" in names  # the messages are sent again when the broker comes back
