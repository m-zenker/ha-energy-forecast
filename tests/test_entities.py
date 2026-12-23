"""Entity ids, state classes and driver shares (01.6, 01.7, 01.9)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from energy_forecast.energy_forecast import BLOCK_SLOTS, ENTITY_IDS, EnergyForecast, _build_shap_narrative

from tests.test_energy_forecast import _FakeMqttSelf
from tests.test_model import _make_trained_model

ROOT = Path(__file__).parents[1]
LONG = "sensor.ha_energy_forecast_energy_forecast_"


@pytest.fixture(scope="module")
def configs() -> dict[str, dict]:
    """Every discovery message of the app by unique id."""
    app = _FakeMqttSelf()
    app._timezone, app._scenario_mqtt_discovered = "UTC", False
    app._mqtt_intervals_discovered = True  # with the bands
    app._mqtt_publish_all_discovery()
    hours = pd.date_range(pd.Timestamp.now(tz="UTC").tz_localize(None).normalize(), periods=48, freq="1h")
    EnergyForecast._publish_scenario_forecast(
        app, pd.DataFrame({"timestamp": hours, "predicted_kwh": 1.0, "delta_kwh": 0.0})
    )
    found = {p["topic"].split("/")[-2]: json.loads(p["payload"]) for p in app._publishes if "/config" in p["topic"]}
    assert all(uid == c["unique_id"] for uid, c in found.items())
    return found


def test_unique_ids_unchanged(configs):
    """Home Assistant finds a registered entity by its unique id, which keeps the entity id and the history."""
    names = ["setup_status", "next_1h", "next_3h", "today", "tomorrow", "hourly", "ev_today", "ev_yesterday"]
    names += ["model_mae", "unusual_consumption", "thermal_pressure_net"]
    names += [f"{n}_{w}" for n in ("mae", "relative_mae", "block_mae", "daily_bias") for w in ("7d", "30d")]
    names += [f"{n}_{side}" for n in ("next_3h", "today", "tomorrow") for side in ("low", "high")]
    names += [f"{d}_{s}{e}" for d in ("today", "tomorrow") for s in BLOCK_SLOTS for e in ("", "_10th_pct", "_90th_pct")]
    names += ["scenario_today", "scenario_tomorrow", "scenario_delta_today"]
    names += [f"scenario_today_{s}" for s in BLOCK_SLOTS]
    assert set(configs) == {f"energy_forecast_{n}" for n in names}
    assert set(ENTITY_IDS) == set(configs)


def test_both_keys_are_sent(configs):
    """default_entity_id from Home Assistant 2025.10 on, object_id for older versions."""
    for uid, config in configs.items():
        assert config["default_entity_id"] == ENTITY_IDS[uid]
        assert config["object_id"] == ENTITY_IDS[uid].split(".")[1]
    assert len(set(ENTITY_IDS.values())) == len(ENTITY_IDS)


def test_ids_match_energy_manager():
    """The suffixes and full ids that ha-energy-manager reads."""
    suffixes = {"next_1h", "next_3h", "today", "tomorrow", "ev_today", "ev_yesterday", "mae_7d", "mae_30d"}
    suffixes |= {"model_mae", "relative_mae_7d", "relative_mae_30d", "setup_status"}
    suffixes |= {f"{n}_{side}" for n in ("next_3h", "today", "tomorrow") for side in ("low_10th_pct", "high_90th_pct")}
    for day in ("today", "tomorrow"):
        for h in range(0, 24, 3):
            suffixes |= {f"{day}_{h:02d}_00_{h + 3:02d}_00{end}" for end in ("", "_p10", "_p90")}
    ids = set(ENTITY_IDS.values())
    assert {LONG + s for s in suffixes} <= ids
    assert {
        "sensor.ha_energy_forecast_hourly",
        "sensor.ha_energy_forecast_thermal_pressure_net",
        "binary_sensor.ha_energy_forecast_unusual_consumption",
    } <= ids


def test_cleanup_never_removes_a_discovery_id():
    app = _FakeMqttSelf()
    EnergyForecast._cleanup_legacy_states(app)
    assert app._removed_entities and not set(app._removed_entities) & set(ENTITY_IDS.values())


@pytest.mark.parametrize("file", ["README.md", *sorted(f"dashboard/{p.name}" for p in ROOT.glob("dashboard/*.yaml"))])
def test_documented_ids_exist(file):
    text = (ROOT / file).read_text()
    used = set(re.findall(r"\b(?:binary_)?sensor\.ha_energy_forecast_[a-z0-9_]*[a-z0-9]\b(?![_*<{…])", text))
    assert used <= set(ENTITY_IDS.values())


def test_state_classes(configs):
    today, yesterday = configs["energy_forecast_ev_today"], configs["energy_forecast_ev_yesterday"]
    assert (today["device_class"], today["state_class"]) == ("energy", "total_increasing")
    assert yesterday["device_class"] == "energy" and "state_class" not in yesterday


@pytest.mark.parametrize("engine", ["LightGBM", "GBR"])
def test_driver_shares(tmp_path, engine):
    model, forecast = _make_trained_model(tmp_path)
    if engine == "GBR":
        model.engine = "GBR"
        model.model = type("Gbr", (), {"feature_importances_": np.arange(len(model.feature_cols))})()
    everything = model.shap_summary(forecast, live_temp=None, n=len(model.feature_cols))
    assert sum(everything.values()) == pytest.approx(1.0, abs=0.01)
    top = model.shap_summary(forecast, live_temp=None, n=2)
    assert list(top.items()) == list(everything.items())[:2]  # a share of all features, not of the shown ones
    assert all(v == round(v, 4) for v in top.values())


def test_no_drivers_without_contributions(tmp_path):
    model, forecast = _make_trained_model(tmp_path)
    model.engine = "GBR"
    model.model = type("Gbr", (), {"feature_importances_": np.zeros(len(model.feature_cols))})()
    assert model.shap_summary(forecast, live_temp=None, n=5) == {}


def test_narrative_shows_shares():
    text = _build_shap_narrative({"temp_c": 0.344, "hour_sin": 0.005, "x": 0.0049})
    assert text == ("Mainly driven by: current outdoor temperature (34 %); time-of-day (sine) (1 %); x (<1 %).")
