"""Old forecasts are never shown as current: availability, expiry and what happens at a start (p02)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from energy_forecast import energy_forecast as ef_mod
from energy_forecast import storage
from energy_forecast.energy_forecast import BAND_ENTITIES, FORECAST_ENTITIES, EnergyForecast
from energy_forecast.heating_season import default_thresholds

NOW = datetime(2026, 12, 23, 12, 0, tzinfo=UTC)
APP_TOPIC = "homeassistant/energy_forecast/availability"
FORECAST_TOPIC = "homeassistant/energy_forecast/forecast/availability"


class App:
    """The attributes these methods need; every method that is not defined here is the real one."""

    def __init__(self, folder, mqtt: bool = True, model: object | None = "model"):
        self._cache_path = folder / "energy_history.csv"
        self._mqtt_discovery, self._mqtt_namespace, self._mqtt_discovery_prefix = mqtt, "mqtt", "homeassistant"
        self._mqtt_intervals_discovered = self._scenario_mqtt_discovered = False
        self._timezone = "Europe/Zurich"
        self._ml_model = SimpleNamespace(
            model=model, last_trained=datetime.min, engine="LightGBM", last_mae=0.1, last_cv_mae=0.1
        )
        self._heating_active_entity = None
        self._heating_thresholds = default_thresholds()
        self._ev_threshold, self._ev_charger_kw, self._anomaly_sigma_threshold = 7.0, 9.0, 3.0
        self._forecast_available = self._forecast_timer = self._last_publish = None
        self.sent: list[dict] = []  # MQTT messages in order
        self.states: dict[str, str] = {}
        self.timers: dict[int, tuple] = {}
        self.existing: set[str] = set()

    def __getattr__(self, name):
        try:
            return EnergyForecast.__dict__[name].__get__(self)
        except KeyError:
            raise AttributeError(name) from None

    def call_service(self, service, **kwargs):
        assert service == "mqtt/publish"
        self.sent.append(kwargs)

    def set_state(self, entity, state, **kwargs):
        self.existing.add(entity)
        self.states[entity] = state

    def entity_exists(self, entity):
        return entity in self.existing

    def run_in(self, callback, delay, **kwargs):
        self.timers[len(self.timers) + 1] = (callback, delay)
        return len(self.timers)

    def cancel_timer(self, handle, silent=False):
        self.timers.pop(handle, None)

    def last(self, topic):
        return [m["payload"] for m in self.sent if m["topic"] == topic][-1:]


@pytest.fixture
def clock(monkeypatch):
    """Set clock.now to move the time."""
    state = SimpleNamespace(now=NOW)
    monkeypatch.setattr(ef_mod, "_utc_now", lambda: state.now)
    return state


@pytest.fixture(params=[True, False], ids=["mqtt", "states"])
def app(request, tmp_path, clock):
    app = App(tmp_path, mqtt=request.param)
    app.existing = {f"sensor.{uid}" for uid in FORECAST_ENTITIES}
    app.states = dict.fromkeys(app.existing, "1.0")
    return app


def _available(app) -> bool:
    if app._mqtt_discovery:
        return app.last(FORECAST_TOPIC) == ["online"]
    states = {app.states[f"sensor.{uid}"] for uid in FORECAST_ENTITIES}
    assert "unavailable" not in states or states == {"unavailable"}  # all or none
    return "unavailable" not in states


def _published(app, hours_ago: float) -> None:
    storage.write_json(
        {"last_publish": (NOW - timedelta(hours=hours_ago)).isoformat()}, app._cache_path.parent / "forecast_state.json"
    )


# ── Start ────────────────────────────────────────────────────────────────────


def test_start_without_model(app):
    _published(app, 1)
    app._ml_model.model = None
    app._restore_forecast_state()
    assert not _available(app)
    assert app.timers == {}


def test_start_with_model_and_recent_forecast(app):
    _published(app, 1)
    app._restore_forecast_state()
    assert _available(app)
    assert [delay for _, delay in app.timers.values()] == [pytest.approx(2 * 3600)]  # the 3 h run on


@pytest.mark.parametrize("hours", [3.0, 50, -5, None])
def test_start_with_model_and_old_forecast(app, hours):
    """Also without a stored time, and with one from the future (the clock was wrong)."""
    if hours is not None:
        _published(app, hours)
    app._restore_forecast_state()
    assert not _available(app)


@pytest.mark.parametrize("content", ["{", "[]", '{"last_publish": 5}', '{"last_publish": "x"}'])
def test_start_with_damaged_state_file(app, content):
    (app._cache_path.parent / "forecast_state.json").write_text(content)
    app._restore_forecast_state()
    assert not _available(app)


def test_start_clears_retained_forecasts(tmp_path, clock):
    app = App(tmp_path)
    app._restore_forecast_state()
    cleared = {m["topic"] for m in app.sent if m["payload"] == "" and m["retain"] is True}
    assert cleared == {f"homeassistant/energy_forecast/sensor/{uid}/state" for uid in FORECAST_ENTITIES}


def test_initialize_restores_state_before_the_app_goes_online():
    """Home Assistant must not see an old forecast between the two messages."""
    from tests.test_energy_forecast_physics_config import _make_app

    app = _make_app({"mqtt_discovery": True})
    app.initialize()
    names = [c[0] for c in app.method_calls]
    assert names.index("_restore_forecast_state") < names.index("_mqtt_publish_all_discovery")
    assert names.index("_mqtt_publish_all_discovery") < names.index("_mqtt_publish_availability")
    app._mqtt_publish_availability.assert_called_once_with("online")


# ── Expiry ───────────────────────────────────────────────────────────────────


def test_success_is_available_again(app, clock):
    app._restore_forecast_state()
    assert not _available(app)
    if not app._mqtt_discovery:
        app.states = dict.fromkeys(app.states, "1.0")  # the update writes the values first
    app._forecast_published()
    assert _available(app)
    fresh = App(app._cache_path.parent, mqtt=app._mqtt_discovery)
    fresh._restore_forecast_state()
    assert fresh._forecast_age_s() == 0


def test_timer_ends_forecast_after_3h(app, clock):
    app._forecast_published()
    ((callback, delay),) = app.timers.values()
    assert delay == 3 * 3600
    clock.now += timedelta(hours=3)
    callback({})
    assert not _available(app)


def test_two_failed_updates_keep_forecast(app, clock):
    app._update_sensors = lambda: (_ for _ in ()).throw(RuntimeError("weather"))
    app._report_model_health = app._report_damaged_files = lambda: None
    app._forecast_published()
    for _ in range(2):
        clock.now += timedelta(hours=1)
        app._update_cb({})
    assert _available(app)
    assert len(app.timers) == 1


def test_each_success_replaces_the_timer(app, clock):
    app._forecast_published()
    clock.now += timedelta(hours=1)
    app._forecast_published()
    assert len(app.timers) == 1


def test_late_timer_of_an_older_update_changes_nothing(app, clock):
    app._forecast_published()
    ((callback, _),) = app.timers.values()
    clock.now += timedelta(hours=1)
    app._forecast_published()
    clock.now += timedelta(hours=2)
    callback({})
    assert _available(app)


def test_lost_model_ends_forecast_at_once(app):
    app._report_model_health = app._report_damaged_files = lambda: None
    app._forecast_published()
    app._ml_model.model = None
    app._update_cb({})
    assert not _available(app)


def test_expiry_creates_no_new_entities(tmp_path, clock):
    app = App(tmp_path, mqtt=False)
    app.set_state("sensor.energy_forecast_today", "1.0")
    app._set_forecast_available(False)
    assert app.states == {"sensor.energy_forecast_today": "unavailable"}


# ── MQTT messages ────────────────────────────────────────────────────────────


def _discovery(app) -> dict[str, dict]:
    return {m["topic"].split("/")[-2]: json.loads(m["payload"]) for m in app.sent if m["topic"].endswith("/config")}


def test_discovery_has_both_topics_and_expiry(tmp_path):
    app = App(tmp_path)
    app._mqtt_publish_all_discovery()
    app._mqtt_publish_band_discovery()
    configs = _discovery(app)
    assert set(BAND_ENTITIES) < set(configs)
    for uid, config in configs.items():
        if uid in FORECAST_ENTITIES:
            assert config["availability"] == [{"topic": APP_TOPIC}, {"topic": FORECAST_TOPIC}], uid
            assert config["availability_mode"] == "all"
            assert config["expire_after"] == 11100
            assert "availability_topic" not in config  # Home Assistant rejects both together
        else:
            assert config["availability_topic"] == APP_TOPIC, uid
            assert "expire_after" not in config
    others = set(configs) - set(FORECAST_ENTITIES)
    assert others and all("ev_" in u or "mae" in u or "bias" in u or "setup" in u or "unusual" in u for u in others)


def test_every_forecast_entity_is_known():
    """One tuple decides; an entity missing here would show old forecasts forever."""
    assert len(FORECAST_ENTITIES) == len(set(FORECAST_ENTITIES)) == 4 + 1 + 16 + 38 + 1 + 11
    assert {"energy_forecast_hourly", "energy_forecast_thermal_pressure_net"} < set(FORECAST_ENTITIES)
    assert {"energy_forecast_scenario_delta_today", "energy_forecast_scenario_today_21_24"} < set(FORECAST_ENTITIES)
    assert {"energy_forecast_tomorrow_21_24_90th_pct", "energy_forecast_next_3h_low"} < set(BAND_ENTITIES)


def test_forecast_states_are_not_retained(tmp_path):
    """Home Assistant restarts expire_after with every retained message it gets after a restart."""
    app = App(tmp_path)
    app._mqtt_set_sensor("energy_forecast_today", 1.0)
    app._mqtt_set_sensor_raw("energy_forecast_hourly", "2026-12-23T12:00:00+00:00")
    app._mqtt_set_sensor("energy_forecast_mae_7d", 0.1)
    app._mqtt_publish_sensor_attributes("energy_forecast_hourly", {})
    app._set_forecast_available(True)
    assert [m["retain"] for m in app.sent] == [False, False, True, True, True]


# ── Bands ────────────────────────────────────────────────────────────────────


def _data(bands: bool) -> dict:
    data = {"today": 5.0, "tomorrow": 6.0, "next_1h": 0.5, "next_3h": 1.0}
    data |= {f"blocks_{day}": dict.fromkeys(ef_mod.BLOCK_SLOTS, 1.0) for day in ("today", "tomorrow")}
    if bands:
        data |= {f"{key}_{side}": 1.0 for key in ("next_3h", "today", "tomorrow") for side in ("low", "high")}
        for day in ("today", "tomorrow"):
            data |= {f"blocks_{day}_{side}": dict.fromkeys(ef_mod.BLOCK_SLOTS, 1.0) for side in ("low", "high")}
    return data


def test_missing_bands_are_unknown(tmp_path, clock):
    app = App(tmp_path)
    app._publish(_data(bands=True))
    app.sent.clear()
    app._publish(_data(bands=False))
    for uid in BAND_ENTITIES:
        assert app.last(f"homeassistant/energy_forecast/sensor/{uid}/state") == ["None"]
    assert app.last("homeassistant/energy_forecast/sensor/energy_forecast_today/state") == ["5.0"]


def test_missing_bands_are_unknown_without_mqtt(tmp_path, clock):
    app = App(tmp_path, mqtt=False)
    app._publish(_data(bands=False))
    assert not {f"sensor.{uid}" for uid in BAND_ENTITIES} & set(app.states)  # never had bands: no new entities
    app._publish(_data(bands=True))
    app._publish(_data(bands=False))
    assert {app.states[f"sensor.{uid}"] for uid in BAND_ENTITIES} == {"unknown"}


def test_bands_are_discovered_at_the_next_start(tmp_path, clock):
    """Otherwise the bands of the last run stay without the new availability until a forecast has bands."""
    app = App(tmp_path)
    app._publish(_data(bands=True))
    fresh = App(tmp_path)
    fresh._restore_forecast_state()
    fresh._mqtt_publish_all_discovery()
    assert set(BAND_ENTITIES) < set(_discovery(fresh))
    assert fresh._mqtt_intervals_discovered


def test_bands_never_seen_are_not_discovered(tmp_path, clock):
    app = App(tmp_path)
    app._restore_forecast_state()
    app._mqtt_publish_all_discovery()
    assert not set(BAND_ENTITIES) & set(_discovery(app))
