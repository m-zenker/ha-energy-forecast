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
        self._histories_pending = self._retrain_first = False
        self._heating_thresholds = default_thresholds()
        self._ev_threshold, self._ev_charger_kw, self._anomaly_sigma_threshold = 7.0, 9.0, 3.0
        self._forecast_available = self._forecast_timer = self._last_publish = None
        self.sent: list[dict] = []  # MQTT messages in order
        self.states: dict[str, str] = {}
        self.timers: dict[int, tuple] = {}
        self.existing: set[str] = set()
        self._mqtt_last: dict = {}
        self._mqtt_resent_at = self._mqtt_resend_timer = None
        self.subscribed: list[str] = []
        self.broker_answer: object = (0, 1)  # accepted; None while the broker is away

    def __getattr__(self, name):
        try:
            return EnergyForecast.__dict__[name].__get__(self)
        except KeyError:
            raise AttributeError(name) from None

    def call_service(self, service, **kwargs):
        if service == "mqtt/subscribe":
            self.subscribed.append(kwargs["topic"])
            return
        assert service == "mqtt/publish"
        self.sent.append(kwargs)
        return self.broker_answer

    def set_state(self, entity, state, **kwargs):
        self.existing.add(entity)
        self.states[entity] = state

    def entity_exists(self, entity):
        return entity in self.existing

    def run_in(self, callback, delay, **kwargs):
        self.timers[len(self.timers) + 1] = (callback, delay)
        return len(self.timers)

    def cancel_timer(self, handle):
        self.timers.pop(handle, None)

    def _check_units(self):
        return True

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


class PahoAnswer:
    """The MQTT library answers with an object like this, which is not a tuple."""

    def __init__(self, *values):
        self.values = values

    def __getitem__(self, index):
        return self.values[index]


@pytest.mark.parametrize(
    "answer, again", [(PahoAnswer(0, 1), False), (None, True), (PahoAnswer(4, 1), True), ("ERR", True), ({}, True)]
)
def test_retained_forecasts_are_cleared_until_it_worked_once(tmp_path, clock, answer, again):
    """An empty message makes the hourly sensor unknown, so a normal start must not send one."""
    first = App(tmp_path)
    first.broker_answer = answer
    first._restore_forecast_state()
    second = App(tmp_path)
    second._restore_forecast_state()
    assert any(m["payload"] == "" for m in second.sent) is again


def test_old_forecast_is_unavailable_before_its_state_is_cleared(tmp_path, clock):
    """Home Assistant may take any message as a sign of life."""
    app = App(tmp_path)
    app._restore_forecast_state()
    assert (app.sent[0]["topic"], app.sent[0]["payload"]) == (FORECAST_TOPIC, "offline")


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


# ── Home Assistant or the broker restarts ────────────────────────────────────

STATUS_ONLINE = {"topic": "homeassistant/status", "payload": "online", "wildcard": None}
RECONNECTED = {"state": "Connected", "topic": None, "wildcard": None}
TODAY_TOPIC = "homeassistant/energy_forecast/sensor/energy_forecast_today/state"


@pytest.fixture
def running(tmp_path, clock):
    """An MQTT app after its start and one update; the messages so far are forgotten."""
    app = App(tmp_path)
    app._restore_forecast_state()
    app._mqtt_publish_all_discovery()
    app._mqtt_publish_availability("online")
    app._publish(_data(bands=True))
    app._forecast_published()
    for callback, _ in _resend_timers(app):  # the repeat after the first discovery of the bands
        callback({})
    app.timers = {k: t for k, t in app.timers.items() if t[1] > 60}
    app._mqtt_resent_at = None  # long ago
    app.sent.clear()
    return app


def _resend_timers(app) -> list:
    return [t for t in app.timers.values() if t[1] <= 60]


@pytest.mark.parametrize("event", [STATUS_ONLINE, RECONNECTED], ids=["status", "reconnect"])
def test_restart_sends_everything_again(running, event):
    """test_status_online_sends_discovery and test_broker_reconnect_sends_discovery of the plan."""
    running._mqtt_event_cb("MQTT_MESSAGE", event, {})
    assert set(FORECAST_ENTITIES) - {u for u in FORECAST_ENTITIES if "scenario" in u} <= set(_discovery(running))
    assert "energy_forecast_mae_7d" in _discovery(running)
    assert running.last(APP_TOPIC) == ["online"]
    assert running.last(FORECAST_TOPIC) == ["online"]
    assert running.last(TODAY_TOPIC) == ["5.0"]
    assert running.last("homeassistant/energy_forecast/sensor/energy_forecast_mae_7d/state")
    assert running.last("homeassistant/energy_forecast/binary_sensor/energy_forecast_unusual_consumption/state")
    retained = {m["topic"]: m["retain"] for m in running.sent}
    assert retained[TODAY_TOPIC] is False and retained[APP_TOPIC] is True


@pytest.mark.parametrize(
    "event",
    [
        {**STATUS_ONLINE, "payload": "offline"},
        {**STATUS_ONLINE, "topic": "homeassistant/other"},
        {**RECONNECTED, "state": "Disconnected"},
        {},
        None,
    ],
)
def test_other_events_send_nothing(running, event):
    running._mqtt_event_cb("MQTT_MESSAGE", event, {})
    assert running.sent == []


def test_second_event_is_delayed_not_dropped(running, clock):
    running._mqtt_event_cb("MQTT_MESSAGE", RECONNECTED, {})
    running.sent.clear()
    for _ in range(3):
        clock.now += timedelta(seconds=10)
        running._mqtt_event_cb("MQTT_MESSAGE", STATUS_ONLINE, {})
    assert running.sent == []
    ((callback, delay),) = _resend_timers(running)
    assert delay == 50
    clock.now += timedelta(seconds=40)
    callback({})
    assert running.last(TODAY_TOPIC) == ["5.0"]
    running.sent.clear()
    clock.now += timedelta(seconds=61)
    running._mqtt_event_cb("MQTT_MESSAGE", STATUS_ONLINE, {})
    assert running.sent


def test_expired_forecast_is_not_resent(running):
    running._set_forecast_available(False)
    running.sent.clear()
    running._mqtt_event_cb("MQTT_MESSAGE", RECONNECTED, {})
    assert running.last(FORECAST_TOPIC) == ["offline"]
    assert running.last(TODAY_TOPIC) == []
    assert running.last("homeassistant/energy_forecast/sensor/energy_forecast_mae_7d/state")


def test_cleared_topics_are_not_resent(running):
    """The empty messages of the start would remove the values that are sent now."""
    running._mqtt_event_cb("MQTT_MESSAGE", RECONNECTED, {})
    assert all(m["payload"] != "" for m in running.sent)


def test_reconnect_subscribes_again(running):
    """The plugin forgets a subscription that was made while the broker was down."""
    running._mqtt_event_cb("MQTT_MESSAGE", RECONNECTED, {})
    assert running.subscribed == ["homeassistant/status"]


def test_failed_message_is_sent_with_the_next_repeat(running):
    real, failing = running.call_service, True

    def call_service(service, **kwargs):
        if failing and kwargs.get("topic") == TODAY_TOPIC:
            raise RuntimeError("not connected")
        real(service, **kwargs)

    running.call_service = call_service
    running._mqtt_set_sensor("energy_forecast_today", 7.0)
    failing = False
    running._mqtt_event_cb("MQTT_MESSAGE", RECONNECTED, {})
    assert running.last(TODAY_TOPIC) == ["7.0"]


def test_initialize_listens_for_restarts():
    from tests.test_energy_forecast_physics_config import _make_app

    app = _make_app({"mqtt_discovery": True, "mqtt_discovery_prefix": "ha"})
    app.initialize()
    calls = [c.kwargs for c in app.listen_event.call_args_list if c.args == (app._mqtt_event_cb, "MQTT_MESSAGE")]
    assert calls == [{"topic": "ha/status", "namespace": "mqtt"}, {"topic": None, "namespace": "mqtt"}]
    app._mqtt_subscribe_status.assert_called_once_with()


# ── First values of new entities, unusual consumption ────────────────────────


def _scenario(app) -> None:
    import pandas as pd

    hours = pd.date_range(pd.Timestamp.now(tz=app._timezone).tz_localize(None).normalize(), periods=48, freq="1h")
    app._publish_scenario_forecast(pd.DataFrame({"timestamp": hours, "predicted_kwh": 1.0, "delta_kwh": 0.0}))


@pytest.mark.parametrize("kind", ["scenario", "bands"])
def test_first_values_of_new_entities_are_sent_again(tmp_path, clock, kind):
    """Home Assistant listens to a new entity only a moment after its discovery, and these values are not retained."""
    app = App(tmp_path)
    app._set_forecast_available(True)
    publish = (lambda: _scenario(app)) if kind == "scenario" else (lambda: app._publish(_data(bands=True)))
    name = "energy_forecast_scenario_today" if kind == "scenario" else "energy_forecast_today_low"
    publish()
    (timer,) = _resend_timers(app)
    app.sent.clear()
    timer[0]({})
    assert [m for m in app.sent if m["topic"].endswith(f"/{name}/state")]
    app.timers.clear()
    publish()
    assert not _resend_timers(app)  # only after the discovery


@pytest.mark.parametrize("mqtt", [True, False])
def test_unusual_consumption_ends_with_the_forecast(tmp_path, clock, mqtt):
    app, name = App(tmp_path, mqtt=mqtt), "binary_sensor.energy_forecast_unusual_consumption"
    app._publish({**_data(bands=False), "is_anomaly": True})
    app._set_forecast_available(False)
    if mqtt:
        assert [m["payload"] for m in app.sent if "/binary_sensor/" in m["topic"] and m["topic"].endswith("/state")][
            -1
        ] == "OFF"
    else:
        assert app.states[name] == "off"
