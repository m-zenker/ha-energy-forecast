"""What happens when a retrain cannot be done: the model stays, the app tries again, and HA is told (p02)."""

from __future__ import annotations

import threading
from datetime import timedelta
from types import SimpleNamespace

import pandas as pd
import pytest
from energy_forecast import energy_forecast as ef_mod
from energy_forecast import ha_data, storage, weather
from energy_forecast.energy_forecast import EnergyForecast, RetrainResult

from tests.test_energy_forecast import _empty_weather, _FakeRetrain, _make_energy_df
from tests.test_outage_state import NOW

HOUR = 3600
PROBLEM = "hef_retrain_problem"


class App(_FakeRetrain):
    """The real callbacks; a training gives what `results` says (a RetrainResult or an exception)."""

    def __init__(self, folder, model="model"):
        super().__init__(folder / "energy_history.csv")
        self._lock = threading.Lock()
        self._ml_model.model = model
        self._ml_model.retrain_reasons.return_value = []
        self._ml_model.health_problems.return_value = []
        self._reported_health = self._unconfirmed_health = None
        self._retrain_timer = self._retrain_failed_since = self._retrain_problem = None
        self._retrain_problem_sent: list = []
        self._retrain_success_seen = False
        self._last_adaptive_retrain = pd.Timestamp("2026-01-01")
        self._adaptive_retrain_threshold = 1.5
        self._pred_history: dict = {}
        self.results: list = []
        self.trainings = 0
        self.update_error: Exception | None = None
        self.timers: dict[int, tuple] = {}
        self._handles = 0
        self.notes: list[tuple[str, dict]] = []

    def __getattr__(self, name):
        try:
            return EnergyForecast.__dict__[name].__get__(self)
        except KeyError:
            raise AttributeError(name) from None

    def _update_forecast_state(self, **changes):
        EnergyForecast._update_forecast_state(self, **changes)

    def _retrain(self):
        self.trainings += 1
        result = self.results.pop(0) if self.results else RetrainResult.OK
        if isinstance(result, Exception):
            raise result
        return result, "details"

    def _update_sensors(self, **kwargs):
        if self.update_error:
            raise self.update_error

    def _report_damaged_files(self):
        pass

    def call_service(self, service, **kwargs):
        self.notes.append((service.split("/")[1], kwargs))
        return {"success": True}

    def run_in(self, callback, delay, **kwargs):
        self._handles += 1
        self.timers[self._handles] = (callback, delay)
        return self._handles

    def cancel_timer(self, handle):
        self.timers.pop(handle, None)

    def fire(self):
        """Run the only timer."""
        ((handle, (callback, _)),) = self.timers.items()
        del self.timers[handle]
        callback({})

    @property
    def delays(self) -> list:
        return [delay for _, delay in self.timers.values()]

    def messages(self, kind="create", note=PROBLEM) -> list[str]:
        return [kw.get("message", "") for k, kw in self.notes if k == kind and kw["notification_id"] == note]


@pytest.fixture
def clock(monkeypatch):
    state = SimpleNamespace(now=NOW)
    monkeypatch.setattr(ef_mod, "_utc_now", lambda: state.now)
    return state


@pytest.fixture
def app(tmp_path, clock):
    return App(tmp_path)


# ── The result of a retrain ──────────────────────────────────────────────────


def _hourly_weather(ts) -> pd.DataFrame:
    return pd.DataFrame({"timestamp": ts, "temp_c": 5.0})


@pytest.fixture
def real(tmp_path, monkeypatch):
    """Run the real _retrain() with *energy*, *archive* (a frame or an error), and *recent* weather."""

    def run(energy, archive, recent):
        empty, calls = pd.DataFrame(), []

        def fetch_archive(lat, lon, start, end, **kwargs):
            calls.append((start, end))
            if isinstance(archive, Exception):
                raise archive
            return archive

        monkeypatch.setattr(ha_data, "fetch_energy_history", lambda *a, **k: energy)
        monkeypatch.setattr(ha_data, "split_ev_charging", lambda df, *a, **k: (df, empty))
        monkeypatch.setattr(ha_data, "fetch_boolean_entity_history", lambda *a, **k: empty)
        monkeypatch.setattr(ha_data, "fetch_presence_history", lambda *a, **k: empty)
        monkeypatch.setattr(ha_data, "fetch_energy_history_15m", lambda *a, **k: None)
        monkeypatch.setattr(weather, "fetch_historical_weather", fetch_archive)
        monkeypatch.setattr(weather, "fetch_open_meteo", lambda *a, **k: recent)
        stub = _FakeRetrain(tmp_path / "energy_history.csv")
        return stub, EnergyForecast._retrain(stub), calls

    return run


def _recent_energy(hours: int) -> pd.DataFrame:
    end = pd.Timestamp.now(tz="Europe/Zurich").tz_localize(None).floor("1h")
    return pd.DataFrame({"timestamp": pd.date_range(end=end, periods=hours, freq="1h"), "gross_kwh": 1.0})


@pytest.mark.parametrize("archive", [OSError("archive down"), _empty_weather()], ids=["error", "empty"])
def test_archive_outage_keeps_the_model(real, tmp_path, archive):
    energy = _recent_energy(24 * 60)
    stub, (result, detail), _ = real(energy, archive, _hourly_weather(energy["timestamp"].tail(24 * 7)))
    assert result is RetrainResult.NO_WEATHER
    assert "168 of 1440" in detail
    stub._ml_model.clone_for_training.assert_not_called()
    assert not hasattr(stub, "_cached_energy_df")
    assert not stub._heating_thresholds_path.exists()


@pytest.mark.parametrize("share, result", [(0.89, RetrainResult.NO_WEATHER), (0.91, RetrainResult.OK)])
def test_nine_of_ten_hours_need_a_temperature(real, share, result):
    energy = _recent_energy(1000)
    frame = _hourly_weather(energy["timestamp"])
    frame.loc[int(1000 * share) :, "temp_c"] = None
    assert real(energy, frame, _hourly_weather([]))[1][0] is result


def test_three_days_of_history_trains(real):
    """The archive lags five days: there is nothing to request, and the recent weather covers all of it."""
    energy = _recent_energy(72)
    stub, (result, _), calls = real(energy, OSError("archive down"), _hourly_weather(energy["timestamp"]))
    assert result is RetrainResult.OK
    assert calls == []
    stub._ml_model.train.assert_called_once()


def test_short_history_says_what_is_missing(real):
    stub, (result, detail), _ = real(_make_energy_df(30), _empty_weather(), _empty_weather())
    assert result is RetrainResult.NO_HISTORY
    assert "18 more hours" in detail


def test_training_without_a_new_model_has_failed(real, monkeypatch):
    energy = _recent_energy(72)
    real_init = _FakeRetrain.__init__

    def init(self, *args):
        real_init(self, *args)
        self._ml_model.train.return_value = False

    monkeypatch.setattr(_FakeRetrain, "__init__", init)
    assert real(energy, _empty_weather(), _hourly_weather(energy["timestamp"]))[1][0] is RetrainResult.FAILED


# ── Trying again ─────────────────────────────────────────────────────────────

FAILURES = [RetrainResult.NO_WEATHER, RetrainResult.NO_HISTORY, RetrainResult.FAILED, RuntimeError("x")]


@pytest.mark.parametrize("failure", FAILURES)
@pytest.mark.parametrize("model, delay", [("model", 6 * HOUR), (None, HOUR)])
def test_failed_retrain_is_tried_again(app, failure, model, delay):
    app._ml_model.model = model
    app.results = [failure]
    app._retrain_cb()
    assert app.delays == [delay]
    app.fire()
    assert app.trainings == 2
    assert app.timers == {}


def test_normal_retrain_cancels_the_timer(app):
    app.results = [RetrainResult.FAILED]
    app._retrain_cb()
    app._retrain_cb()
    assert app.timers == {}


def test_second_failure_has_one_timer(app):
    app.results = [RetrainResult.FAILED] * 2
    app._retrain_cb()
    app._retrain_cb()
    assert app.delays == [6 * HOUR]


def test_busy_retry_waits_ten_minutes(app):
    app.results = [RetrainResult.FAILED]
    app._retrain_cb()
    with app._lock:
        app.fire()
    assert app.trainings == 1
    assert app.delays == [600]
    app.fire()
    assert app.trainings == 2


def test_failed_update_after_training_is_no_failed_retrain(app):
    app.update_error = RuntimeError("weather")
    app._retrain_cb()
    assert app.timers == {}
    assert app.messages() == []


def test_failed_early_retrain_is_tried_again(app, monkeypatch):
    monkeypatch.setattr(ef_mod, "_compute_live_mae", lambda *a: (9.0, 48))
    app._ml_model.last_cv_mae = 1.0
    app.results = [RetrainResult.NO_WEATHER]
    app._maybe_adaptive_retrain(None)
    assert app.trainings == 1
    assert app.delays == [6 * HOUR]


def test_restart_after_a_failure_tries_at_once(app, clock):
    app.results = [RetrainResult.FAILED]
    app._retrain_cb()
    fresh = App(app._cache_path.parent)
    fresh._mqtt_discovery = False
    fresh._ml_model.last_trained = pd.Timestamp.now().to_pydatetime()  # recent: a start would skip the retrain
    fresh._mqtt_intervals_discovered = False
    fresh._set_forecast_available = lambda ok: None
    fresh._restore_forecast_state()
    fresh._maybe_startup_retrain()
    assert fresh.trainings == 1


def test_forced_retrain_that_fails_is_tried_again(app):
    app._ml_model.retrain_reasons.return_value = ["q10: broken"]
    app.results = [RetrainResult.FAILED]
    app._maybe_startup_retrain()
    assert app.trainings == 1
    assert app.delays == [6 * HOUR]


# ── Notification ─────────────────────────────────────────────────────────────


def test_without_a_model_the_first_failure_is_reported(app):
    app._ml_model.model = None
    app.results = [RetrainResult.NO_HISTORY]
    app._retrain_cb()
    (message,) = app.messages()
    assert "There is no forecast" in message and "details" in message


def test_with_a_model_the_report_waits_24_hours(app, clock):
    app.results = [RetrainResult.NO_WEATHER] * 5
    app._retrain_cb()
    for hours in (6, 12, 18):
        clock.now = NOW + timedelta(hours=hours)
        app.fire()
        assert app.messages() == [], hours
    clock.now = NOW + timedelta(hours=24)
    app.fire()
    (message,) = app.messages()
    assert "The last model is still used" in message


def test_24_hours_go_on_after_a_restart(app, clock):
    app.results = [RetrainResult.FAILED]
    app._retrain_cb()
    clock.now += timedelta(hours=25)
    fresh = App(app._cache_path.parent)
    fresh._mqtt_discovery = False
    fresh._set_forecast_available = lambda ok: None
    fresh._restore_forecast_state()
    fresh.results = [RetrainResult.FAILED]
    fresh._retrain_cb()
    assert len(fresh.messages()) == 1


def test_report_is_updated_once(app):
    app._ml_model.model = None
    app.results = [
        RetrainResult.NO_HISTORY,
        RetrainResult.NO_HISTORY,
        RetrainResult.NO_WEATHER,
        RetrainResult.FAILED,
    ]
    app._retrain_cb()
    for expected in (1, 2, 2):
        app.fire()
        assert len(app.messages()) == expected


def test_unsent_report_is_sent_with_the_next_failure(app):
    app._ml_model.model = None
    app.results = [RetrainResult.FAILED] * 2
    app.call_service = lambda *a, **k: {"success": False}
    app._retrain_cb()
    del app.call_service
    app.fire()
    assert len(app.messages()) == 1


def test_success_ends_the_problem(app, clock):
    app._ml_model.model = None
    app.results = [RetrainResult.FAILED]
    app._retrain_cb()
    app.fire()
    assert len(app.messages("dismiss")) == 1
    state = storage.read_json(app._forecast_state_path(), {})
    assert state["retrain_failed_since"] is None


def test_first_success_after_a_start_dismisses(app):
    """The notification may be from before the restart."""
    app._retrain_cb()
    app._retrain_cb()
    assert len(app.messages("dismiss")) == 1


def test_no_model_and_unloadable_files_give_one_notification(app):
    app._ml_model.model = None
    app._ml_model.health_problems.return_value = ["model: ValueError: broken"]
    app.results = [RetrainResult.NO_WEATHER]
    app._retrain_cb()
    assert app.messages() == []
    (message,) = app.messages(note="hef_model_health")
    assert "broken" in message and "details" in message


def test_failing_notification_does_not_stop_the_retry(app):
    app._ml_model.model = None
    app.results = [RetrainResult.FAILED]
    app.call_service = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no"))
    app._retrain_cb()
    assert app.delays == [HOUR]


def test_unreadable_meter_is_named(app):
    app._ml_model.model = None
    app.results = [storage.StorageUnreadable("solar_production.csv cannot be read: I/O error")]
    app._retrain_cb()
    assert "solar_production.csv" in app.messages()[0]


# ── Early retrain within an update ───────────────────────────────────────────


@pytest.mark.parametrize("outage", [False, True])
def test_early_retrain_comes_before_the_prediction(tmp_path, monkeypatch, outage):
    """One update predicts once, with the final model; during a weather outage it does not retrain."""
    from tests.test_energy_forecast import TestUpdateSensorsWeatherOutage as Setup

    helper = Setup()
    stub = helper._setup(tmp_path, monkeypatch, _empty_weather() if outage else helper._good_frame())
    events = []
    real = stub._ml_model.predict
    stub._ml_model.predict = lambda *a, **k: events.append("predict") or real(*a, **k)
    stub._maybe_adaptive_retrain = lambda actuals: events.append("retrain")
    EnergyForecast._update_sensors(stub)
    assert events == (["predict"] if outage else ["retrain", "predict"])


def test_prediction_uses_the_heating_rules_of_the_new_model(tmp_path, monkeypatch):
    """An early retrain also learns new heating thresholds."""
    from tests.test_energy_forecast import TestUpdateSensorsWeatherOutage as Setup

    helper = Setup()
    stub = helper._setup(tmp_path, monkeypatch, helper._good_frame())
    stub._heating_thresholds = SimpleNamespace(label_source="meter", version="old")
    stub._heating_season_attr = lambda: None
    stub._maybe_adaptive_retrain = lambda actuals: setattr(stub._heating_thresholds, "version", "new")
    stub._build_heating_active_projection = lambda *a: (stub._heating_thresholds.version, 21.0, 17.0)
    seen = {}
    real = stub._ml_model.predict
    stub._ml_model.predict = lambda *a, **k: seen.update(k) or real(*a, **k)
    EnergyForecast._update_sensors(stub)
    assert seen["heating_active_series"] == "new"


def test_cancel_works_with_every_appdaemon_version():
    """4.2 knows no `silent` argument."""
    source = open(ef_mod.__file__).read()
    assert "cancel_timer(" in source and "silent=" not in source
