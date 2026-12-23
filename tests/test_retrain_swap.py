"""A retrain works on a copy: the app switches to the new model only when it is complete (p02)."""

from __future__ import annotations

import pickle
import shutil
import threading

import pandas as pd
import pytest
from energy_forecast import ha_data, weather
from energy_forecast import model as model_mod
from energy_forecast.energy_forecast import EnergyForecast
from energy_forecast.heating_season import default_thresholds
from energy_forecast.model import EnergyForecastModel
from energy_forecast.physics import ThermalPhysicsModel

from tests.test_energy_forecast import _FakeRetrain
from tests.test_local_review_corrections import _frames

COMMIT = {"legionella": ["2026-12-24", 13]}


class App(_FakeRetrain):
    """The real callbacks and the real _retrain() on a real model; only the fetches are replaced."""

    def __init__(self, folder):
        super().__init__(folder / "energy_history.csv")
        self._ml_model = EnergyForecastModel(folder / "models")
        self._physics_model = ThermalPhysicsModel(folder / "models", {})
        self._heating_thresholds = default_thresholds()
        self._weight_halflife = 0
        self._lock = threading.Lock()
        self._last_adaptive_retrain = pd.Timestamp("2026-01-01")
        self.updates: list[object] = []

    def __getattr__(self, name):
        try:
            return EnergyForecast.__dict__[name].__get__(self)
        except KeyError:
            raise AttributeError(name) from None

    def _update_sensors(self, **kwargs):
        self.updates.append(self._ml_model)

    def _report_model_health(self):
        pass

    _report_damaged_files = _report_model_health


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    folder = tmp_path_factory.mktemp("trained") / "models"
    energy, weather_df = _frames()
    EnergyForecastModel(folder).train(
        energy, weather_df, None, weight_halflife_days=0, physics_model=ThermalPhysicsModel(folder, {})
    )
    return folder


@pytest.fixture
def app(trained, tmp_path, monkeypatch):
    shutil.copytree(trained, tmp_path / "models")
    energy, weather_df = _frames()
    empty = pd.DataFrame()
    monkeypatch.setattr(ha_data, "fetch_energy_history", lambda *a, **k: energy.copy())
    monkeypatch.setattr(ha_data, "split_ev_charging", lambda df, *a, **k: (df, empty))
    monkeypatch.setattr(ha_data, "fetch_energy_history_15m", lambda *a, **k: None)
    monkeypatch.setattr(weather, "fetch_historical_weather", lambda *a, **k: weather_df.copy())
    monkeypatch.setattr(weather, "fetch_open_meteo", lambda *a, **k: weather_df.head(0))
    app = App(tmp_path)
    app._physics_model._calib["calibrated_at"] = None  # so that the retrain calibrates
    return app


def _files(folder) -> dict[str, bytes]:
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def _state(app) -> dict[str, bytes]:
    parts = {**app._ml_model.__dict__, **{f"physics.{k}": v for k, v in app._physics_model.__getstate__().items()}}
    return {name: pickle.dumps(value) for name, value in parts.items()}


def _in_training(monkeypatch, action):
    """Run *action* in the middle of the training, after the calibrations."""
    real = model_mod._engineer_features

    def engineer(*args, **kwargs):
        action()
        return real(*args, **kwargs)

    monkeypatch.setattr(model_mod, "_engineer_features", engineer)


def test_successful_retrain_swaps(app):
    old, physics = app._ml_model, app._physics_model
    app._retrain_cb()
    assert app._ml_model is not old
    assert app._ml_model.last_trained > old.last_trained
    assert app.updates == [app._ml_model]
    assert app._physics_model is physics  # services hold on to it
    assert physics._calib["calibrated_at"] is not None
    assert app._last_adaptive_retrain == app._last_trained_local()
    fresh = EnergyForecastModel(app._ml_model._model_dir)
    assert fresh.last_trained == app._ml_model.last_trained and not fresh.load_failures
    assert ThermalPhysicsModel(app._ml_model._model_dir, {})._calib == physics._calib


def test_retrain_cb_with_real_lock_finishes(app):
    worker = threading.Thread(target=app._retrain_cb, daemon=True)
    worker.start()
    worker.join(120)
    assert not worker.is_alive()
    assert not app._lock.locked()


def test_update_during_retrain_uses_old_model(app, monkeypatch):
    old, before, seen = app._ml_model, _state(app), []
    _in_training(monkeypatch, lambda: seen.append((app._ml_model, _state(app))))
    app._retrain_cb()
    assert seen
    for model, state in seen:
        assert model is old
        assert state == before


@pytest.mark.parametrize("failure", ["error", "too few rows"])
def test_failed_retrain_changes_nothing(app, monkeypatch, failure):
    def fail():
        raise RuntimeError("no")

    if failure == "error":
        _in_training(monkeypatch, fail)
    else:
        monkeypatch.setattr(model_mod, "MIN_TRAINING_ROWS", 10**6)
    old, state, files, thresholds = app._ml_model, _state(app), _files(app._cache_path.parent), app._heating_thresholds
    app._retrain_cb()
    assert app._ml_model is old
    assert _state(app) == state
    assert _files(app._cache_path.parent) == files
    assert app._heating_thresholds is thresholds


def test_failed_save_keeps_the_old_model_in_use(app, monkeypatch):
    old = app._ml_model
    monkeypatch.setattr(EnergyForecastModel, "_save", lambda self, *a: (_ for _ in ()).throw(OSError("disk full")))
    app._retrain_cb()
    assert app._ml_model is old
    assert app.updates == []


def test_commit_during_retrain_survives(app, monkeypatch):
    sent = []

    def commit():
        if not sent:
            sent.append(True)
            app._physics_model.commit_dhw_schedule(COMMIT)

    _in_training(monkeypatch, commit)
    app._retrain_cb()
    assert sent
    saved = ThermalPhysicsModel(app._ml_model._model_dir, {}).schedule
    for schedule in (app._physics_model.schedule, saved):
        assert "legionella" in schedule["committed_override"]
        assert len(schedule["override_history"]) == 1


def test_adopt_takes_only_what_was_learned(tmp_path):
    physics = ThermalPhysicsModel(tmp_path, {})
    copy = physics.clone_for_training()
    copy._schedule.update(T_dhw_upper=51.5, legionella_dow=3)
    copy._calib.update(UA_dhw=2.5, calibrated_at="2026-12-23T00:00:00")
    copy._tau_hours = 77.0
    copy.commit_dhw_schedule(COMMIT)
    assert _files(tmp_path) == {}  # a copy writes no files
    physics.adopt_calibration(copy)
    assert (physics._schedule["T_dhw_upper"], physics._schedule["legionella_dow"]) == (51.5, 3)
    assert (physics._calib["UA_dhw"], physics._tau_hours) == (2.5, 77.0)
    assert physics._schedule["committed_override"] is None and physics._schedule["override_history"] == []
    assert ThermalPhysicsModel(tmp_path, {})._schedule["T_dhw_upper"] == 51.5


def test_training_without_calibration_writes_no_physics_files(tmp_path):
    physics = ThermalPhysicsModel(tmp_path, {})
    copy = physics.clone_for_training()
    copy._tau_hours = 12.0
    physics.adopt_calibration(copy)
    assert physics._tau_hours == 12.0
    assert _files(tmp_path) == {}


def test_unreadable_calibration_is_not_overwritten(tmp_path, monkeypatch):
    from energy_forecast import storage

    (tmp_path / "physics_calibration.json").write_text('{"UA_dhw": 9.0}')

    def unreadable(path, *args, **kwargs):
        raise storage.StorageUnreadable("permission denied")

    with monkeypatch.context() as mp:
        mp.setattr(storage, "read_json", unreadable)
        physics = ThermalPhysicsModel(tmp_path, {})
        copy = physics.clone_for_training()
        copy._calib["calibrated_at"] = "2026-12-23T00:00:00"
        physics.adopt_calibration(copy)
    assert (tmp_path / "physics_calibration.json").read_text() == '{"UA_dhw": 9.0}'


def test_clone_shares_no_containers(trained):
    model = EnergyForecastModel(trained)
    copy = model.clone_for_training()
    assert copy.model is model.model
    for name, value in model.__dict__.items():
        if isinstance(value, dict | list | set):
            assert copy.__dict__[name] is not value, name
            assert copy.__dict__[name] == value, name


def test_train_says_whether_there_is_a_new_model(tmp_path, monkeypatch):
    energy, weather_df = _frames()
    m = EnergyForecastModel(tmp_path)
    assert m.train(energy.head(60), weather_df, None) is False
    assert m.train(energy, weather_df, None, weight_halflife_days=0) is True


def test_clone_does_not_save_pending_commits(tmp_path, monkeypatch):
    from energy_forecast import storage

    ThermalPhysicsModel(tmp_path, {}).commit_dhw_schedule({"comfort_boost": ["2026-12-24", 11, 52.0]})
    with monkeypatch.context() as mp:
        mp.setattr(storage, "read_json", lambda *a, **k: (_ for _ in ()).throw(storage.StorageUnreadable("no")))
        physics = ThermalPhysicsModel(tmp_path, {})
        physics.commit_dhw_schedule(COMMIT)
        copy = physics.clone_for_training()
    before = _files(tmp_path)
    assert "legionella" in copy.schedule["committed_override"]
    assert _files(tmp_path) == before
    assert "legionella" in physics.schedule["committed_override"]
    assert _files(tmp_path) != before
