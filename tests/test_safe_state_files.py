"""Accuracy history, hot-water schedule, calibration, thresholds and update state survive damaged files."""

from __future__ import annotations

import copy
import json
import pickle
import threading
from unittest.mock import MagicMock

import pandas as pd
import pytest
from energy_forecast import energy_forecast as ef_mod
from energy_forecast import heating_season, physics, storage
from energy_forecast.energy_forecast import EnergyForecast
from energy_forecast.physics import ThermalPhysicsModel


@pytest.fixture(autouse=True)
def _no_old_reports():
    storage.take_damage_reports()
    yield
    storage.take_damage_reports()


@pytest.fixture
def unreadable(monkeypatch):
    """Names of files whose read fails, as with a storage error; remove a name to make it readable again."""
    names: set[str] = set()
    real = storage._read_bytes

    def read(path):
        if path.name in names:
            raise storage.StorageUnreadable(f"{path.name} cannot be read")
        return real(path)

    monkeypatch.setattr(storage, "_read_bytes", read)
    return names


def _copies(path) -> list:
    return sorted(path.parent.glob(f"{path.name}.damaged-*"))


# ── Accuracy history ─────────────────────────────────────────────────────────

HOUR = pd.Timestamp.now(tz="Europe/Zurich").tz_localize(None).floor("1h") - pd.Timedelta(hours=5)
LATER = HOUR + pd.Timedelta(hours=1)


@pytest.fixture
def history(tmp_path, monkeypatch):
    path = tmp_path / "pred_history.json"
    monkeypatch.setattr(ef_mod, "PRED_HISTORY_PATH", path)
    app = MagicMock(spec=EnergyForecast)
    app._timezone = "Europe/Zurich"
    app._pred_history, app._band_history, app._actuals_history = {}, {}, {}
    app._pred_trained = {}
    app._actuals_on_target_basis = True
    app._pred_history_unread = False
    app._load_pred_history = lambda: EnergyForecast._load_pred_history(app)
    return path, app


def _stored(pred, actuals, basis="target") -> str:
    return json.dumps(
        {
            "pred": {ts.isoformat(): v for ts, v in pred.items()},
            "actuals": {ts.isoformat(): v for ts, v in actuals.items()},
            "bands": {},
            "actuals_basis": basis,
        }
    )


def test_damaged_pred_history_keeps_copy(history):
    path, app = history
    path.write_text('{"pred": {"2026-')
    app._load_pred_history()
    app._pred_history[HOUR] = 1.0
    EnergyForecast._save_pred_history(app)
    assert [p.read_text() for p in _copies(path)] == ['{"pred": {"2026-']
    assert json.loads(path.read_text())["pred"] == {HOUR.isoformat(): 1.0}


def test_one_bad_entry_keeps_the_others(history):
    path, app = history
    data = json.loads(_stored({HOUR: 1.0, LATER: 2.0}, {HOUR: 3.0}))
    data["pred"] = {HOUR.isoformat(): 1.0, "nonsense": 5.0, LATER.isoformat(): 2.0}
    data["bands"] = {HOUR.isoformat(): [0.5], LATER.isoformat(): [0.5, 2.5]}
    path.write_text(json.dumps(data))
    app._load_pred_history()
    assert app._pred_history == {HOUR: 1.0, LATER: 2.0}
    assert app._actuals_history == {HOUR: 3.0}
    assert app._band_history == {LATER: (0.5, 2.5)}
    assert len(_copies(path)) == 1


def test_unreadable_pred_history_is_merged_later(history, unreadable):
    path, app = history
    before = _stored({HOUR: 1.0, LATER: 2.0}, {HOUR: 3.0})
    path.write_text(before)
    unreadable.add(path.name)
    app._load_pred_history()
    app._pred_history[LATER] = 9.0
    EnergyForecast._save_pred_history(app)
    assert path.read_text() == before  # not overwritten while it cannot be read
    unreadable.clear()
    EnergyForecast._save_pred_history(app)
    saved = json.loads(path.read_text())
    assert saved["pred"] == {HOUR.isoformat(): 1.0, LATER.isoformat(): 9.0}  # memory wins
    assert saved["actuals"] == {HOUR.isoformat(): 3.0}


def test_late_merge_does_not_mix_two_kinds_of_actuals(history, unreadable):
    """Gross and target-corrected actuals cannot share one history; the ones in memory are current."""
    path, app = history
    path.write_text(_stored({HOUR: 1.0}, {HOUR: 30.0}, basis="gross"))
    unreadable.add(path.name)
    app._load_pred_history()
    app._actuals_history[LATER] = 2.0
    unreadable.clear()
    EnergyForecast._save_pred_history(app)
    saved = json.loads(path.read_text())
    assert saved["actuals"] == {LATER.isoformat(): 2.0}
    assert saved["actuals_basis"] == "target"
    assert saved["pred"] == {HOUR.isoformat(): 1.0}


# ── Hot-water schedule and calibration ───────────────────────────────────────


def _schedule_file(tmp_path):
    return tmp_path / "physics_schedule.json"


def test_damaged_schedule_keeps_copy(tmp_path):
    path = _schedule_file(tmp_path)
    path.write_text('{"committed_override": {"legio')
    model = ThermalPhysicsModel(tmp_path, {})
    model.commit_dhw_schedule({"legionella": ["2027-01-10", 13]})
    assert [p.read_text() for p in _copies(path)] == ['{"committed_override": {"legio']
    assert json.loads(path.read_text())["committed_override"] == {"legionella": ["2027-01-10", 13]}


def test_commit_while_unreadable_is_saved_later(tmp_path, unreadable):
    ThermalPhysicsModel(tmp_path, {}).commit_dhw_schedule({"legionella": ["2027-01-03", 12]})
    path = _schedule_file(tmp_path)
    before = path.read_text()
    unreadable.add(path.name)
    model = ThermalPhysicsModel(tmp_path, {})
    model.commit_dhw_schedule({"comfort_boost": ["2027-01-04", 11, 52.0]})
    model.commit_dhw_schedule({"legionella": None})
    assert path.read_text() == before
    assert model.schedule["committed_override"] == {"comfort_boost": ["2027-01-04", 11, 52.0]}
    unreadable.clear()
    model.commit_dhw_schedule({"legionella": ["2027-01-10", 13]})
    saved = json.loads(path.read_text())
    assert saved["committed_override"] == {
        "comfort_boost": ["2027-01-04", 11, 52.0],
        "legionella": ["2027-01-10", 13],
    }
    history = {(e["kind"], e["date"]): e for e in saved["override_history"]}
    assert set(history) == {
        ("legionella", "2027-01-03"),
        ("comfort_boost", "2027-01-04"),
        ("legionella", "2027-01-10"),
    }
    assert history["legionella", "2027-01-03"]["cancelled_at"] is not None
    assert history["comfort_boost", "2027-01-04"]["cancelled_at"] is None


def test_saved_schedule_returns_without_a_commit(tmp_path, unreadable):
    """The next commit can be a week away; the planned run must count before that."""
    ThermalPhysicsModel(tmp_path, {}).commit_dhw_schedule({"legionella": ["2027-01-03", 12]})
    unreadable.add("physics_schedule.json")
    model = ThermalPhysicsModel(tmp_path, {})
    assert model.schedule["committed_override"] is None
    unreadable.clear()
    assert model.schedule["committed_override"] == {"legionella": ["2027-01-03", 12]}


def _calibrate(model):
    empty = pd.DataFrame(columns=["timestamp", "gross_kwh"])
    model.calibrate(empty, pd.DataFrame(), None, pd.Timestamp("2027-01-01"))


def test_unreadable_calibration_is_not_replaced_by_defaults(tmp_path, unreadable, monkeypatch):
    for name in ("_calibrate_base_load", "_calibrate_dhw_daily", "_calibrate_ua_dhw"):
        monkeypatch.setattr(ThermalPhysicsModel, name, lambda *args, **kwargs: None)
    path = tmp_path / "physics_calibration.json"
    path.write_text(json.dumps({"Q_base_el": 0.123}))
    unreadable.add(path.name)
    model = ThermalPhysicsModel(tmp_path, {})
    _calibrate(model)
    assert json.loads(path.read_text()) == {"Q_base_el": 0.123}
    unreadable.clear()
    _calibrate(model)
    assert json.loads(path.read_text())["Q_base_el"] == 0.123


def test_two_commits_at_once_keep_both(tmp_path, monkeypatch):
    model = ThermalPhysicsModel(tmp_path, {})
    first_writes, second_done = threading.Event(), threading.Event()
    real = storage.write_json

    def slow(data, path, indent=None):
        text = copy.deepcopy(data)
        if not first_writes.is_set():
            first_writes.set()
            second_done.wait(0.5)  # an unprotected second commit finishes here and is then overwritten
        real(text, path, indent=indent)

    monkeypatch.setattr(storage, "write_json", slow)

    def second():
        first_writes.wait(5)
        model.commit_dhw_schedule({"comfort_boost": ["2027-01-04", 11, 52.0]})
        second_done.set()

    thread = threading.Thread(target=second)
    thread.start()
    model.commit_dhw_schedule({"legionella": ["2027-01-03", 12]})
    thread.join(5)
    assert first_writes.is_set()
    saved = json.loads(_schedule_file(tmp_path).read_text())
    assert set(saved["committed_override"]) == {"legionella", "comfort_boost"}


def test_physics_model_deepcopy_and_pickle(tmp_path):
    model = ThermalPhysicsModel(tmp_path, {})
    model.commit_dhw_schedule({"legionella": ["2027-01-03", 12]})
    for clone in (copy.deepcopy(model), pickle.loads(pickle.dumps(model))):
        assert clone.schedule == model.schedule
        clone.schedule["T_dhw_upper"] = -1.0
        assert model.schedule["T_dhw_upper"] != -1.0
        clone.commit_dhw_schedule({"legionella": None})
        assert clone.schedule["committed_override"] is None
    assert model.schedule["committed_override"] == {"legionella": ["2027-01-03", 12]}


def test_old_pickle_without_lock_commits(tmp_path):
    model = ThermalPhysicsModel(tmp_path, {})
    old = ThermalPhysicsModel.__new__(ThermalPhysicsModel)
    known = ("_model_dir", "_calibration_path", "_schedule_path", "_config", "_calib", "_schedule", "_tau_hours")
    state = {key: model.__dict__[key] for key in known}
    if hasattr(old, "__setstate__"):
        old.__setstate__(state)
    else:
        old.__dict__.update(state)
    old.commit_dhw_schedule({"legionella": ["2027-01-03", 12]})
    assert old._schedule_lock is not None
    assert json.loads(_schedule_file(tmp_path).read_text())["committed_override"] == {"legionella": ["2027-01-03", 12]}


# ── Thresholds and update state ──────────────────────────────────────────────


def test_damaged_thresholds_keep_copy(tmp_path):
    path = tmp_path / "heating_thresholds.json"
    path.write_text('{"temp_on')
    assert heating_season.load_thresholds(path) is None
    assert len(_copies(path)) == 1


def test_interrupted_threshold_save_keeps_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / "heating_thresholds.json"
    heating_season.save_thresholds(heating_season.default_thresholds(), path)
    before = path.read_text()

    def full(*args, **kwargs):
        raise OSError("No space left on device")

    monkeypatch.setattr(storage.os, "replace", full)
    heating_season.save_thresholds(heating_season.default_thresholds(), path)
    assert path.read_text() == before
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


def test_damaged_update_state_keeps_copy(tmp_path):
    app = MagicMock(spec=EnergyForecast)
    path = tmp_path / "update_check_state.json"
    app._update_check_state_path.return_value = path
    path.write_text("[1, 2]")
    assert EnergyForecast._load_update_check_state(app) == {}
    assert len(_copies(path)) == 1


def test_physics_has_no_writer_of_its_own():
    assert not hasattr(physics, "_atomic_write_json")


@pytest.mark.parametrize("name", ["capture", "clustering", "ha_data", "heating_season", "model", "physics", "storage"])
def test_messages_of_every_module_reach_the_log_of_the_app(name):
    import importlib

    from tests.test_energy_forecast_physics_config import _make_app

    app = _make_app({})
    app.initialize()
    assert importlib.import_module(f"energy_forecast.{name}")._LOGGER is app.logger


# ── Notification ─────────────────────────────────────────────────────────────


def _notifying_app(results):
    """App stand-in; *results* are the answers of AppDaemon, the last one is repeated."""
    app, calls = MagicMock(), []
    app._damaged_files, app._damage_sends_left = [], 0

    def call_service(service, **kwargs):
        calls.append(kwargs)
        return results[min(len(calls), len(results)) - 1]

    app.call_service = call_service
    return app, calls


def _damage(path, text="{"):
    path.write_text(text)
    storage.read_json(path, {})


def test_one_notification_for_several_files(tmp_path):
    app, calls = _notifying_app([{"success": True}])
    _damage(tmp_path / "pred_history.json")
    _damage(tmp_path / "physics_schedule.json")
    for _ in range(3):
        EnergyForecast._report_damaged_files(app)
    assert len(calls) == 1
    assert calls[0]["notification_id"] == "hef_damaged_files"
    for name in ("pred_history.json", "physics_schedule.json"):
        assert f"{name} (copy: {name}.damaged-" in calls[0]["message"]


def test_no_notification_without_damage():
    app, calls = _notifying_app([{"success": True}])
    EnergyForecast._report_damaged_files(app)
    assert calls == []


def test_second_damage_names_both_files(tmp_path):
    """The notification has a fixed id, so the new one replaces the old one."""
    app, calls = _notifying_app([{"success": True}])
    for name in ("one.json", "two.json"):
        _damage(tmp_path / name)
        EnergyForecast._report_damaged_files(app)
    assert len(calls) == 2
    assert "one.json" in calls[1]["message"] and "two.json" in calls[1]["message"]


@pytest.mark.parametrize(
    "results, expected",
    [([{"success": False}, {"success": False}, {"success": True}], 3), ([None], 2)],
)
def test_unsent_notification_is_repeated(tmp_path, results, expected):
    app, calls = _notifying_app(results)
    _damage(tmp_path / "one.json")
    for _ in range(6):
        EnergyForecast._report_damaged_files(app)
    assert len(calls) == expected


def test_failing_service_call_does_not_stop_the_update(tmp_path):
    app, _ = _notifying_app([None])
    app.call_service = MagicMock(side_effect=RuntimeError("not connected"))
    _damage(tmp_path / "one.json")
    EnergyForecast._report_damaged_files(app)
    assert app._damage_sends_left == 2


@pytest.mark.parametrize("callback", ["_update_cb", "_try_retrain", "_rollback_model_cb"])
@pytest.mark.parametrize("model", [None, object()])
def test_every_callback_reports_damage(callback, model):
    app = MagicMock()
    app._ml_model.model = model
    app._retrain_first = False
    getattr(EnergyForecast, callback)(app)
    app._report_damaged_files.assert_called_once_with()


def _app_restart(folder):
    return ThermalPhysicsModel(folder, {}).schedule["committed_override"]


@pytest.mark.parametrize("first_save_fails", [False, True])
def test_pending_commit_is_saved_as_soon_as_the_file_is_readable(tmp_path, unreadable, monkeypatch, first_save_fails):
    """Reading the schedule is enough: a restart may come before the next commit."""
    ThermalPhysicsModel(tmp_path, {}).commit_dhw_schedule({"comfort_boost": ["2026-12-24", 11, 52.0]})
    unreadable.add("physics_schedule.json")
    physics = ThermalPhysicsModel(tmp_path, {})
    physics.commit_dhw_schedule({"legionella": ["2026-12-24", 13]})
    unreadable.clear()
    if first_save_fails:
        with monkeypatch.context() as mp:
            mp.setattr(storage, "write_json", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
            assert set(physics.schedule["committed_override"]) == {"comfort_boost", "legionella"}
        assert set(_app_restart(tmp_path)) == {"comfort_boost"}
    for _ in range(2):
        assert set(physics.schedule["committed_override"]) == {"comfort_boost", "legionella"}
    assert set(_app_restart(tmp_path)) == {"comfort_boost", "legionella"}
    assert len(physics.schedule["override_history"]) == 2
