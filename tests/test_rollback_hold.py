"""A rollback holds for a day, and an early retrain looks only at forecasts of the current model (p02)."""

from __future__ import annotations

from datetime import timedelta

import pandas as pd
import pytest
from energy_forecast import energy_forecast as ef_mod
from energy_forecast import storage
from energy_forecast.energy_forecast import EnergyForecast, RetrainResult

from tests.test_retrain_outage import App, clock  # noqa: F401  (fixture)

TRAINED = pd.Timestamp("2026-12-20 03:00").to_pydatetime()


def _app(folder) -> App:
    app = App(folder)
    app._mqtt_discovery = False
    app._mqtt_intervals_discovered = False
    app._set_forecast_available = lambda ok: None
    app._ml_model.last_trained = TRAINED
    app._ml_model.last_cv_mae = 1.0
    app._ml_model.rollback_model.return_value = True
    app._pred_trained = {}
    return app


@pytest.fixture
def app(tmp_path, clock):  # noqa: F811
    return _app(tmp_path)


def _bad_forecasts(app, n=48, trained=TRAINED) -> pd.DataFrame:
    """Store forecasts that miss by 9 kWh, and return the actuals."""
    hours = pd.date_range("2026-12-21", periods=n, freq="1h")
    app._pred_history = dict.fromkeys(hours, 10.0)
    app._pred_trained = dict.fromkeys(hours, str(trained)) if trained else {}
    return pd.DataFrame({"timestamp": hours, "gross_kwh": 1.0})


@pytest.mark.parametrize("hours, trainings", [(0, 0), (23.9, 0), (24.1, 1)])
def test_no_early_retrain_after_rollback(app, clock, hours, trainings):  # noqa: F811
    actuals = _bad_forecasts(app)
    app._rollback_model_cb()
    clock.now += timedelta(hours=hours)
    app._maybe_adaptive_retrain(actuals)
    assert app.trainings == trainings


def test_the_update_of_the_rollback_does_not_retrain(app):
    actuals = _bad_forecasts(app)
    app._update_sensors = lambda **k: app._maybe_adaptive_retrain(actuals)
    app._rollback_model_cb()
    assert app.trainings == 0


@pytest.mark.parametrize("hours, trainings", [(1, 0), (25, 1)])
def test_restart_after_rollback_keeps_model(app, clock, hours, trainings):  # noqa: F811
    app._rollback_model_cb()
    clock.now += timedelta(hours=hours)
    fresh = _app(app._cache_path.parent)
    fresh._restore_forecast_state()
    fresh._maybe_startup_retrain()
    assert fresh.trainings == trainings


def test_failed_rollback_holds_nothing(app):
    app._ml_model.rollback_model.return_value = False
    actuals = _bad_forecasts(app)
    app._rollback_model_cb()
    app._maybe_adaptive_retrain(actuals)
    assert app.trainings == 1


def test_weekly_manual_and_forced_retrains_still_run(app):
    app._rollback_model_cb()
    app._retrain_cb()
    assert app.trainings == 1
    app._rollback_model_cb()
    app._ml_model.retrain_reasons.return_value = ["q10: broken"]
    app._maybe_startup_retrain()
    assert app.trainings == 2


def test_rollback_cancels_a_planned_retry(app):
    app.results = [RetrainResult.FAILED]
    app._retrain_cb()
    assert app.timers
    app._rollback_model_cb()
    assert app.timers == {}
    fresh = _app(app._cache_path.parent)
    fresh._restore_forecast_state()
    fresh._maybe_startup_retrain()
    assert fresh.trainings == 0


@pytest.mark.parametrize("of_current, trainings", [(23, 0), (24, 1)])
def test_only_current_model_is_scored(app, of_current, trainings):
    actuals = _bad_forecasts(app, trained="2026-12-01 03:00:00")
    for ts in list(app._pred_trained)[:of_current]:
        app._pred_trained[ts] = str(TRAINED)
    app._maybe_adaptive_retrain(actuals)
    assert app.trainings == trainings


def test_unmarked_entries_are_ignored(app):
    """Forecasts stored by an older version."""
    app._maybe_adaptive_retrain(_bad_forecasts(app, trained=None))
    assert app.trainings == 0


def test_marks_are_saved_and_pred_keeps_its_format(tmp_path, monkeypatch):
    path = tmp_path / "pred_history.json"
    monkeypatch.setattr(ef_mod, "PRED_HISTORY_PATH", path)

    def history():
        app = _app(tmp_path)
        app._actuals_history, app._band_history, app._pred_history = {}, {}, {}
        app._actuals_on_target_basis = True
        app._pred_history_unread = False
        return app

    hour = pd.Timestamp.now(tz="Europe/Zurich").tz_localize(None).floor("1h")
    app = history()
    app._pred_history = {hour: 1.5, hour - pd.Timedelta(hours=1): 2.0}
    app._pred_trained = {hour: str(TRAINED), hour - pd.Timedelta(days=40): "gone"}
    app._save_pred_history()
    saved = storage.read_json(path, {})
    assert saved["pred"][hour.isoformat()] == 1.5
    assert saved["trained"] == {hour.isoformat(): str(TRAINED)}  # only for stored forecasts
    fresh = history()
    EnergyForecast._load_pred_history(fresh)
    assert fresh._pred_trained == {hour: str(TRAINED)}


def test_update_marks_new_forecasts_with_their_model(tmp_path, monkeypatch):
    from tests.test_energy_forecast import TestUpdateSensorsWeatherOutage as Setup

    helper = Setup()
    stub = helper._setup(tmp_path, monkeypatch, helper._good_frame())
    old = next(iter(helper._good_frame()["timestamp"]))
    stub._pred_history, stub._pred_trained = {old: 1.0}, {old: "older"}
    EnergyForecast._update_sensors(stub)
    new = set(stub._pred_history) - {old}
    assert new
    assert {stub._pred_trained[ts] for ts in new} == {str(stub._ml_model.last_trained)}
    assert stub._pred_trained.get(old, "older") == "older"
