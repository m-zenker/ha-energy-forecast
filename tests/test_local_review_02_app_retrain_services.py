"""Local review 02 (retrain and services): malformed DHW schedules and skipped training runs."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import pytest
from energy_forecast import ha_data, weather
from energy_forecast.energy_forecast import EnergyForecast
from energy_forecast.physics import ThermalPhysicsModel

from tests.test_energy_forecast import _empty_weather, _FakeRetrain, _full_weather, _make_energy_df
from tests.test_physics import DEFAULT_CONFIG


@pytest.mark.parametrize(
    "override",
    [
        {"legionella": ["2026-06-25", 25]},
        {"legionella": ["2026-06-25", None]},
        {"legionella": ["2026-06-25", "noon"]},
        {"legionella": ["not-a-date", 12]},
        {"comfort_boost": ["2026-06-25", 24, 55.0]},
    ],
)
def test_malformed_override_time_is_skipped_and_forecasting_goes_on(tmp_path, override):
    pm = ThermalPhysicsModel(tmp_path / "models", DEFAULT_CONFIG)
    pm.commit_dhw_schedule({"legionella": ["2026-06-24", 12]})
    pm.commit_dhw_schedule(override)
    assert pm.schedule["committed_override"] == {"legionella": ["2026-06-24", 12]}
    assert len(pm.schedule["override_history"]) == 1
    ts = pd.date_range("2026-06-25", periods=24, freq="1h")
    assert len(pm.compute_serving_override_delta(ts, pd.Series([20.0] * 24), 50.0)) == 24


def _run_retrain(tmp_path, monkeypatch, train):
    empty = pd.DataFrame()
    monkeypatch.setattr(ha_data, "fetch_energy_history", lambda *a, **k: _make_energy_df(100))
    monkeypatch.setattr(ha_data, "split_ev_charging", lambda df, *a, **k: (df, empty))
    monkeypatch.setattr(weather, "fetch_historical_weather", lambda *a, **k: _full_weather())
    monkeypatch.setattr(weather, "fetch_open_meteo", lambda *a, **k: _empty_weather())
    monkeypatch.setattr(ha_data, "fetch_boolean_entity_history", lambda *a, **k: empty)
    monkeypatch.setattr(ha_data, "fetch_presence_history", lambda *a, **k: empty)
    monkeypatch.setattr(ha_data, "fetch_energy_history_15m", lambda *a, **k: None)
    stub = _FakeRetrain(tmp_path / "energy_history.csv")
    stub._ml_model.last_trained = datetime(2024, 1, 1)
    stub._last_adaptive_retrain = pd.Timestamp("2024-06-01 12:00")
    stub._ml_model.train.side_effect = lambda **k: train(stub)
    EnergyForecast._retrain(stub)
    return stub


def test_skipped_training_keeps_the_adaptive_cooldown(tmp_path, monkeypatch):
    """train() returns False without training below MIN_TRAINING_ROWS; the 24 h cooldown must survive that."""
    stub = _run_retrain(tmp_path, monkeypatch, lambda s: False)
    assert stub._last_adaptive_retrain == pd.Timestamp("2024-06-01 12:00")


def test_completed_training_moves_the_adaptive_cooldown(tmp_path, monkeypatch):
    stub = _run_retrain(
        tmp_path, monkeypatch, lambda s: setattr(s._ml_model, "last_trained", datetime(2024, 7, 1)) is None
    )
    assert stub._last_adaptive_retrain == stub._last_trained_local()
    assert stub._last_adaptive_retrain > pd.Timestamp("2024-06-30")
