"""Local review 08 (saved models and captures): failed writes, rollback and missing metadata."""

from __future__ import annotations

import pandas as pd
from energy_forecast import capture
from energy_forecast import model as model_mod
from energy_forecast.model import EnergyForecastModel

from tests.test_model import _make_trained_model


def test_failed_capture_leaves_no_partial_file_and_still_prunes(tmp_path, monkeypatch):
    now = pd.Timestamp("2026-06-01", tz="UTC")
    old = capture.write_capture(tmp_path, "predict", {}, {}, now - pd.Timedelta(days=60))
    assert old is not None

    def disk_full(*a, **k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(capture.pickle, "dump", disk_full)
    assert capture.write_capture(tmp_path, "predict", {}, {}, now) is None
    assert list((tmp_path / "predict").iterdir()) == []


def test_rollback_does_not_keep_parts_of_the_newer_model(tmp_path, monkeypatch):
    def broken(*a, **k):
        raise ValueError("quantile fit failed")

    with monkeypatch.context() as mp:
        mp.setattr(model_mod, "_build_quantile_model", broken)
        _make_trained_model(tmp_path)  # first model: no P10/P90
    m, forecast = _make_trained_model(tmp_path)
    assert m.predict_intervals(forecast, None) is not None

    assert m.rollback_model()
    for served in (m, EnergyForecastModel(tmp_path)):
        assert len(served.predict(forecast, None)) == 48
        assert served.predict_intervals(forecast, None) is None


def test_model_without_its_metadata_is_not_served(tmp_path):
    _make_trained_model(tmp_path)
    (tmp_path / "meta.pkl").unlink()
    m = EnergyForecastModel(tmp_path)
    assert m.model is None
    assert "meta" in m.load_failures
