"""audit_features must not report features of a model that loaded incompletely."""

from contextlib import nullcontext
from pathlib import Path

import pandas as pd
import pytest
from energy_forecast import capture

from backtest import audit_features
from backtest.capture_frame import IncompleteModelError


class _StubModel:
    regime_serve_error = None

    def _prepare_prediction_X(self, tag):
        self.regime_serve_error = "ValueError: y" if tag == "cannot predict" else None
        return pd.date_range("2026-01-01", periods=48, freq="h"), pd.DataFrame({"tag": [tag] * 48})


@pytest.fixture
def captures(monkeypatch):
    """Patch the capture readers; returns a function that sets {capture_id: .ref name} and collects the loads."""
    loads: list[str] = []

    def load_model(ref, work_root):
        loads.append(ref.name)
        if ref.name.startswith("bad"):
            raise IncompleteModelError("regime_model: TypeError: x")
        return _StubModel(), Path(work_root)

    def setup(refs: dict[str, str]) -> list[str]:
        monkeypatch.setattr(capture, "list_captures", lambda root, kind: [{"capture_id": c} for c in refs])
        monkeypatch.setattr(
            capture, "load_capture", lambda root, kind, cid: ({"now_local": None, "predict_kwargs": {"tag": cid}}, {})
        )
        monkeypatch.setattr(audit_features, "reference_dir_for", lambda root, sc: Path(refs[sc["capture_id"]]))
        monkeypatch.setattr(audit_features, "load_model", load_model)
        monkeypatch.setattr(audit_features, "frozen_now", lambda *a: nullcontext())
        return loads

    return setup


def test_served_features_skips_incomplete_models_and_says_so(captures, tmp_path, capsys):
    loads = captures({"a": "good.ref", "b": "bad.ref"})
    served = audit_features.served_features(tmp_path, tmp_path)
    assert set(served["tag"]) == {"a"} and len(served) == 48
    out = capsys.readouterr().out
    assert "skipped 1 of 2 captures" in out and "regime_model: TypeError: x" in out
    assert loads == ["good.ref", "bad.ref"]


def test_incomplete_model_is_tried_once(captures, tmp_path, capsys):
    loads = captures({"a": "bad.ref", "b": "bad.ref"})
    assert audit_features.served_features(tmp_path, tmp_path).empty
    assert loads == ["bad.ref"]
    assert "skipped 2 of 2 captures" in capsys.readouterr().out


def test_served_features_skips_a_regime_model_that_cannot_predict(captures, tmp_path, capsys):
    captures({"a": "good.ref", "cannot predict": "good.ref"})
    assert set(audit_features.served_features(tmp_path, tmp_path)["tag"]) == {"a"}
    out = capsys.readouterr().out
    assert "skipped 1 of 2 captures" in out and "ValueError: y" in out


def test_nothing_is_printed_when_all_models_load(captures, tmp_path, capsys):
    captures({"a": "good.ref"})
    audit_features.served_features(tmp_path, tmp_path)
    assert capsys.readouterr().out == ""


def test_main_stops_when_no_capture_is_usable(monkeypatch, tmp_path, capsys):
    """After a library upgrade every older capture is skipped: say so instead of failing in compare()."""
    monkeypatch.setattr(audit_features.CaptureFrame, "from_capture", classmethod(lambda cls, root: None))
    monkeypatch.setattr(audit_features, "trained_features", lambda frame, tmp: (None, pd.DataFrame()))
    monkeypatch.setattr(audit_features, "served_features", lambda root, tmp: pd.DataFrame())
    assert audit_features.main([str(tmp_path)]) == 1
    assert "no usable predict capture" in capsys.readouterr().out
