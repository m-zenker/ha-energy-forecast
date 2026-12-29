"""Tests for backtest/runner.py — real train()/predict() on synthetic data, leak and window guards."""

from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from energy_forecast.model import EnergyForecastModel

from backtest.arms import Arm
from backtest.data import Fold, Inputs, train_defaults
from backtest.runner import _train, run_arm, run_experiment
from tests._backtest_synth import synthetic_energy, synthetic_weather

DEFAULTS = train_defaults({})  # regimes off — keeps each train ~1 s


@dataclass
class Synth:
    inputs: Inputs
    weather: pd.DataFrame
    fold: Fold
    end: pd.Timestamp  # last energy timestamp
    gap_day: pd.Timestamp | None = None


def _make_synth(gap: bool = False) -> Synth:
    weather = synthetic_weather(days=44)
    energy = synthetic_energy(weather).iloc[: 40 * 24]
    fold = Fold("f", pd.Timestamp("2026-02-07"), pd.Timestamp("2026-02-09"))  # days 37-39
    gap_day = None
    if gap:
        gap_day = pd.Timestamp("2026-02-08")
        energy = energy[~energy.timestamp.between(gap_day + pd.Timedelta(hours=3), gap_day + pd.Timedelta(hours=8))]
    return Synth(Inputs(energy.reset_index(drop=True), None), weather, fold, energy.timestamp.max(), gap_day)


@pytest.fixture(scope="module")
def synth() -> Synth:
    return _make_synth()


@pytest.fixture(scope="module")
def base_rows(synth):
    return run_arm(Arm("base"), synth.fold, synth.inputs, synth.weather, DEFAULTS)


@dataclass
class _Calls:
    train: list = field(default_factory=list)
    predict: list = field(default_factory=list)


def spy(monkeypatch) -> _Calls:
    """Record every train/predict call with the (frozen) clock value seen *inside* the call."""
    calls = _Calls()
    real_train, real_predict = EnergyForecastModel.train, EnergyForecastModel.predict

    def _train(self, *args, **kwargs):
        calls.train.append(SimpleNamespace(args=args, kwargs=kwargs, now=pd.Timestamp.now()))
        return real_train(self, *args, **kwargs)

    def _predict(self, *args, **kwargs):
        calls.predict.append(SimpleNamespace(args=args, kwargs=kwargs, now=pd.Timestamp.now()))
        return real_predict(self, *args, **kwargs)

    monkeypatch.setattr(EnergyForecastModel, "train", _train)
    monkeypatch.setattr(EnergyForecastModel, "predict", _predict)
    return calls


def test_schema_and_count(base_rows):
    assert len(base_rows) == 3 * 2 and {r["origin"] for r in base_rows} == {6, 18}
    assert all(r["pred"].shape == (24,) and np.isfinite(r["mae"]) for r in base_rows)
    assert {"arm", "fold", "day", "cold", "bias", "ts0"} <= set(base_rows[0])


def test_no_future_leakage(synth, monkeypatch):
    calls = spy(monkeypatch)
    run_arm(Arm("base"), synth.fold, synth.inputs, synth.weather, DEFAULTS, days_limit=1)
    assert calls.train[0].args[0].timestamp.max() < synth.fold.start
    assert calls.train[0].args[1].timestamp.max() < synth.fold.start
    for c in calls.predict:
        assert c.kwargs["recent_actuals"].timestamp.max() < c.now


def test_predict_window_has_contiguous_history(synth, monkeypatch):
    calls = spy(monkeypatch)
    run_arm(Arm("base"), synth.fold, synth.inputs, synth.weather, DEFAULTS)
    c = calls.predict[-1]  # last origin: ~2.75 days after fold start
    ts = c.args[0].timestamp
    assert ts.min() <= c.now - pd.Timedelta(days=14)
    assert (ts.diff().dropna() == pd.Timedelta(hours=1)).all()


def test_lead25_one_row_per_day(synth):
    rows = run_arm(Arm("base"), synth.fold, synth.inputs, synth.weather, DEFAULTS, origins="lead25", days_limit=1)
    assert len(rows) == 1 and rows[0]["origin"] == "lead25" and np.isfinite(rows[0]["pred"]).sum() == 24


def test_dropping_a_rebuilt_lag_raises(synth):
    with pytest.raises(ValueError, match="lag_48h"):
        run_arm(Arm("-lag48", drop=("lag_48h",)), synth.fold, synth.inputs, synth.weather, DEFAULTS, days_limit=1)


def test_day_with_gaps_skipped():
    s = _make_synth(gap=True)
    days = {r["day"] for r in run_arm(Arm("base"), s.fold, s.inputs, s.weather, DEFAULTS)}
    assert s.gap_day.date() not in days and len(days) == 2


def test_fold_beyond_data_returns_empty_without_training(synth, monkeypatch):
    calls = spy(monkeypatch)
    late = Fold("late", synth.end + pd.Timedelta(days=5), synth.end + pd.Timedelta(days=7))
    assert run_arm(Arm("base"), late, synth.inputs, synth.weather, DEFAULTS) == [] and not calls.train


def test_run_experiment_writes_pickle(synth, tmp_path):
    arms = [Arm("base"), Arm("-T", drop=("temp_c",))]
    df = run_experiment(arms, [synth.fold], synth.inputs, synth.weather, DEFAULTS, out=tmp_path / "r.pkl", days_limit=1)
    assert set(pd.read_pickle(tmp_path / "r.pkl").arm) == {"base", "-T"} and len(df) == 4


def test_duplicate_arm_names_raise(synth, monkeypatch):
    calls = spy(monkeypatch)
    with pytest.raises(ValueError, match="duplicate"):
        run_experiment([Arm("a"), Arm("a", drop=("temp_c",))], [synth.fold], synth.inputs, synth.weather, DEFAULTS)
    assert not calls.train


def test_row_block_and_naive_metrics():
    from backtest.runner import _row

    idx = pd.date_range("2026-11-10", periods=24, freq="1h")
    a = pd.Series(1.0, index=idx)
    p = pd.Series(1.5, index=idx)
    n = pd.Series(1.25, index=idx)
    fold = SimpleNamespace(name="f")
    row = _row(Arm("base"), fold, idx[0], 18, False, a, p, n)
    assert row["mae3"] == pytest.approx(1.5)
    assert row["naive_mae"] == pytest.approx(0.25) and row["naive_mae3"] == pytest.approx(0.75)
    no_n = _row(Arm("base"), fold, idx[0], 18, False, a, p)
    assert np.isnan(no_n["naive_mae"]) and np.isnan(no_n["naive_mae3"]) and no_n["mae3"] == pytest.approx(1.5)


def test_row_block_metrics_skip_incomplete_blocks():
    from backtest.runner import _row

    idx = pd.date_range("2026-11-10", periods=24, freq="1h")
    a = pd.Series(1.0, index=idx)
    p = pd.Series(1.0, index=idx)
    p.iloc[:3] = 2.0  # block 0: |sum e| = 3
    p.iloc[3:6] = [2.0, 0.0, 1.0]  # block 1: e = 1,-1,0 -> 0
    a.iloc[7] = np.nan  # block 2 incomplete -> not counted (hours 6, 8 still scored)
    n = pd.Series(1.0, index=idx)
    n.iloc[0] = np.nan  # naive block 0 incomplete
    row = _row(Arm("base"), SimpleNamespace(name="f"), idx[0], 18, False, a, p, n)
    assert row["mae3"] == pytest.approx(3.0 / 7)
    assert row["naive_mae3"] == pytest.approx(0.0)
    assert row["naive_mae"] == pytest.approx(0.0)
    # clock-aligned: a window starting at 01:00 drops the partial 00-02 block (its errors of 1 are not counted)
    a2 = pd.Series(1.0, index=idx)
    p2 = pd.Series(1.0, index=idx)
    p2.iloc[:3] = 2.0
    sl = slice(1, 24)
    row2 = _row(Arm("base"), SimpleNamespace(name="f"), idx[0], 18, False, a2.iloc[sl], p2.iloc[sl])
    assert row2["mae3"] == pytest.approx(0.0)


def test_run_arm_rows_carry_naive_columns(base_rows):
    assert all({"mae3", "naive_mae", "naive_mae3"} <= set(r) for r in base_rows)
    assert any(np.isfinite(r["naive_mae"]) for r in base_rows)
    assert any(np.isfinite(r["naive_mae3"]) for r in base_rows)


def test_arm_patch_wraps_train_and_gets_fold_and_weather(synth):
    seen = []

    class _Ctx:
        def __enter__(self):
            seen.append("enter")

        def __exit__(self, *exc):
            seen.append("exit")

    def patch(fold, weather):
        seen.append((fold.name, len(weather)))
        return _Ctx()

    rows = run_arm(Arm("p", patch=patch), synth.fold, synth.inputs, synth.weather, DEFAULTS, origins=(6,))
    assert seen[0] == ("f", len(synth.weather)) and seen[1:] == ["enter", "exit"]
    assert len(rows) > 0


def test_run_experiment_refuses_scored_days_without_weather(synth, monkeypatch):
    """A weather gap must stop the run before any training: it would score blind days and mark them as not cold."""
    calls = spy(monkeypatch)
    ts = synth.weather["timestamp"]
    holed = synth.weather[(ts < "2026-02-08") | (ts >= "2026-02-09")]
    with pytest.raises(ValueError, match=r"no weather for 1 day.*2026-02-08"):
        run_experiment([Arm("base")], [synth.fold], synth.inputs, holed, DEFAULTS)
    assert not calls.train


def test_run_experiment_refuses_a_gap_in_the_history_before_a_fold(synth):
    ts = synth.weather["timestamp"]
    holed = synth.weather[(ts < "2026-02-01") | (ts >= "2026-02-03")]
    with pytest.raises(ValueError, match=r"no weather for 2 day.*2026-02-01"):
        run_experiment([Arm("base")], [synth.fold], synth.inputs, holed, DEFAULTS)


def test_arm_may_drop_a_feature_the_settings_drop_too(synth):
    """After `drop_feature_groups` is set live, the defaults carry it into every arm, also `-sun`."""
    defaults = {**train_defaults({}), "drop_features": ("thermal_pressure_net", "thermal_pressure_std")}
    arm = Arm("overlap", drop=("thermal_pressure_net",))
    model = _train(arm, synth.fold, synth.inputs, synth.weather, defaults)
    assert not {"thermal_pressure_net", "thermal_pressure_std"} & set(model.feature_cols)
