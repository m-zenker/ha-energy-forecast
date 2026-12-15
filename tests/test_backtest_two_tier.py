"""two_tier experiment: dev folds stop before holdout A; the B0 arm really trains without the short lags."""

import pandas as pd

from backtest.data import Fold, Inputs, train_defaults
from backtest.experiments import two_tier
from backtest.runner import _train
from tests._backtest_synth import synthetic_energy, synthetic_weather


def test_folds_cover_dev_without_holdout():
    f = two_tier.FOLDS
    assert f[0].start == pd.Timestamp("2026-01-08")
    assert f[-1].end == pd.Timestamp("2026-11-15")
    for a, b in zip(f, f[1:], strict=False):
        assert b.start == a.end + pd.Timedelta(days=1)
    assert all(x.end < pd.Timestamp("2026-11-16") for x in f)
    assert all((x.end - x.start).days <= 9 for x in f)
    assert two_tier.ARMS[0].name == "base"


def test_b0_trains_without_short_lags():
    weather = synthetic_weather(days=44)
    energy = synthetic_energy(weather).iloc[: 40 * 24].reset_index(drop=True)
    fold = Fold("f", pd.Timestamp("2026-02-07"), pd.Timestamp("2026-02-09"))
    b0 = next(a for a in two_tier.ARMS if a.name == "B0")
    model = _train(b0, fold, Inputs(energy, None), weather, train_defaults({}))
    assert not set(two_tier.SHORT_LAGS) & set(model.feature_cols)
    assert "lag_48h" in model.feature_cols


def test_walkforward_has_b0_arm():
    from backtest.walkforward import ARMS

    assert ARMS["B0"].drop == two_tier.SHORT_LAGS
