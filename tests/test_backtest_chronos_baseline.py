"""Data preparation of the zero-shot Chronos baseline (the model itself runs in its own env, not tested here)."""

import numpy as np
import pandas as pd
import pytest

from backtest.experiments import chronos_baseline as cb


def _inputs(days: int = 10, gap: slice | None = None) -> pd.DataFrame:
    ts = pd.date_range("2026-01-01", periods=days * 24, freq="h")
    actual = pd.Series(np.arange(len(ts), dtype=float), index=ts)
    if gap is not None:
        actual = actual.drop(actual.index[gap])
    weather = pd.DataFrame({"timestamp": ts, **{c: 1.0 for c in cb.WEATHER_COLS}})
    return cb.build_inputs(actual, weather)


def test_build_inputs_regular_grid_keeps_gaps_as_nan():
    inp = _inputs(gap=slice(30, 35))
    assert (inp["timestamp"].diff().dropna() == pd.Timedelta(hours=1)).all()
    assert inp["target"].isna().sum() == 5
    assert set(cb.COVARIATES) <= set(inp.columns)
    assert inp.loc[inp["timestamp"] == pd.Timestamp("2026-01-03 00:00"), "weekend"].item() == 1.0  # Saturday


def test_window_context_strictly_before_origin_and_future_has_no_target():
    inp = _inputs()
    origin = pd.Timestamp("2026-01-09 06:00")
    ctx, fut = cb.window(inp, origin, context_h=72, horizon_h=24, min_history_h=24)
    assert ctx["timestamp"].max() == origin - pd.Timedelta(hours=1)
    assert len(ctx) == 72
    assert fut["timestamp"].min() == origin and len(fut) == 24
    assert "target" not in fut
    assert (ctx["id"] == cb.SERIES_ID).all() and (fut["id"] == cb.SERIES_ID).all()


def test_window_rejects_missing_future_weather():
    inp = _inputs()
    inp.loc[inp["timestamp"] == pd.Timestamp("2026-01-09 10:00"), "temp_c"] = np.nan
    with pytest.raises(ValueError, match="future covariates"):
        cb.window(inp, pd.Timestamp("2026-01-09 06:00"), context_h=72, horizon_h=24, min_history_h=24)


def test_to_rows_and_ensemble_match_walkforward_format():
    origin = pd.Timestamp("2026-01-09 06:00")
    ts = pd.date_range(origin, periods=3, freq="h")
    pred = pd.DataFrame({"timestamp": ts, "0.1": [-0.5, 0.1, 0.2], "0.5": [1.0, 2.0, 3.0], "0.9": [2.0, 3.0, 4.0]})
    rows = cb.to_rows(pred, origin, "chronos2")
    assert list(rows.columns) == ["ts", "lead", "p50", "lo", "hi", "arm", "origin", "cutoff"]
    assert rows["lead"].tolist() == [0, 1, 2] and rows["lo"].iloc[0] == 0.0
    base = rows.assign(arm="base", p50=rows["p50"] + 1.0)
    ens = cb.ensemble(base, rows, "ens")
    assert ens["p50"].tolist() == [1.5, 2.5, 3.5]
    assert list(ens.columns) == list(rows.columns)
