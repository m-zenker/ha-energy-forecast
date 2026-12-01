"""#106: trailing heating-intensity feature (load above the warm-day base rate per heating degree-hour)."""

import numpy as np
import pandas as pd
import pytest
from energy_forecast.model import _heating_intensity, _heating_intensity_base

IDX = pd.date_range("2026-10-01", periods=24 * 12, freq="1h")


def _series(rate_change_at: str | None = None):
    t_out = pd.Series(8.0, index=IDX)  # 10 degree-hours per hour at an 18 degC base
    load = pd.Series(0.3 + 0.05 * 10, index=IDX)  # base 0.3 kWh/h + 0.05 kWh per degree-hour
    if rate_change_at:
        load[IDX >= pd.Timestamp(rate_change_at)] = 0.3 + 0.02 * 10
    return load, t_out


def test_intensity_is_excess_per_degree_hour():
    load, t_out = _series()
    out = _heating_intensity(load, t_out, base_rate=0.3, at=IDX[-1:], lag_hours=0)
    assert out.iloc[0] == pytest.approx(0.05)


def test_training_lag_excludes_the_last_lag_hours():
    load, t_out = _series(rate_change_at="2026-10-12")  # the last day runs at 0.02
    at = IDX[-1:]
    served = _heating_intensity(load, t_out, 0.3, at, lag_hours=0).iloc[0]
    trained = _heating_intensity(load, t_out, 0.3, at, lag_hours=24).iloc[0]
    assert trained == pytest.approx(0.05)  # window ends 24 h before: still the old rate
    assert 0.02 < served < 0.05


def test_too_few_hours_or_degree_hours_give_nan():
    load, t_out = _series()
    assert np.isnan(_heating_intensity(load, t_out, 0.3, IDX[50:51], lag_hours=0).iloc[0])  # < 120 h of history
    warm = pd.Series(20.0, index=IDX)  # no degree-hours
    assert np.isnan(_heating_intensity(load, warm, 0.3, IDX[-1:], lag_hours=0).iloc[0])
    gappy = t_out.copy()
    gappy[IDX[-100:]] = np.nan  # only hours with both load and weather count
    assert np.isnan(_heating_intensity(load, gappy, 0.3, IDX[-1:], lag_hours=0).iloc[0])


def test_vectorised_matches_point_evaluation():
    load, t_out = _series(rate_change_at="2026-10-09")
    at = IDX[200:240]
    many = _heating_intensity(load, t_out, 0.3, at, lag_hours=24)
    one = pd.Series([_heating_intensity(load, t_out, 0.3, at[i : i + 1], lag_hours=24).iloc[0] for i in range(len(at))])
    np.testing.assert_allclose(many.to_numpy(), one.to_numpy())


def test_base_rate_is_the_warm_day_median_with_a_fallback():
    idx = pd.date_range("2026-06-01", periods=24 * 20, freq="1h")
    load = pd.Series(np.where(idx.day <= 10, 0.4, 1.5), index=idx)
    temp = pd.Series(np.where(idx.day <= 10, 20.0, 5.0), index=idx)
    assert _heating_intensity_base(load, temp) == pytest.approx(0.4)
    cold = pd.Series(5.0, index=idx)  # no warm day: low quantile of the load
    assert _heating_intensity_base(load, cold) == pytest.approx(0.4)
