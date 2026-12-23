"""#123 item 3: unknown forecast inputs are filled only from values known at the origin (ORIGIN_KNOWN_FILLS)."""

import numpy as np
import pandas as pd
import pytest
from energy_forecast import model as mm
from energy_forecast.model import EnergyForecastModel, _add_lag_and_rolling_prediction

from backtest.env import frozen_now
from tests.test_model import _make_actuals, _make_future_df, _make_trained_model

TZ = "Europe/Zurich"
NOW = pd.Timestamp("2026-03-12 08:20")
LAGS = (1, 2, 6, 12)


class _Stub:
    """Predicts log1p(1 + 0.5 * lag_1h); from call *fail_at* + 1 on it raises, or returns *value*."""

    def __init__(self, fail_at=None, value=None):
        self.calls, self.kwargs, self.fail_at, self.value = 0, [], fail_at, value

    def predict(self, X, **kwargs):
        self.kwargs.append(kwargs)
        self.calls += 1
        if self.fail_at is not None and self.calls > self.fail_at:
            if self.value is None:
                raise RuntimeError("boom")
            return np.full(len(X), self.value)
        return np.log1p(1.0 + 0.5 * X["lag_1h"].to_numpy(dtype=float))


def _stub_model(tmp_path, stub, engine="LightGBM"):
    m = EnergyForecastModel(tmp_path)
    m.model, m.engine, m._log_transform = stub, engine, True
    m.feature_cols = ["lag_1h", "lag_2h", "temp_c"]
    return m


def _x():
    return pd.DataFrame({"lag_1h": 9.0, "lag_2h": 8.0, "temp_c": 5.0}, index=range(48))


# ── rolling_std_24h ───────────────────────────────────────────────────────────


def test_std_is_held_at_the_origin_value():
    a = _make_actuals(200, noise=1.0)
    std = _add_lag_and_rolling_prediction(_make_future_df(), a)["rolling_std_24h"]
    assert std.nunique() == 1
    assert std.iloc[0] == pytest.approx(a["gross_kwh"].iloc[-24:].std())


def test_std_is_nan_below_12_actual_hours():
    out = _add_lag_and_rolling_prediction(_make_future_df(), _make_actuals(10))
    assert out["rolling_std_24h"].isna().all()


def test_partial_current_hour_does_not_count_towards_the_12_hours():
    a = _make_actuals(11)
    partial = pd.DataFrame({"timestamp": [_make_future_df()["timestamp"].iloc[0]], "gross_kwh": [0.01]})
    out = _add_lag_and_rolling_prediction(_make_future_df(), pd.concat([a, partial], ignore_index=True))
    assert out["rolling_std_24h"].isna().all()


def test_flag_off_keeps_the_decaying_std(monkeypatch):
    monkeypatch.setattr(mm, "ORIGIN_KNOWN_FILLS", False)
    out = _add_lag_and_rolling_prediction(_make_future_df(), _make_actuals(200))
    assert out["rolling_std_24h"].iloc[25:].abs().max() < 1e-6
    assert out["rolling_std_24h"].iloc[0] > 0.1


# ── recursive short lags, stub model ──────────────────────────────────────────


def test_lags_follow_the_point_forecast(tmp_path):
    x = _x()
    out = _stub_model(tmp_path, _Stub())._fill_short_lags_recursive(x)
    # p0 = 1 + 0.5 * 9 = 5.5; p1 = 1 + 0.5 * 5.5 = 3.75; p2 = 2.875
    assert out["lag_1h"].iloc[:4].tolist() == pytest.approx([9.0, 5.5, 3.75, 2.875])
    assert out["lag_2h"].iloc[:4].tolist() == pytest.approx([8.0, 8.0, 5.5, 3.75])
    assert (out["temp_c"] == 5.0).all()
    pd.testing.assert_frame_equal(x, _x())  # input not mutated


@pytest.mark.parametrize("value", [None, np.nan], ids=["raises", "nan"])
def test_failure_mid_recursion_serves_the_old_fill(tmp_path, value, caplog):
    out = _stub_model(tmp_path, _Stub(fail_at=5, value=value))._fill_short_lags_recursive(_x())
    pd.testing.assert_frame_equal(out, _x())
    assert sum("recursive" in r.message.lower() for r in caplog.records) == 1


def test_sklearn_engine_gets_no_lightgbm_arguments(tmp_path):
    stub = _Stub()
    _stub_model(tmp_path, stub, engine="sklearn GBR")._fill_short_lags_recursive(_x())
    assert stub.calls > 0 and all(k == {} for k in stub.kwargs)


def test_no_recursive_lag_in_the_model_means_no_prediction(tmp_path):
    stub = _Stub()
    _stub_model(tmp_path, stub)._fill_short_lags_recursive(_x()[["temp_c"]])
    assert stub.calls == 0


# ── trained model, through _prepare_prediction_X ──────────────────────────────


@pytest.fixture
def served(tmp_path):
    """(model, forecast frame, actuals): the clock is frozen at NOW, actuals are the 200 full hours before it."""
    with frozen_now(NOW, TZ):
        m, forecast = _make_trained_model(tmp_path)
        assert {f"lag_{lag}h" for lag in LAGS} <= set(m.feature_cols)
        hours = pd.date_range(NOW.floor("h"), periods=48, freq="1h")
        forecast["timestamp"] = hours
        ts = pd.date_range(end=hours[0] - pd.Timedelta(hours=1), periods=200, freq="1h")
        kwh = 1.0 + ts.hour / 10 + np.random.default_rng(3).uniform(0, 0.5, 200)
        yield m, forecast, pd.DataFrame({"timestamp": ts, "gross_kwh": kwh})


def _serve(m, forecast, actuals):
    prepared = m._prepare_prediction_X(forecast, None, actuals)
    point = m.predict(forecast, None, actuals, _prepared=prepared)["predicted_kwh"].to_numpy()
    return prepared, prepared[1], point


def _hod_mean(actuals, ts):
    last = actuals.tail(168)
    return last.loc[last["timestamp"].dt.hour == ts.hour, "gross_kwh"].mean()


def test_served_lag_equals_published_forecast(served):
    m, forecast, actuals = served
    _, X, point = _serve(m, forecast, actuals)
    for lag in LAGS:
        col = X[f"lag_{lag}h"].to_numpy()
        np.testing.assert_allclose(col[lag:], point[:-lag], rtol=0, atol=1e-9)
        np.testing.assert_allclose(col[:lag], actuals["gross_kwh"].to_numpy()[-lag:], rtol=0, atol=1e-9)
    assert "thermal_pressure_net" in X.attrs


def test_partial_current_hour_is_not_used(served):
    m, forecast, actuals = served
    partial = pd.DataFrame({"timestamp": [forecast["timestamp"].iloc[0]], "gross_kwh": [0.01]})
    _, X, point = _serve(m, forecast, pd.concat([actuals, partial], ignore_index=True))
    assert X["lag_1h"].iloc[1] == pytest.approx(point[0], abs=1e-9)


def test_meter_outage_stays_finite(served):
    m, forecast, actuals = served
    short = actuals.iloc[:-10]
    _, X, point = _serve(m, forecast, short)
    assert np.isfinite(X.to_numpy(dtype=float)).all()
    assert X["lag_1h"].iloc[0] == pytest.approx(_hod_mean(short, forecast["timestamp"].iloc[0] - pd.Timedelta(hours=1)))
    np.testing.assert_allclose(X["lag_1h"].to_numpy()[1:], point[:-1], rtol=0, atol=1e-9)


def test_flag_off_serves_same_hour_means(served, monkeypatch):
    monkeypatch.setattr(mm, "ORIGIN_KNOWN_FILLS", False)
    m, forecast, actuals = served
    _, X, _ = _serve(m, forecast, actuals)
    assert X["lag_1h"].iloc[5] == pytest.approx(_hod_mean(actuals, forecast["timestamp"].iloc[4]))


def test_intervals_and_scenario_run(served):
    m, forecast, actuals = served
    prepared, _, point = _serve(m, forecast, actuals)
    band = m.predict_intervals(forecast, None, actuals, _prepared=prepared)
    assert np.isfinite(band[["low_kwh", "high_kwh"]].to_numpy()).all()
    assert (band["low_kwh"] <= band["high_kwh"]).all()
    scenario = m.predict_scenario(forecast, None, {}, recent_actuals=actuals)
    np.testing.assert_allclose(scenario["predicted_kwh"], point, rtol=0, atol=1e-9)
