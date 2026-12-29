"""Tests for backtest/data.py — live-equivalent loaders and train defaults."""

import pandas as pd
import pytest

from backtest.data import load_inputs, load_weather, train_defaults
from tests._backtest_synth import synthetic_weather


def test_missing_energy_history_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="energy_history.csv"):
        load_inputs(tmp_path)


def test_train_defaults_mirror_retrain():
    d = train_defaults({"weight_halflife_days": 60, "holiday_canton": "SO", "enable_regimes": True, "regime_count": 0})
    assert d == dict(
        outdoor_df=None,
        weight_halflife_days=60.0,
        canton="SO",
        country="CH",
        enable_regimes=True,
        regime_count=0,
        drop_features=(),
        regime_temp_gate=True,
    )
    flipped = train_defaults({"drop_feature_groups": ["heating_buffer"], "regime_temp_gate": False})
    assert flipped["drop_features"] == ("heating_buffer_temp",) and flipped["regime_temp_gate"] is False
    assert train_defaults({})["regime_count"] == 5 and train_defaults({})["enable_regimes"] is False


def test_load_weather_offline_is_sorted_naive_unique(tmp_path):
    w = synthetic_weather(days=5)
    pd.concat([w.iloc[::-1], w.iloc[:3]]).to_pickle(tmp_path / "regime_backtest_weather.pkl")  # reversed + dupes
    out = load_weather(tmp_path, fetch_tail=False)
    assert out.timestamp.dt.tz is None and out.timestamp.is_monotonic_increasing and out.timestamp.is_unique


def test_tail_past_days_closes_the_gap_since_the_weather_cache():
    from backtest.data import tail_past_days

    now = pd.Timestamp("2026-12-09 08:00")
    assert tail_past_days(pd.Timestamp("2026-11-29 23:00"), now) == 12  # 10 missing days + margin
    assert tail_past_days(pd.Timestamp("2026-12-08 23:00"), now) == 7  # never less than the old default
    assert tail_past_days(pd.Timestamp("2026-01-01"), now) == 92  # Open-Meteo forecast API limit


def test_load_weather_closes_a_long_gap_by_default(tmp_path, monkeypatch):
    """The recent weather must join the cache without a hole, however old the cache is (seen 2026-12-28)."""
    from energy_forecast import weather

    from backtest import data as bd

    now = pd.Timestamp.now(tz=bd.TZ).tz_localize(None).normalize()
    cache_end = now - pd.Timedelta(days=25)
    old = pd.date_range(cache_end - pd.Timedelta(days=3), cache_end, freq="h", inclusive="left")
    pd.DataFrame({"timestamp": old, "temp_c": 2.0}).to_pickle(tmp_path / bd.WEATHER_CACHE)
    monkeypatch.setattr(bd, "load_config", lambda _dir: {"latitude": 0.0, "longitude": 0.0})

    def fetch(_lat, _lon, timezone, past_days):
        ts = pd.date_range(now - pd.Timedelta(days=past_days), now, freq="h", inclusive="left", tz=timezone)
        return pd.DataFrame({"timestamp": ts, "temp_c": 2.0})

    monkeypatch.setattr(weather, "fetch_open_meteo", fetch)
    days = load_weather(tmp_path)["timestamp"].dt.normalize().drop_duplicates()
    assert days.diff().max() == pd.Timedelta(days=1)


def test_load_weather_refetches_empty_rows_at_the_end_of_the_cache(tmp_path, monkeypatch):
    """An archive built with lag ends in rows without a temperature; the recent weather must replace them."""
    from energy_forecast import weather

    from backtest import data as bd

    ts = pd.date_range("2026-01-10", periods=5 * 24, freq="h")  # fixed past days, no clock change
    cache = pd.DataFrame({"timestamp": ts, "temp_c": 2.0})
    cache.loc[cache.index[-30:], "temp_c"] = float("nan")
    cache.to_pickle(tmp_path / bd.WEATHER_CACHE)
    monkeypatch.setattr(bd, "load_config", lambda _dir: {"latitude": 0.0, "longitude": 0.0})
    monkeypatch.setattr(
        weather,
        "fetch_open_meteo",
        lambda *_a, **_k: pd.DataFrame({"timestamp": ts.tz_localize(bd.TZ), "temp_c": 3.0}),
    )
    out = load_weather(tmp_path)
    assert out["temp_c"].notna().all() and len(out) == len(ts) and out["temp_c"].iloc[-1] == 3.0


def test_load_weather_stops_when_the_cache_is_too_old_to_bridge(tmp_path, monkeypatch):
    """The API reaches back 92 days; a hole between cache and tail would stay in the training frame unseen."""
    from energy_forecast import weather

    from backtest import data as bd

    old = pd.date_range("2025-01-01", periods=48, freq="h")
    pd.DataFrame({"timestamp": old, "temp_c": 2.0}).to_pickle(tmp_path / bd.WEATHER_CACHE)
    monkeypatch.setattr(bd, "load_config", lambda _dir: {"latitude": 0.0, "longitude": 0.0})
    recent = pd.date_range("2026-01-10", periods=48, freq="h", tz=bd.TZ)
    monkeypatch.setattr(
        weather, "fetch_open_meteo", lambda *_a, **_k: pd.DataFrame({"timestamp": recent, "temp_c": 3.0})
    )
    with pytest.raises(ValueError, match="weather cache ends 2025-01-02"):
        load_weather(tmp_path)
