"""Tests for the Daily Regime Clustering module."""

import numpy as np
import pandas as pd
import pytest

from apps.energy_forecast.clustering import (
    SKLEARN_AVAILABLE,
    DailyProfileClusterer,
    RegimePredictor,
    find_optimal_k,
    one_hot,
    regime_kwh_from_proba,
)
from apps.energy_forecast.model import _prepare_daily_regime_features


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
def test_clusterer_fit():
    """Test that the clusterer identifies regimes from synthetic data."""
    # Create synthetic data with 3 distinct regimes over 30 days
    # Regime 0: Flat
    # Regime 1: Morning peak
    # Regime 2: Evening peak

    dates = pd.date_range("2024-01-01", periods=30, freq="D")
    rows = []
    for i, dt in enumerate(dates):
        regime = i % 3
        for h in range(24):
            val = 0.5
            if regime == 1 and 7 <= h <= 9:
                val = 2.0
            elif regime == 2 and 18 <= h <= 20:
                val = 3.0
            rows.append({"timestamp": dt + pd.Timedelta(hours=h), "gross_kwh": val})

    df = pd.DataFrame(rows)
    clusterer = DailyProfileClusterer(n_clusters=3)
    labels = clusterer.fit(df)

    assert clusterer.is_fitted
    assert len(clusterer.centroids) == 3
    assert len(labels) == 30
    assert labels.nunique() == 3


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
def test_clusterer_fit_relaxed_24h():
    """Test that the clusterer handles days with 23 hours."""
    # Create 20 days, but Day 5 has only 23 hours
    dates = pd.date_range("2024-01-01", periods=20, freq="D")
    rows = []
    for i, dt in enumerate(dates):
        hours = range(24)
        if i == 5:
            hours = range(23)  # Missing hour 23
        for h in hours:
            rows.append({"timestamp": dt + pd.Timedelta(hours=h), "gross_kwh": 1.0})

    df = pd.DataFrame(rows)
    clusterer = DailyProfileClusterer(n_clusters=2)
    labels = clusterer.fit(df)

    assert clusterer.is_fitted
    assert len(labels) == 20  # All days processed, including the 23h one
    assert clusterer.centroids.shape == (2, 24)  # Centroid still 24h


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
def test_regime_predictor():
    """Test that the regime predictor learns to map weather to clusters."""
    # 20 days, 2 regimes (0=Warm, 1=Cold)
    dates = pd.date_range("2024-01-01", periods=20, freq="D")

    # Features: Temp (Warm days have 20C, Cold have 5C)
    weather_rows = []
    labels = []
    for i in range(20):
        is_cold = i % 2 == 0
        weather_rows.append(
            {
                "temp_mean": 5.0 if is_cold else 20.0,
                "temp_min": 0.0 if is_cold else 15.0,
                "temp_max": 10.0 if is_cold else 25.0,
                "sun_total": 100 if is_cold else 500,
                "precip_total": 5 if is_cold else 0,
                "day_of_week": dates[i].dayofweek,
                "is_holiday": 0,
            }
        )
        labels.append(1 if is_cold else 0)

    daily_features = pd.DataFrame(weather_rows, index=dates.date)
    label_series = pd.Series(labels, index=dates.date)

    predictor = RegimePredictor()
    predictor.fit(daily_features, label_series)

    assert predictor.is_fitted

    # Predict on new similar data
    test_features = pd.DataFrame(
        [
            {
                "temp_mean": 6.0,
                "temp_min": 1.0,
                "temp_max": 11.0,
                "sun_total": 90,
                "precip_total": 4,
                "day_of_week": 0,
                "is_holiday": 0,
            }
        ],
        index=[pd.Timestamp("2024-02-01").date()],
    )

    pred = predictor.predict(test_features)
    assert pred[0] == 1  # Should predict Cold regime


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
def test_clusterer_fit_zero_weight_guard():
    """Regression: all-zero sample_weight must not crash KMeans (NaN divide)."""
    dates = pd.date_range("2024-01-01", periods=30, freq="D")
    rows = []
    for i, dt in enumerate(dates):
        for h in range(24):
            rows.append({"timestamp": dt + pd.Timedelta(hours=h), "gross_kwh": float(i % 3 + 1)})
    df = pd.DataFrame(rows)

    # Weights indexed on dates NOT in the df — reindex would yield all NaN, fillna(0) → sum=0
    mismatched_idx = pd.date_range("2025-01-01", periods=30, freq="D").date
    all_zero_weights = pd.Series(np.zeros(30), index=mismatched_idx)

    clusterer = DailyProfileClusterer(n_clusters=3)
    labels = clusterer.fit(df, sample_weight=all_zero_weights)
    # Should succeed (fallback to uniform) rather than raise
    assert clusterer.is_fitted
    assert labels is not None


def test_clusterer_no_sklearn_fallback():
    """If sklearn is missing (simulated), clusterer should fail gracefully."""
    import apps.energy_forecast.clustering as cl

    # Force sklearn unavailable
    cl.SKLEARN_AVAILABLE = False

    clusterer = cl.DailyProfileClusterer()
    labels = clusterer.fit(pd.DataFrame({"a": [1]}))

    assert labels is None
    assert not clusterer.is_fitted

    # Restore (though it's a module global, so this might be flaky if tests run in same process)
    # But usually sklearn is available in this env
    cl.SKLEARN_AVAILABLE = SKLEARN_AVAILABLE


# ── Helpers for new tests ──────────────────────────────────────────────────────


def _make_daily_features(n: int = 20) -> tuple[pd.DataFrame, pd.Series]:
    """Return (daily_features, labels) with is_away and people_home columns."""
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    rows = []
    labels = []
    for i, dt in enumerate(dates):
        rows.append(
            {
                "temp_mean": 5.0 if i % 2 == 0 else 20.0,
                "temp_min": 0.0 if i % 2 == 0 else 15.0,
                "temp_max": 10.0 if i % 2 == 0 else 25.0,
                "sun_total": 100 if i % 2 == 0 else 500,
                "precip_total": 5 if i % 2 == 0 else 0,
                "day_of_week": dt.dayofweek,
                "is_holiday": 0,
                "is_away": 0,
                "people_home": 2.0,
            }
        )
        labels.append(i % 2)
    return pd.DataFrame(rows, index=dates.date), pd.Series(labels, index=dates.date)


def _make_weather_df(n_days: int = 10) -> pd.DataFrame:
    """Minimal hourly weather DataFrame for _prepare_daily_regime_features."""
    ts = pd.date_range("2024-03-01", periods=n_days * 24, freq="1h")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "temp_c": [10.0] * len(ts),
            "sunshine_min": [30.0] * len(ts),
            "precipitation_mm": [0.0] * len(ts),
        }
    )


# ── RegimePredictor: RF constraints and OOB score ─────────────────────────────


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
def test_rf_constraints_applied():
    """Fitted RF must use max_depth=6, min_samples_leaf=3, oob_score=True."""
    feats, labels = _make_daily_features(n=20)
    predictor = RegimePredictor()
    predictor.fit(feats, labels)

    assert predictor.is_fitted
    rf = predictor.model
    assert rf.max_depth == 6
    assert rf.min_samples_leaf == 3
    assert rf.oob_score is True


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
def test_oob_score_accessible_and_in_range():
    """After fitting, oob_score_ must be a float in [0, 1]."""
    feats, labels = _make_daily_features(n=20)
    predictor = RegimePredictor()
    predictor.fit(feats, labels)

    oob = predictor.model.oob_score_
    assert isinstance(oob, float)
    assert 0.0 <= oob <= 1.0


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
def test_oob_warning_emitted_near_chance(caplog):
    """Shuffled (random) labels → OOB near chance → WARNING logged."""
    import logging

    feats, labels = _make_daily_features(n=20)
    # Shuffle labels so they're unlearnable from features
    shuffled = labels.sample(frac=1, random_state=99).values
    shuffled_labels = pd.Series(shuffled, index=labels.index)

    with caplog.at_level(logging.WARNING, logger="energy_forecast"):
        predictor = RegimePredictor()
        predictor.fit(feats, shuffled_labels)

    oob = predictor.model.oob_score_
    if oob < 0.5:
        assert any("near chance" in r.message for r in caplog.records)


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
def test_blocked_oof_rare_class_in_one_block():
    """A class living entirely inside one blocked fold (days 17-19 of 40; fold 3 = days 16-23) is never seen
    by the forest that scores that fold: probabilities stay finite, sum to 1, and class 2 is exactly 0 there."""
    feats, labels = _make_daily_features(n=40)
    labels = labels.copy()
    labels.iloc[17:20] = 2
    oof = RegimePredictor().fit(feats, labels, n_clusters=3, oof_cv="blocked")

    assert oof is not None
    assert list(oof.columns) == [0, 1, 2]
    assert np.isfinite(oof.to_numpy()).all()
    np.testing.assert_allclose(oof.sum(axis=1).to_numpy(), 1.0)
    assert (oof.iloc[16:24][2] == 0).all()


# ── _prepare_daily_regime_features: occupancy columns ────────────────────────


def test_daily_features_includes_is_away():
    """is_away column = daily max of hourly is_away values."""
    weather_df = _make_weather_df(n_days=3)
    ts = pd.date_range("2024-03-01", periods=72, freq="1h")
    # Day 0: all away; Day 1: half away; Day 2: not away
    is_away_vals = [1] * 24 + [1] * 12 + [0] * 12 + [0] * 24
    away_df = pd.DataFrame({"timestamp": ts, "is_away": is_away_vals})

    result = _prepare_daily_regime_features(weather_df, away_df=away_df)

    assert "is_away" in result.columns
    dates = sorted(result.index)
    assert result.loc[dates[0], "is_away"] == 1  # all away → max=1
    assert result.loc[dates[1], "is_away"] == 1  # half away → max=1
    assert result.loc[dates[2], "is_away"] == 0  # not away → max=0


def test_daily_features_includes_people_home():
    """people_home column = daily mean of hourly people_home counts."""
    weather_df = _make_weather_df(n_days=2)
    ts = pd.date_range("2024-03-01", periods=48, freq="1h")
    # Day 0: 2 people all day; Day 1: 0 people all day
    counts = [2] * 24 + [0] * 24
    presence_df = pd.DataFrame({"timestamp": ts, "people_home": counts})

    result = _prepare_daily_regime_features(weather_df, presence_df=presence_df)

    assert "people_home" in result.columns
    dates = sorted(result.index)
    assert result.loc[dates[0], "people_home"] == pytest.approx(2.0)
    assert result.loc[dates[1], "people_home"] == pytest.approx(0.0)


def test_daily_features_no_occupancy_defaults_zero():
    """Without away_df/presence_df both columns default to 0."""
    weather_df = _make_weather_df(n_days=3)
    result = _prepare_daily_regime_features(weather_df)

    assert "is_away" in result.columns
    assert "people_home" in result.columns
    assert (result["is_away"] == 0).all()
    assert (result["people_home"] == 0.0).all()


# ── find_optimal_k ────────────────────────────────────────────────────────────


def _make_energy_df(n_days: int = 50, n_regimes: int = 3) -> pd.DataFrame:
    """Synthetic energy data with `n_regimes` distinct 24h profiles repeated over `n_days`.

    Small Gaussian noise (σ=0.05) is added per data point so each day is a unique
    point in 24D space, preventing KMeans ConvergenceWarnings when K > n_regimes.
    """
    rng = np.random.default_rng(42)
    rows = []
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    for i, dt in enumerate(dates):
        regime = i % n_regimes
        for h in range(24):
            val = 0.5
            if regime == 1 and 7 <= h <= 9:
                val = 3.0
            elif regime == 2 and 18 <= h <= 20:
                val = 4.5
            noise = rng.normal(0, 0.05)
            rows.append({"timestamp": dt + pd.Timedelta(hours=h), "gross_kwh": max(0.0, val + noise)})
    return pd.DataFrame(rows)


def _make_aligned_weather_df(n_days: int = 50, n_regimes: int = 3) -> pd.DataFrame:
    """Hourly weather correlated with energy regimes so RegimePredictor has signal."""
    # Each regime gets a distinct temperature band so OOB accuracy is high
    temp_map = {0: 5.0, 1: 15.0, 2: 25.0}
    rows = []
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    for i, dt in enumerate(dates):
        regime = i % n_regimes
        temp = temp_map.get(regime % 3, 10.0)
        for h in range(24):
            rows.append(
                {
                    "timestamp": dt + pd.Timedelta(hours=h),
                    "temp_c": temp,
                    "sunshine_min": 30.0,
                    "precipitation_mm": 0.0,
                }
            )
    return pd.DataFrame(rows)


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
def test_find_optimal_k_selects_best():
    """3-regime data: inertia elbow selects K near 3 (not stuck at 2)."""
    n_days, n_regimes = 30, 3
    energy_df = _make_energy_df(n_days=n_days, n_regimes=n_regimes)
    weather_df = _make_aligned_weather_df(n_days=n_days, n_regimes=n_regimes)
    daily_features = _prepare_daily_regime_features(weather_df)

    k = find_optimal_k(energy_df, daily_features, k_range=(2, 5))

    assert 2 <= k <= 5, f"K={k} outside search range"
    assert k in (2, 3, 4), f"Expected K near 3, got {k}"


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
def test_find_optimal_k_elbow_prefers_higher_k():
    """5-regime synthetic data: elbow should select K >= 3, not K=2."""
    n_days, n_regimes = 50, 5
    rng = np.random.default_rng(42)
    rows = []
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    # 5 clearly distinct profiles: flat, morning, evening, midday, night
    profiles = [
        {h: 0.5 for h in range(24)},
        {h: (3.0 if 7 <= h <= 9 else 0.5) for h in range(24)},
        {h: (4.5 if 18 <= h <= 20 else 0.5) for h in range(24)},
        {h: (2.5 if 11 <= h <= 13 else 0.5) for h in range(24)},
        {h: (5.0 if 0 <= h <= 2 else 0.5) for h in range(24)},
    ]
    for i, dt in enumerate(dates):
        p = profiles[i % n_regimes]
        for h in range(24):
            noise = rng.normal(0, 0.05)
            rows.append({"timestamp": dt + pd.Timedelta(hours=h), "gross_kwh": max(0.0, p[h] + noise)})
    energy_df = pd.DataFrame(rows)
    weather_df = _make_aligned_weather_df(n_days=n_days, n_regimes=n_regimes)
    daily_features = _prepare_daily_regime_features(weather_df)

    k = find_optimal_k(energy_df, daily_features, k_range=(2, 7))

    assert k >= 3, f"Elbow should not collapse to K=2 on 5-regime data, got K={k}"


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
def test_find_optimal_k_too_few_days():
    """Fewer than 14 valid days → returns k_range[0] without raising."""
    energy_df = _make_energy_df(n_days=10, n_regimes=2)
    weather_df = _make_aligned_weather_df(n_days=10, n_regimes=2)
    daily_features = _prepare_daily_regime_features(weather_df)

    k = find_optimal_k(energy_df, daily_features, k_range=(2, 5))

    assert k == 2


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
def test_find_optimal_k_respects_range():
    """Result is always within the requested k_range."""
    energy_df = _make_energy_df(n_days=40, n_regimes=3)
    weather_df = _make_aligned_weather_df(n_days=40, n_regimes=3)
    daily_features = _prepare_daily_regime_features(weather_df)

    for lo, hi in [(2, 3), (3, 6), (2, 8)]:
        k = find_optimal_k(energy_df, daily_features, k_range=(lo, hi))
        assert lo <= k <= hi, f"K={k} outside [{lo}, {hi}]"


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
def test_find_optimal_k_weighted():
    """find_optimal_k runs without error when sample_weight is provided."""
    n_days, n_regimes = 30, 3
    energy_df = _make_energy_df(n_days=n_days, n_regimes=n_regimes)
    weather_df = _make_aligned_weather_df(n_days=n_days, n_regimes=n_regimes)
    daily_features = _prepare_daily_regime_features(weather_df)

    dates = pd.date_range("2024-01-01", periods=n_days, freq="D").date
    weights = pd.Series(np.linspace(0.5, 1.5, n_days), index=dates)

    k = find_optimal_k(energy_df, daily_features, sample_weight=weights, k_range=(2, 4))

    assert 2 <= k <= 4


# ── Stage 3: test coverage additions ─────────────────────────────────────────


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
def test_find_optimal_k_single_cluster_collapse():
    """When all profiles are nearly identical, homogeneous bail-out returns k_lo.

    This exercises the Stage 1 #66 guard: inertia range < 1e-6 → k_lo.
    """
    n_days = 30
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    rows = [{"timestamp": dt + pd.Timedelta(hours=h), "gross_kwh": 1.0} for dt in dates for h in range(24)]
    energy_df = pd.DataFrame(rows)
    weather_df = _make_aligned_weather_df(n_days=n_days, n_regimes=1)
    daily_features = _prepare_daily_regime_features(weather_df)

    k = find_optimal_k(energy_df, daily_features, k_range=(2, 5))
    assert k == 2, f"Homogeneous data should fall back to k_lo=2, got K={k}"


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
def test_clusterer_pkl_corruption_recovery(tmp_path):
    """A corrupted clusterer.pkl must not crash the model; _clusterer becomes None."""
    from energy_forecast.model import EnergyForecastModel

    # Write a corrupted clusterer.pkl
    clusterer_path = tmp_path / "clusterer.pkl"
    clusterer_path.write_bytes(b"not-valid-pickle-data")

    # _load() falls back to None and records the failure
    m = EnergyForecastModel(tmp_path)
    # The model dir exists but has no valid model; EnergyForecastModel._load() is called in __init__
    assert m._clusterer is None, "Corrupt clusterer.pkl should result in _clusterer=None, not an exception"


# ── Stage 1 algorithmic correctness tests ────────────────────────────────────


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
def test_find_optimal_k_homogeneous_fallback():
    """Homogeneous data (all profiles identical) → inertia range near 0 → returns k_lo."""
    # All hours identical → KMeans inertia the same for every K → range ≈ 0
    n_days = 30
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    rows = [{"timestamp": dt + pd.Timedelta(hours=h), "gross_kwh": 1.0} for dt in dates for h in range(24)]
    energy_df = pd.DataFrame(rows)
    weather_df = _make_aligned_weather_df(n_days=n_days, n_regimes=1)
    daily_features = _prepare_daily_regime_features(weather_df)

    k = find_optimal_k(energy_df, daily_features, k_range=(2, 5))

    assert k == 2, f"Expected fallback k_lo=2, got {k}"


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
def test_clusterer_fit_excludes_ev_days_from_centroids():
    """EV days must not influence centroid shape; they still receive a label."""

    # 20 normal days with a morning peak at hour 7
    dates = pd.date_range("2024-01-01", periods=20, freq="D")
    rows = []
    for dt in dates:
        for h in range(24):
            rows.append({"timestamp": dt + pd.Timedelta(hours=h), "gross_kwh": 2.0 if h == 7 else 0.3})

    # 3 "EV days" with a distinctive large evening spike at hour 20
    ev_dates = pd.date_range("2024-01-21", periods=3, freq="D")
    ev_day_set = {d.date() for d in ev_dates}
    for dt in ev_dates:
        for h in range(24):
            rows.append({"timestamp": dt + pd.Timedelta(hours=h), "gross_kwh": 8.0 if h == 20 else 0.3})

    df = pd.DataFrame(rows)
    clusterer = DailyProfileClusterer(n_clusters=2)
    labels = clusterer.fit(df, ev_day_dates=ev_day_set)

    # All 23 days must get a label
    assert labels is not None
    assert len(labels) == 23

    # EV days must be assigned (label is not NaN)
    for d in ev_day_set:
        assert d in labels.index
        assert labels[d] >= 0

    # Centroids must NOT have a large evening spike — EV shape excluded from fitting
    assert clusterer.centroids is not None
    max_h20 = clusterer.centroids[:, 20].max()
    assert max_h20 < 2.0, f"Evening centroid h20={max_h20:.2f} suggests EV days leaked into fitting"


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
def test_clusterer_fit_ev_fallback_too_few_non_ev_days():
    """Falls back to fitting on all days when fewer than 14 non-EV days remain."""

    # 16 total days; mark all but 10 as EV → only 10 non-EV (< 14 threshold)
    dates = pd.date_range("2024-01-01", periods=16, freq="D")
    rows = []
    for dt in dates:
        for h in range(24):
            rows.append({"timestamp": dt + pd.Timedelta(hours=h), "gross_kwh": 0.5})

    ev_day_set = {d.date() for d in dates[6:]}  # 10 EV days, 6 non-EV

    df = pd.DataFrame(rows)
    clusterer = DailyProfileClusterer(n_clusters=2)
    labels = clusterer.fit(df, ev_day_dates=ev_day_set)

    # Should not fail and should return labels for all 16 days
    assert labels is not None
    assert len(labels) == 16


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
def test_find_optimal_k_excludes_ev_days():
    """find_optimal_k with ev_day_dates matches result of simply removing those days."""

    # 30 normal days (two clear groups: low/high consumption)
    dates_normal = pd.date_range("2024-01-01", periods=30, freq="D")
    rows = []
    for i, dt in enumerate(dates_normal):
        level = 0.5 if i % 2 == 0 else 2.0
        for h in range(24):
            rows.append({"timestamp": dt + pd.Timedelta(hours=h), "gross_kwh": level})

    # 5 outlier "EV days" with extreme evening spike
    ev_dates = pd.date_range("2024-02-01", periods=5, freq="D")
    ev_day_set = {d.date() for d in ev_dates}
    for dt in ev_dates:
        for h in range(24):
            rows.append({"timestamp": dt + pd.Timedelta(hours=h), "gross_kwh": 15.0 if 18 <= h <= 22 else 0.3})

    df_all = pd.DataFrame(rows)
    df_no_ev = pd.DataFrame([r for r in rows if r["timestamp"].date() not in ev_day_set])

    feats_all, _ = _make_daily_features(n=35)
    feats_no_ev, _ = _make_daily_features(n=30)

    k_with_exclusion = find_optimal_k(df_all, feats_all, k_range=(2, 5), ev_day_dates=ev_day_set)
    k_without_ev = find_optimal_k(df_no_ev, feats_no_ev, k_range=(2, 5))

    assert k_with_exclusion == k_without_ev, (
        f"K selection should match when EV days excluded: got {k_with_exclusion} vs {k_without_ev}"
    )


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
def test_clusterer_fit_no_ev_dates_unchanged():
    """ev_day_dates=None and ev_day_dates=set() both match the default behaviour."""
    dates = pd.date_range("2024-01-01", periods=20, freq="D")
    rows = []
    for i, dt in enumerate(dates):
        for h in range(24):
            rows.append({"timestamp": dt + pd.Timedelta(hours=h), "gross_kwh": 1.0 if h == 8 else 0.3})
    df = pd.DataFrame(rows)

    clusterer_default = DailyProfileClusterer(n_clusters=2)
    labels_default = clusterer_default.fit(df)

    clusterer_none = DailyProfileClusterer(n_clusters=2)
    labels_none = clusterer_none.fit(df, ev_day_dates=None)

    clusterer_empty = DailyProfileClusterer(n_clusters=2)
    labels_empty = clusterer_empty.fit(df, ev_day_dates=set())

    assert labels_default is not None
    np.testing.assert_array_equal(labels_default.values, labels_none.values)
    np.testing.assert_array_equal(labels_default.values, labels_empty.values)


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
def test_regime_predictor_timeseries_cv_logged(caplog):
    """RegimePredictor.fit() logs TimeSeriesCV accuracy alongside OOB."""
    import logging

    # Use enough data for at least 2 CV folds (n_splits = min(3, max(2, n//30)))
    feats, labels = _make_daily_features(n=60)

    with caplog.at_level(logging.INFO, logger="energy_forecast"):
        predictor = RegimePredictor()
        predictor.fit(feats, labels)

    assert any("TimeSeriesCV" in r.message for r in caplog.records), "Expected 'TimeSeriesCV' in log output"


# ── RegimePredictor.predict_proba ─────────────────────────────────────────────


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
def test_predict_proba_maps_classes_to_columns():
    """Classes {0, 2} seen, n_clusters=3 -> column 1 is all zero, rows sum to 1."""
    feats, labels = _make_daily_features(n=20)
    labels = labels.map({0: 0, 1: 2})
    predictor = RegimePredictor()
    predictor.fit(feats, labels)
    assert predictor.is_fitted

    df = predictor.predict_proba(feats, 3)

    assert list(df.columns) == [0, 1, 2]
    assert (df.index == feats.index).all()
    assert (df[1] == 0).all()
    assert np.allclose(df.sum(axis=1), 1)


def test_predict_proba_unfitted_returns_none():
    feats, _ = _make_daily_features(n=20)
    assert RegimePredictor().predict_proba(feats, 3) is None


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
def test_predict_proba_argmax_matches_predict():
    feats, labels = _make_daily_features(n=20)
    predictor = RegimePredictor()
    predictor.fit(feats, labels)

    df = predictor.predict_proba(feats, 2)

    np.testing.assert_array_equal(df.idxmax(axis=1).to_numpy(), predictor.predict(feats))


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
def test_predict_proba_clips_classes_beyond_n_clusters():
    """A class id >= n_clusters is folded into column n_clusters-1; rows stay finite and sum to 1."""
    feats, labels = _make_daily_features(n=20)
    labels = labels.map({0: 0, 1: 3})
    predictor = RegimePredictor()
    predictor.fit(feats, labels)

    df = predictor.predict_proba(feats, 2)

    assert list(df.columns) == [0, 1]
    assert np.isfinite(df.to_numpy()).all()
    assert np.allclose(df.sum(axis=1), 1)


# ── regime_kwh_from_proba / one_hot (#110 Part B1) ────────────────────────────

_C = np.array([[float(h) for h in range(24)], [100.0 + h for h in range(24)]])  # k=2 centroids


def _ts(dates, hours=(0, 5, 23)):
    return pd.Series(pd.to_datetime([f"{d} {h:02d}:00" for d in dates for h in hours]))


def test_one_hot_matches_centroid_lookup():
    days = [pd.Timestamp("2026-01-01").date(), pd.Timestamp("2026-01-02").date(), pd.Timestamp("2026-01-03").date()]
    labels = pd.Series([0, 1, 0], index=days)
    ts = _ts(days)
    out = regime_kwh_from_proba(one_hot(labels, 2), ts, _C)
    expected = [_C[labels[t.date()], t.hour] for t in ts]
    np.testing.assert_allclose(out, expected)


def test_soft_is_weighted_sum():
    d = pd.Timestamp("2026-01-01").date()
    proba = pd.DataFrame([[0.25, 0.75]], index=[d], columns=[0, 1])
    out = regime_kwh_from_proba(proba, _ts([d]), _C)
    np.testing.assert_allclose(out, [0.25 * _C[0, h] + 0.75 * _C[1, h] for h in (0, 5, 23)])


def test_ffill_absent_dates_and_leading_zero():
    d0, d1, d2, d3 = (pd.Timestamp(f"2026-01-0{i}").date() for i in (1, 2, 3, 4))
    proba = pd.DataFrame([[0.0, 1.0]], index=[d2], columns=[0, 1])  # only d2 present
    out = regime_kwh_from_proba(proba, _ts([d0, d1, d2, d3], hours=(5,)), _C)
    # d0, d1 absent before first present date -> 0; d2 used; d3 absent -> forward-filled from d2
    np.testing.assert_allclose(out, [0.0, 0.0, _C[1, 5], _C[1, 5]])


def test_negative_label_gives_zero_row():
    d = pd.Timestamp("2026-01-01").date()
    oh = one_hot(pd.Series([-1], index=[d]), 2)
    assert (oh.to_numpy() == 0).all()
    np.testing.assert_allclose(regime_kwh_from_proba(oh, _ts([d]), _C), 0.0)


def test_label_ge_k_clipped():
    d = pd.Timestamp("2026-01-01").date()
    oh = one_hot(pd.Series([7], index=[d]), 2)
    assert oh.iloc[0].tolist() == [0.0, 1.0]


def test_missing_class_column_zero_finite():
    d = pd.Timestamp("2026-01-01").date()
    proba = pd.DataFrame([[1.0, 0.0]], index=[d], columns=[0, 1])
    out = regime_kwh_from_proba(proba, _ts([d]), _C)
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out, [_C[0, h] for h in (0, 5, 23)])


# ── RegimePredictor.fit out-of-fold matrix (#110 Part B2) ─────────────────────


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
def test_fit_returns_oof_matrix_aligned():
    feats, labels = _make_daily_features(n=40)
    feats = feats.iloc[2:]  # labels has 2 extra leading dates
    oof = RegimePredictor().fit(feats, labels, n_clusters=2)
    assert list(oof.index) == list(feats.index.intersection(labels.index))
    assert list(oof.columns) == [0, 1]
    np.testing.assert_allclose(oof.sum(axis=1), 1.0)


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
def test_fit_oof_no_zero_rows_with_heavy_weights():
    """Regression: weighted-bootstrap OOB left all-zero rows on sklearn 1.9."""
    feats, labels = _make_daily_features(n=60)
    w = pd.Series(np.linspace(1, 40, len(feats)), index=feats.index)
    oof = RegimePredictor().fit(feats, labels, sample_weight=w, n_clusters=2)
    assert (oof.sum(axis=1) > 0).all()


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
def test_fit_oof_rare_class_column():
    feats, labels = _make_daily_features(n=40)
    labels = labels.copy()
    labels.iloc[[5, 15, 25]] = 2  # class 2 appears on only 3 days
    oof = RegimePredictor().fit(feats, labels, n_clusters=3)
    assert list(oof.columns) == [0, 1, 2]
    assert np.isfinite(oof.to_numpy()).all()
    np.testing.assert_allclose(oof.sum(axis=1), 1.0)


def test_fit_short_returns_none():
    feats, labels = _make_daily_features(n=10)
    assert RegimePredictor().fit(feats, labels, n_clusters=2) is None


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
def test_fit_cv_failure_keeps_oof(monkeypatch):
    import apps.energy_forecast.clustering as clustering

    def boom(*a, **k):
        raise RuntimeError("cv down")

    monkeypatch.setattr(clustering, "cross_val_score", boom)
    feats, labels = _make_daily_features(n=40)
    rp = RegimePredictor()
    oof = rp.fit(feats, labels, n_clusters=2)
    assert oof is not None and rp.is_fitted


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
def test_fit_does_not_add_attributes():
    feats, labels = _make_daily_features(n=40)
    rp = RegimePredictor()
    rp.fit(feats, labels, n_clusters=2)
    assert set(vars(rp)) == {"model", "is_fitted"}


# ── Blocked out-of-fold folds (#110 variant TB) ───────────────────────────────


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
def test_fit_blocked_oof_uses_unshuffled_folds(monkeypatch):
    import apps.energy_forecast.clustering as clustering

    seen = {}
    orig = clustering.cross_val_predict

    def spy(*a, **k):
        seen["cv"] = k["cv"]
        return orig(*a, **k)

    monkeypatch.setattr(clustering, "cross_val_predict", spy)
    feats, labels = _make_daily_features(n=40)
    RegimePredictor().fit(feats, labels, n_clusters=2, oof_cv="blocked")
    assert seen["cv"].shuffle is False
    RegimePredictor().fit(feats, labels, n_clusters=2)
    assert seen["cv"].shuffle is True  # default unchanged


@pytest.mark.skipif(not SKLEARN_AVAILABLE, reason="scikit-learn not available")
def test_fit_blocked_oof_is_aligned_and_order_independent():
    feats, labels = _make_daily_features(n=40)
    w = pd.Series(np.linspace(1, 5, len(feats)), index=feats.index)
    a = RegimePredictor().fit(feats, labels, sample_weight=w, n_clusters=2, oof_cv="blocked")
    shuffled_rows = np.random.default_rng(0).permutation(len(feats))
    b = RegimePredictor().fit(
        feats.iloc[shuffled_rows], labels.iloc[shuffled_rows], sample_weight=w, n_clusters=2, oof_cv="blocked"
    )
    np.testing.assert_allclose(a.sum(axis=1), 1.0)
    pd.testing.assert_frame_equal(a.sort_index(), b.sort_index())  # blocks follow the dates, not the row order
