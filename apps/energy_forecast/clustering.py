"""Optional Daily Regime Clustering and Prediction.

This module clusters historical 24-hour energy consumption profiles into $K$
typical 'regimes' (e.g., Workday, Weekend, High-Heating) and provides a
secondary model to predict tomorrow's regime from weather and calendar.

Designed as an optional dependency: if scikit-learn is missing, it falls back
gracefully to a no-op implementation.
"""

from __future__ import annotations

import logging
from typing import Any

try:
    import numpy as np
    import pandas as pd
except ImportError:  # the app reports it in the setup status
    np = pd = None

_LOGGER = logging.getLogger("energy_forecast")

try:
    from sklearn.cluster import KMeans
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_predict, cross_val_score

    SKLEARN_AVAILABLE = True
except ImportError as exc:
    SKLEARN_AVAILABLE = False
    _LOGGER.warning(
        "scikit-learn not found (import error: %s). Daily Regime Clustering will be disabled. "
        "On aarch64/Alpine, move scikit-learn to python_packages in the add-on config instead of init_commands — "
        "the HA musllinux wheel index is needed for musl-compatible builds.",
        exc,
    )


class DailyProfileClusterer:
    """Clusters historical 24h consumption profiles into typical regimes."""

    def __init__(self, n_clusters: int = 5):
        self.n_clusters = n_clusters
        self.centroids: np.ndarray | None = None
        self.is_fitted = False

    def fit(
        self,
        df: pd.DataFrame,
        sample_weight: pd.Series | None = None,
        ev_day_dates: set | None = None,
    ) -> pd.Series | None:
        """Find clusters in hourly energy data.

        Args:
            df: DataFrame with 'timestamp' and 'gross_kwh'.
            sample_weight: Accepted but ignored — KMeans runs unweighted to avoid
                exponential decay distorting cluster geometry. Kept for API compatibility.
            ev_day_dates: Optional set of dates (datetime.date) that contain EV charging
                sessions. These days are excluded from centroid fitting so that the
                evening-peaked EV residual shape does not distort thermal/behavioural
                clusters. EV days are still assigned to their nearest centroid afterward
                so that every day gets a valid regime label.

        Returns:
            A Series of cluster labels indexed by date, or None if failed.
        """
        if not SKLEARN_AVAILABLE or df.empty:
            return None

        try:
            # 1. Reshape to daily profiles
            daily = df.copy()
            daily["date"] = daily["timestamp"].dt.date
            daily["hour"] = daily["timestamp"].dt.hour

            # Filter days with too much missing data
            daily_counts = daily.groupby("date")["gross_kwh"].count()
            valid_days = daily_counts[daily_counts >= 18].index
            if len(valid_days) < 14:  # Minimum 2 weeks for meaningful clustering
                _LOGGER.info(f"Not enough history for clustering ({len(valid_days)}/14 days).")
                return None

            pivoted = daily[daily["date"].isin(valid_days)].pivot(index="date", columns="hour", values="gross_kwh")

            # Interpolate to fill missing hours (up to 6 per day)
            pivoted = pivoted.reindex(columns=range(24)).interpolate(axis=1, limit=6).ffill(axis=1).bfill(axis=1)

            # 2. Determine which days to fit on (exclude EV days from centroid learning)
            ev_set = ev_day_dates or set()
            fit_index = [d for d in pivoted.index if d not in ev_set]
            ev_excluded = len(pivoted) - len(fit_index)

            if ev_excluded > 0 and len(fit_index) < 14:
                _LOGGER.info(
                    "Clustering: only %d non-EV days (< 14); including all %d days for fitting.",
                    len(fit_index),
                    len(pivoted),
                )
                fit_index = list(pivoted.index)
                ev_excluded = 0

            if ev_excluded > 0:
                _LOGGER.info("Clustering: excluding %d EV days from centroid fitting.", ev_excluded)

            piv_fit = pivoted.loc[fit_index]

            # 3. Fit KMeans on non-EV days only (unweighted — exponential weights distort geometry)
            n = min(self.n_clusters, len(piv_fit))
            km = KMeans(n_clusters=n, random_state=42, n_init=10)
            km.fit(piv_fit)

            self.centroids = km.cluster_centers_
            self.is_fitted = True

            # 4. Assign ALL valid days (including EV days) to their nearest centroid
            all_labels = km.predict(pivoted)

            _LOGGER.info(f"Regime Clustering: Identified {n} profiles from {len(piv_fit)} days.")
            return pd.Series(all_labels, index=pivoted.index)

        except Exception as e:
            _LOGGER.error(f"Regime Clustering failed: {e}")
            return None

    def get_centroid(self, cluster_id: int) -> np.ndarray:
        """Return the 24h profile for a given cluster."""
        if self.centroids is not None and 0 <= cluster_id < len(self.centroids):
            return self.centroids[cluster_id]
        return np.zeros(24)


class RegimePredictor:
    """Predicts which cluster tomorrow belongs to using daily weather/calendar."""

    last_error: str | None = None  # why the last predict / predict_proba failed; class default for old pickles

    def __init__(self):
        self.model: Any = None
        self.is_fitted = False

    def fit(
        self,
        daily_features: pd.DataFrame,
        labels: pd.Series,
        sample_weight: pd.Series | None = None,
        verbose: bool = True,
        n_clusters: int | None = None,
        oof_cv: str = "shuffled",
    ) -> pd.DataFrame | None:
        """Train the regime classifier.

        Args:
            daily_features: DataFrame indexed by date with weather/calendar features.
            labels: Series of cluster IDs indexed by date.
            sample_weight: Optional Series of daily weights indexed by date.
            n_clusters: Column count of the returned matrix (default ``max(labels) + 1``).
            oof_cv: ``"shuffled"`` (default) or ``"blocked"``. Blocked uses contiguous, unshuffled date folds so a
                day's neighbours stay in the same fold, which is closer to scoring a day the forest never saw.

        Returns:
            The 5-fold out-of-fold class-probability matrix (index = dates used for
            training, columns ``range(n_clusters)``, classes never seen give 0), or
            None if training was skipped or the out-of-fold step failed.
        """
        if not SKLEARN_AVAILABLE:
            return None

        oof: pd.DataFrame | None = None
        try:
            # Ensure indices match
            common_idx = daily_features.index.intersection(labels.index)
            X = daily_features.loc[common_idx]
            y = labels.loc[common_idx]

            fit_kwargs = {}
            if sample_weight is not None:
                mean_w = sample_weight.mean() if len(sample_weight) > 0 else 1.0
                w = sample_weight.reindex(common_idx).fillna(mean_w).values
                if np.isfinite(w).all() and w.sum() > 0:
                    fit_kwargs["sample_weight"] = w

            if len(X) < 14:
                return None

            self.model = RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                max_depth=6,
                min_samples_leaf=3,
                oob_score=True,
            )
            self.model.fit(X, y, **fit_kwargs)
            self.is_fitted = True

            oof = self._out_of_fold_proba(
                X, y, fit_kwargs, n_clusters if n_clusters is not None else int(y.max()) + 1, oof_cv
            )

            train_acc = self.model.score(X, y)
            oob_acc = self.model.oob_score_

            # TimeSeriesSplit CV measures forward-generalization (OOB alone
            # uses bootstrap which ignores temporal ordering).
            n_splits = min(3, max(2, len(X) // 30))
            tscv = TimeSeriesSplit(n_splits=n_splits)
            clf_proto = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=6, min_samples_leaf=3)
            tscv_scores = cross_val_score(clf_proto, X, y, cv=tscv, scoring="accuracy")
            if verbose:
                dist = y.value_counts(normalize=True).sort_index()
                dist_str = ", ".join(f"{k}: {v:.0%}" for k, v in dist.items())
                _LOGGER.info(
                    "Regime Predictor trained — train acc: %.2f, OOB=%.2f, "
                    "TimeSeriesCV=%.2f±%.2f (n=%d, k=%d) | class dist: %s",
                    train_acc,
                    oob_acc,
                    tscv_scores.mean(),
                    tscv_scores.std(),
                    len(X),
                    len(y.unique()),
                    dist_str,
                )
            if tscv_scores.mean() < 0.5:
                _LOGGER.warning(
                    "Regime Predictor TimeSeriesCV accuracy %.2f is near chance — regime signal "
                    "may be unreliable. More training history needed.",
                    tscv_scores.mean(),
                )

            return oof

        except Exception as e:
            _LOGGER.error(f"Regime Predictor training failed: {e}")
            return oof  # keep the out-of-fold matrix if only the later CV diagnostics failed

    @staticmethod
    def _out_of_fold_proba(
        X: pd.DataFrame, y: pd.Series, fit_kwargs: dict, n_clusters: int, oof_cv: str = "shuffled"
    ) -> pd.DataFrame | None:
        """5-fold out-of-fold class probabilities (a day is never scored by a forest that saw its label)."""
        try:
            order = np.argsort(X.index.to_numpy(), kind="stable") if oof_cv == "blocked" else np.arange(len(X))
            Xo, yo = X.iloc[order], y.iloc[order]
            params = {k: np.asarray(v)[order] for k, v in fit_kwargs.items()}
            cv = KFold(5) if oof_cv == "blocked" else KFold(5, shuffle=True, random_state=42)
            clf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=6, min_samples_leaf=3)
            raw = cross_val_predict(clf, Xo, yo, cv=cv, method="predict_proba", params=params or None)
            out = np.zeros((len(Xo), n_clusters), dtype=float)
            for j, cls in enumerate(np.unique(yo)):
                out[:, min(max(int(cls), 0), n_clusters - 1)] += raw[:, j]
            return pd.DataFrame(out, index=Xo.index, columns=range(n_clusters)).reindex(X.index)
        except Exception as e:
            _LOGGER.warning(f"Regime out-of-fold probabilities failed: {e}")
            return None

    def predict(self, daily_features: pd.DataFrame) -> np.ndarray:
        """Predict cluster IDs for the given daily features."""
        if not self.is_fitted or self.model is None:
            return np.full(len(daily_features), -1, dtype=int)

        try:
            return self.model.predict(daily_features)
        except Exception as e:
            _LOGGER.error(f"Regime Prediction failed: {e}")
            self.last_error = f"{type(e).__name__}: {e}"
            return np.full(len(daily_features), -1, dtype=int)

    def predict_proba(self, daily_features: pd.DataFrame, n_clusters: int) -> pd.DataFrame | None:
        """Class probabilities as a DataFrame with columns ``range(n_clusters)``.

        Classes the forest never saw get probability 0. Classes >= n_clusters
        are clipped to n_clusters - 1 (as ``np.clip`` does for hard labels), so
        rows still sum to 1. Returns None if unfitted or on any failure.
        """
        if not self.is_fitted or self.model is None:
            return None

        try:
            raw = self.model.predict_proba(daily_features)
            out = np.zeros((len(daily_features), n_clusters), dtype=float)
            for j, cls in enumerate(self.model.classes_):
                col = min(max(int(cls), 0), n_clusters - 1)
                out[:, col] += raw[:, j]
            return pd.DataFrame(out, index=daily_features.index, columns=range(n_clusters))
        except Exception as e:
            _LOGGER.warning(f"Regime predict_proba failed: {e}")
            self.last_error = f"{type(e).__name__}: {e}"
            return None


def one_hot(labels: pd.Series, k: int) -> pd.DataFrame:
    """One-hot probability matrix (columns ``range(k)``) from daily integer labels.

    Labels < 0 give an all-zero row (``regime_kwh`` 0, as the old lookup did).
    Labels >= k are clipped to k - 1 (as ``np.clip`` did).
    """
    arr = labels.to_numpy().astype(int)
    out = np.zeros((len(arr), k), dtype=float)
    valid = arr >= 0
    out[np.flatnonzero(valid), np.clip(arr[valid], 0, k - 1)] = 1.0
    return pd.DataFrame(out, index=labels.index, columns=range(k))


def regime_kwh_from_proba(proba: pd.DataFrame, timestamps: pd.Series, centroids: np.ndarray) -> np.ndarray:
    """Hourly ``regime_kwh``: per-day class probabilities x centroid profile, summed over classes.

    ``proba`` is indexed by ``datetime.date`` with columns ``0..k-1``. It is reindexed
    to each timestamp's date; dates *absent* from the index are forward-filled in
    timestamp order (leading ones give 0). Rows present, including all-zero rows,
    are used as-is. One value is returned per timestamp.
    """
    k = centroids.shape[0]
    ts = pd.to_datetime(timestamps)
    dates = ts.dt.date.to_numpy()
    p = proba.reindex(columns=range(k), fill_value=0.0).reindex(dates).ffill().fillna(0.0)
    hours = ts.dt.hour.to_numpy()
    return (p.to_numpy() * centroids[:, hours].T).sum(axis=1)


def find_optimal_k(
    energy_df: pd.DataFrame,
    daily_features: pd.DataFrame,
    sample_weight: pd.Series | None = None,
    k_range: tuple = (2, 8),
    ev_day_dates: set | None = None,
) -> int:
    """Return K ∈ k_range selected by the inertia elbow (second derivative).

    Algorithm
    ---------
    1. Fit KMeans at each K in k_range; record within-cluster inertia.
    2. Normalize inertias to [0, 1] by (i - min) / (max - min).
       Bail-out: if max - min < 1e-6 (all K values nearly identical, data is
       homogeneous), return k_range[0] immediately with a WARNING.
    3. Apply 3-point smoothing (rolling average on interior points) to reduce
       noise before computing the discrete second derivative.
    4. Compute d²inertia/dK² at each interior K. Gather all K whose d2 is
       within 10 % of the global max — the "tolerance band". Among those
       candidates, prefer the lowest K (parsimony tie-breaker).
    5. Log the selected K.

    Falls back to k_range[0] on insufficient data (< 14 valid days) or if
    scikit-learn is unavailable.
    """
    if not SKLEARN_AVAILABLE or energy_df.empty:
        return k_range[0]

    try:
        # Pivot energy_df to daily 24h profiles (mirrors DailyProfileClusterer.fit logic)
        daily = energy_df.copy()
        daily["date"] = daily["timestamp"].dt.date
        daily["hour"] = daily["timestamp"].dt.hour
        counts = daily.groupby("date")["hour"].count()
        valid_days = counts[counts >= 22].index
        if len(valid_days) < 14:
            _LOGGER.info(
                "Auto-K: not enough history (%d/14 days) — using K=%d.",
                len(valid_days),
                k_range[0],
            )
            return k_range[0]

        # Exclude EV days from inertia computation so EV session timing does not
        # inflate the apparent number of meaningful clusters.
        if ev_day_dates:
            fit_days = [d for d in valid_days if d not in ev_day_dates]
            if len(fit_days) >= 14:
                valid_days = fit_days
            else:
                _LOGGER.info(
                    "Auto-K: only %d non-EV days (< 14); including all days for K selection.",
                    len(fit_days),
                )

        pivoted = daily[daily["date"].isin(valid_days)].pivot(index="date", columns="hour", values="gross_kwh")
        pivoted = pivoted.reindex(columns=range(24)).interpolate(axis=1).ffill(axis=1).bfill(axis=1)

        k_lo, k_hi = k_range
        k_max = min(k_hi, len(pivoted))
        k_values = list(range(k_lo, k_max + 1))

        # Edge case: only one candidate → return it directly
        if len(k_values) == 1:
            return k_values[0]

        # First pass: collect inertias for all K (unweighted — weights distort geometry)
        raw_inertias: dict[int, float] = {}
        for k in k_values:
            try:
                km = KMeans(n_clusters=k, random_state=42, n_init=10)
                km.fit(pivoted)
                raw_inertias[k] = float(km.inertia_)
            except Exception as e:
                _LOGGER.debug("Auto-K: K=%d fit failed: %s", k, e)

        if not raw_inertias:
            return k_lo

        # Normalize inertias to 0-1 range; bail out if data is homogeneous
        # (range < 1e-6 means all K values look identical — elbow is arbitrary)
        min_i, max_i = min(raw_inertias.values()), max(raw_inertias.values())
        if max_i - min_i < 1e-6:
            _LOGGER.warning(
                "Auto-K: inertia range %.2e — data too homogeneous, falling back to K=%d",
                max_i - min_i,
                k_lo,
            )
            return k_lo
        inertias = {k: (i - min_i) / (max_i - min_i) for k, i in raw_inertias.items()}

        # Smooth inertias slightly (rolling average)
        sorted_k = sorted(inertias.keys())
        smoothed = {k: inertias[k] for k in sorted_k}
        if len(sorted_k) > 3:
            for i in range(1, len(sorted_k) - 1):
                smoothed[sorted_k[i]] = (
                    inertias[sorted_k[i - 1]] + inertias[sorted_k[i]] + inertias[sorted_k[i + 1]]
                ) / 3

        # Second pass: compute d2 and track potential K candidates
        candidates = []
        best_d2 = -np.inf

        # Compute d2
        for i in range(1, len(sorted_k) - 1):
            k_prev, k_cur, k_next = sorted_k[i - 1], sorted_k[i], sorted_k[i + 1]
            d2 = smoothed[k_prev] - 2 * smoothed[k_cur] + smoothed[k_next]
            if d2 > best_d2:
                best_d2 = d2
            candidates.append((k_cur, d2))

        # Select candidates within 10% of best_d2; take the first (lowest K) on ties
        best_candidates = [k for k, d2 in candidates if d2 >= best_d2 * 0.9]
        selected_k = best_candidates[0]

        _LOGGER.info("Auto-K: inertia elbow selected K=%d.", selected_k)

        return selected_k

    except Exception as e:
        _LOGGER.error("Auto-K selection failed: %s — using K=%d.", e, k_range[0])
        return k_range[0]
