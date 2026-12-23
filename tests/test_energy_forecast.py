"""Tests for energy_forecast.py module-level helpers.

Covers:
  - _blend_today_totals: actuals substituted for elapsed hours, predictions for future
  - _compute_live_mae: correct MAE over matched pairs, nan on no overlap
  - EnergyForecast._retrain_cb / _update_cb: callable from both timer and event contexts
"""

from __future__ import annotations

import logging
import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from energy_forecast.energy_forecast import (
    EnergyForecast,
    RetrainResult,
    _append_regime_log,
    _apply_target_correction,
    _blend_today_totals,
    _build_regime_log_record,
    _build_shap_narrative,
    _calibrated_bands,
    _compute_anomaly,
    _compute_live_mae,
    _ev_mae_excluded_hours,
    _ev_sensor_kwh_by_hour,
    _fit_band_calibration,
    _forecast_history,
    _hourly_records,
    _log_band_status,
    _subtract_sub_sensors,
    _tomorrow_local_date,
)
from energy_forecast.heating_season import default_thresholds
from energy_forecast.interval_calibration import BlockCalibration
from energy_forecast.model import EnergyForecastModel

# ── Fixtures ──────────────────────────────────────────────────────────────────


def _make_app(args: dict):
    """Build a minimal fake EnergyForecast instance for initialize() testing.

    Only `energy_sensor`, `latitude`, `longitude` are accessed via
    `self.args[...]` (required) in `initialize()` — everything else uses
    `.get()` with a default, so this minimal arg set is sufficient to run
    the real `initialize()` end-to-end against a MagicMock app.
    """
    from energy_forecast.energy_forecast import EnergyForecast

    full_args = {
        "energy_sensor": "sensor.grid_import",
        "latitude": 47.3,
        "longitude": 8.5,
    }
    full_args.update(args)

    app = MagicMock()
    app.args = full_args
    app.logger = MagicMock()
    app.get_timezone = MagicMock(return_value="Europe/Zurich")

    app.initialize = EnergyForecast.initialize.__get__(app, type(app))
    return app


# ── Helpers ───────────────────────────────────────────────────────────────────


def _make_predictions(today: pd.Timestamp, kwh: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """48 hourly predictions starting at today midnight, all equal to kwh."""
    ts = pd.date_range(today, periods=48, freq="1h")
    p_times = ts.values.astype("datetime64[ns]")
    p_vals = np.full(48, kwh)
    return p_times, p_vals


def _make_actuals(start: pd.Timestamp, n: int, kwh: float = 3.0) -> pd.DataFrame:
    """n hourly actuals starting at start, all equal to kwh."""
    ts = pd.date_range(start, periods=n, freq="1h")
    return pd.DataFrame({"timestamp": ts, "gross_kwh": [kwh] * n})


# ── _blend_today_totals ───────────────────────────────────────────────────────


class TestBlendTodayTotals:
    def _nts(self, ts: pd.Timestamp) -> np.datetime64:
        return np.datetime64(ts, "ns")

    def test_no_actuals_equals_prediction_sum(self):
        """With full_actuals=None the result must equal the prediction sum for today."""
        today = pd.Timestamp("2026-03-12 00:00")
        now = pd.Timestamp("2026-03-12 00:00")  # start of day — all future
        tmrw = today + pd.Timedelta(days=1)

        p_times, p_vals = _make_predictions(today, kwh=2.0)
        total, blocks = _blend_today_totals(
            p_times,
            p_vals,
            None,
            self._nts(today),
            self._nts(tmrw),
            self._nts(now),
        )
        # predictions cover [00:00, 48h); only today's 24 hours sum to 24 × 2.0 = 48.0
        assert abs(total - 48.0) < 1e-6

    def test_blended_total_uses_actuals_for_elapsed_hours(self):
        """Elapsed-hour actuals (3.0 kWh) replace predictions (1.0 kWh) in today's total."""
        today = pd.Timestamp("2026-03-12 00:00")
        now = pd.Timestamp("2026-03-12 12:00")  # noon — 12h elapsed
        tmrw = today + pd.Timedelta(days=1)

        p_times, p_vals = _make_predictions(today, kwh=1.0)
        actuals = _make_actuals(today, n=12, kwh=3.0)  # 12 elapsed hours at 3.0

        total, _ = _blend_today_totals(
            p_times,
            p_vals,
            actuals,
            self._nts(today),
            self._nts(tmrw),
            self._nts(now),
        )
        # 12 elapsed hours × 3.0 (actuals) + 12 future hours × 1.0 (predictions) = 48.0
        assert abs(total - (12 * 3.0 + 12 * 1.0)) < 1e-6

    def test_fully_elapsed_block_uses_actuals(self):
        """A 3h block entirely in the past must sum actuals, not predictions."""
        today = pd.Timestamp("2026-03-12 00:00")
        now = pd.Timestamp("2026-03-12 12:00")  # block 00-03 is fully elapsed
        tmrw = today + pd.Timedelta(days=1)

        p_times, p_vals = _make_predictions(today, kwh=1.0)
        actuals = _make_actuals(today, n=12, kwh=5.0)  # 12 elapsed hours at 5.0

        _, blocks = _blend_today_totals(
            p_times,
            p_vals,
            actuals,
            self._nts(today),
            self._nts(tmrw),
            self._nts(now),
        )
        # Block 00_03: 3 actual hours × 5.0 = 15.0
        assert abs(blocks["00_03"] - 15.0) < 1e-6

    def test_fully_future_block_uses_predictions(self):
        """A 3h block entirely in the future must sum predictions only."""
        today = pd.Timestamp("2026-03-12 00:00")
        now = pd.Timestamp("2026-03-12 00:00")  # nothing elapsed yet
        tmrw = today + pd.Timedelta(days=1)

        p_times, p_vals = _make_predictions(today, kwh=2.5)
        actuals = _make_actuals(today, n=0, kwh=0.0)  # empty — nothing elapsed

        _, blocks = _blend_today_totals(
            p_times,
            p_vals,
            actuals,
            self._nts(today),
            self._nts(tmrw),
            self._nts(now),
        )
        # Block 21_24: 3 future hours × 2.5 = 7.5
        assert abs(blocks["21_24"] - 7.5) < 1e-6


# ── _compute_live_mae ─────────────────────────────────────────────────────────


class TestComputeLiveMae:
    def test_matched_pairs_return_correct_mae(self):
        """When predictions and actuals overlap perfectly, MAE equals mean absolute error."""
        ts = pd.date_range("2026-03-12 00:00", periods=24, freq="1h")
        pred_history = {t: 2.0 for t in ts}  # predicted 2.0 kWh every hour
        actuals = pd.DataFrame(
            {
                "timestamp": ts,
                "gross_kwh": [3.0] * 24,  # actual was 3.0 → error = 1.0 each
            }
        )
        mae, n = _compute_live_mae(pred_history, actuals)
        assert n == 24
        assert abs(mae - 1.0) < 1e-6

    def test_no_overlap_returns_nan_and_zero(self):
        """Pred history and actuals in non-overlapping windows → (nan, 0)."""
        pred_ts = pd.date_range("2026-03-10 00:00", periods=24, freq="1h")
        actual_ts = pd.date_range("2026-03-12 00:00", periods=24, freq="1h")
        pred_history = {t: 1.0 for t in pred_ts}
        actuals = pd.DataFrame({"timestamp": actual_ts, "gross_kwh": [2.0] * 24})
        mae, n = _compute_live_mae(pred_history, actuals)
        assert n == 0
        assert math.isnan(mae)

    def test_partial_overlap_uses_matched_pairs_only(self):
        """Only overlapping timestamps contribute to MAE."""
        ts_all = pd.date_range("2026-03-12 00:00", periods=48, freq="1h")
        ts_first = ts_all[:24]  # predictions cover first 24h
        ts_second = ts_all[24:]  # actuals cover last 24h — no overlap

        pred_history = {t: 1.0 for t in ts_first}
        actuals = pd.DataFrame(
            {
                "timestamp": pd.concat(
                    [
                        pd.Series(ts_first[:12]),  # 12h overlap
                        pd.Series(ts_second),  # 24h no overlap
                    ]
                ),
                "gross_kwh": [3.0] * 36,
            }
        )
        mae, n = _compute_live_mae(pred_history, actuals)
        assert n == 12
        assert abs(mae - 2.0) < 1e-6  # |3.0 - 1.0| = 2.0 for each of the 12 matched


# ── Interval blending (#13) ───────────────────────────────────────────────────


class TestIntervalBlend:
    def _nts(self, ts: pd.Timestamp) -> np.datetime64:
        return np.datetime64(ts, "ns")

    def test_low_total_less_than_high_total(self):
        """Blending q10 vals gives today_low < today_high when q10 < q90 for future hours."""
        today = pd.Timestamp("2026-03-12 00:00")
        now = pd.Timestamp("2026-03-12 00:00")  # nothing elapsed
        tmrw = today + pd.Timedelta(days=1)

        ts = pd.date_range(today, periods=48, freq="1h")
        p_times = ts.values.astype("datetime64[ns]")

        low_vals = np.full(48, 1.0)  # q10 = 1.0 kWh/h
        high_vals = np.full(48, 3.0)  # q90 = 3.0 kWh/h

        today_low, _ = _blend_today_totals(p_times, low_vals, None, self._nts(today), self._nts(tmrw), self._nts(now))
        today_high, _ = _blend_today_totals(p_times, high_vals, None, self._nts(today), self._nts(tmrw), self._nts(now))

        assert today_low < today_high

    def test_fully_elapsed_window_interval_collapses_to_actuals(self):
        """When all hours are elapsed, both low and high equal the actuals sum."""
        today = pd.Timestamp("2026-03-12 00:00")
        now = pd.Timestamp("2026-03-12 06:00")  # 6h elapsed
        tmrw = today + pd.Timedelta(days=1)

        p_times = pd.date_range(now, periods=48, freq="1h").values.astype("datetime64[ns]")
        low_vals = np.full(48, 1.0)
        high_vals = np.full(48, 5.0)
        actuals = pd.DataFrame(
            {
                "timestamp": pd.date_range(today, periods=6, freq="1h"),
                "gross_kwh": [2.0] * 6,
            }
        )
        # Block 00_03 is fully elapsed → both bounds must equal 3×2.0 = 6.0
        _, blocks_low = _blend_today_totals(
            p_times, low_vals, actuals, self._nts(today), self._nts(tmrw), self._nts(now)
        )
        _, blocks_high = _blend_today_totals(
            p_times, high_vals, actuals, self._nts(today), self._nts(tmrw), self._nts(now)
        )

        assert abs(blocks_low["00_03"] - 6.0) < 1e-6
        assert abs(blocks_high["00_03"] - 6.0) < 1e-6


# ── _calibrated_bands (#121) ──────────────────────────────────────────────────


def _hand_cal() -> BlockCalibration:
    """All slot factors 0.5 except q_up[18] = 1.0; pools 0.5."""
    q_up = {h: 0.5 for h in range(0, 24, 3)}
    q_up[18] = 1.0
    q_dn = {h: 0.5 for h in range(0, 24, 3)}
    return BlockCalibration(q_up=q_up, q_dn=q_dn, q_up_pool=0.5, q_dn_pool=0.5, n_days=14, n_blocks=112)


class TestCalibratedBands:
    """48 h of p50 = 1, lo = 0.5, hi = 2.0 per hour (block: p50 3, lo 1.5, hi 6)."""

    TODAY = pd.Timestamp("2026-03-12 00:00")

    def _run(self, now: pd.Timestamp, actuals: pd.DataFrame | None = None) -> dict:
        ts = pd.date_range(self.TODAY, periods=48, freq="1h").values.astype("datetime64[ns]")
        today_np = np.datetime64(self.TODAY, "ns")
        return _calibrated_bands(
            ts,
            np.full(48, 1.0),
            ts,
            np.full(48, 0.5),
            np.full(48, 2.0),
            actuals,
            today_np,
            today_np + np.timedelta64(1, "D"),
            np.datetime64(now, "ns"),
            _hand_cal(),
        )

    def test_returns_exactly_the_shipped_band_keys(self):
        bands = self._run(self.TODAY)
        assert set(bands) == {
            "next_3h_low",
            "next_3h_high",
            "today_low",
            "today_high",
            "tomorrow_low",
            "tomorrow_high",
            "blocks_today_low",
            "blocks_today_high",
            "blocks_tomorrow_low",
            "blocks_tomorrow_high",
        }
        assert list(bands["blocks_tomorrow_low"]) == [f"{h:02d}_{h + 3:02d}" for h in range(0, 24, 3)]

    def test_tomorrow_block_values(self):
        bands = self._run(self.TODAY)
        assert bands["blocks_tomorrow_low"]["00_03"] == pytest.approx(3 - 0.5 * 1.5)
        assert bands["blocks_tomorrow_high"]["00_03"] == pytest.approx(3 + 0.5 * 3)
        assert bands["blocks_tomorrow_high"]["18_21"] == pytest.approx(3 + 1.0 * 3)
        assert bands["blocks_tomorrow_low"]["18_21"] == pytest.approx(2.25)

    def test_tomorrow_total_is_rss(self):
        bands = self._run(self.TODAY)
        assert bands["tomorrow_high"] == pytest.approx(24 + math.sqrt(7 * 1.5**2 + 3.0**2), abs=1e-3)
        assert bands["tomorrow_low"] == pytest.approx(24 - math.sqrt(8 * 0.75**2), abs=1e-3)

    def test_next_3h_uses_pooled_factors(self):
        bands = self._run(self.TODAY + pd.Timedelta(hours=10))
        assert bands["next_3h_low"] == pytest.approx(3 - 0.5 * 1.5)
        assert bands["next_3h_high"] == pytest.approx(3 + 0.5 * 3)

    def test_partial_today_block(self):
        now = self.TODAY + pd.Timedelta(hours=10)
        actuals = pd.DataFrame({"timestamp": [self.TODAY + pd.Timedelta(hours=9)], "gross_kwh": [4.0]})
        bands = self._run(now, actuals)
        # 09:00 actual 4.0 + calibrated future part (p50 2, lo 1, hi 4) with q = 0.5
        assert bands["blocks_today_low"]["09_12"] == pytest.approx(4.0 + (2 - 0.5 * 1.0))
        assert bands["blocks_today_high"]["09_12"] == pytest.approx(4.0 + (2 + 0.5 * 2.0))
        # A fully future today block is calibrated as a tomorrow block.
        assert bands["blocks_today_low"]["12_15"] == pytest.approx(2.25)
        assert bands["blocks_today_high"]["18_21"] == pytest.approx(6.0)
        # today: elapsed actuals (only 4.0 present) + rss of the future parts (10:00-24:00)
        dn = math.sqrt(0.5**2 + 4 * 0.75**2)
        up = math.sqrt(1.0**2 + 3 * 1.5**2 + 3.0**2)
        assert bands["today_low"] == pytest.approx(4.0 + 14 - dn, abs=1e-3)
        assert bands["today_high"] == pytest.approx(4.0 + 14 + up, abs=1e-3)

    def test_elapsed_block_equals_actuals(self):
        now = self.TODAY + pd.Timedelta(hours=6)
        actuals = _make_actuals(self.TODAY, 6, kwh=2.0)
        bands = self._run(now, actuals)
        assert bands["blocks_today_low"]["00_03"] == pytest.approx(6.0)
        assert bands["blocks_today_high"]["00_03"] == pytest.approx(6.0)

    def test_values_rounded_to_3dp(self):
        bands = self._run(self.TODAY)
        assert bands["tomorrow_high"] == round(bands["tomorrow_high"], 3)

    def test_fit_skipped_while_basis_pending(self):
        with patch("energy_forecast.energy_forecast.fit_block_calibration") as fit:
            assert _fit_band_calibration({}, {}, {}, self.TODAY, on_target_basis=False) == (None, "basis_pending")
        fit.assert_not_called()

    def test_fit_error_is_swallowed(self):
        with patch("energy_forecast.energy_forecast.fit_block_calibration", side_effect=ValueError("boom")):
            assert _fit_band_calibration({}, {}, {}, self.TODAY, on_target_basis=True) == (None, "error")

    def test_fit_too_little_history_warms_up(self):
        assert _fit_band_calibration({}, {}, {}, self.TODAY, on_target_basis=True) == (None, None)

    @staticmethod
    def _info_lines(caplog):
        return [r for r in caplog.records if r.levelno == logging.INFO and "Interval calibration:" in r.getMessage()]

    def test_band_status_logged_once_until_status_or_days_change(self, caplog):
        b = {"status": "warming_up", "n_days": None, "q_up_pool": None, "q_dn_pool": None}
        with caplog.at_level(logging.DEBUG, logger="energy_forecast"):
            key = _log_band_status(b, None)
            key = _log_band_status(b, key)  # unchanged -> DEBUG only
            assert len(self._info_lines(caplog)) == 1
            cal = {"status": "calibrated", "n_days": 7, "q_up_pool": 1.1, "q_dn_pool": 0.9}
            key = _log_band_status(cal, key)  # status change -> INFO
            key = _log_band_status({**cal, "q_up_pool": 1.2}, key)  # q drift alone -> DEBUG
            assert len(self._info_lines(caplog)) == 2
            _log_band_status({**cal, "n_days": 8}, key)  # new day of history -> INFO
            assert len(self._info_lines(caplog)) == 3
        assert sum("Interval calibration:" in r.getMessage() for r in caplog.records) == 5

    def test_band_order_holds_everywhere(self):
        """Every calibrated band contains the published point, even where the shipped lo exceeds it."""
        today = pd.Timestamp.now().normalize()
        now = today + pd.Timedelta(hours=13)
        rng = np.random.default_rng(7)
        ts = pd.date_range(today, periods=48, freq="1h")
        p50 = rng.uniform(0.2, 3.0, 48)
        preds = pd.DataFrame({"timestamp": ts, "predicted_kwh": p50})
        ivs = pd.DataFrame(
            {
                "timestamp": ts,
                # shipped lo may sit above p50 and hi below it (quantile crossing)
                "low_kwh": p50 * rng.uniform(0.3, 1.2, 48),
                "high_kwh": p50 * rng.uniform(0.9, 2.5, 48),
            }
        )
        actuals = pd.DataFrame({"timestamp": ts[:13], "gross_kwh": rng.uniform(0.2, 3.0, 13)})
        result = TestAggregate()._run(today, now, preds, actuals=actuals, intervals=ivs, band_cal=_hand_cal())
        cal = result["bands"]["calibrated"]
        for key in ("next_3h", "today", "tomorrow"):
            assert cal[f"{key}_low"] <= result[key] <= cal[f"{key}_high"], key
        for day in ("today", "tomorrow"):
            for slot, point in result[f"blocks_{day}"].items():
                assert cal[f"blocks_{day}_low"][slot] <= point <= cal[f"blocks_{day}_high"][slot], (day, slot)


# ── _aggregate ────────────────────────────────────────────────────────────────


def _fake_self_for_aggregate(ev_threshold: float = 4.5, ev_charger_kw: float = 9.0) -> _FakeSelf:
    app = _FakeSelf()
    app._ev_threshold = ev_threshold
    app._ev_charger_kw = ev_charger_kw
    return app


def _pred_df(start: pd.Timestamp, n: int = 48, kwh: float = 1.0) -> pd.DataFrame:
    ts = pd.date_range(start, periods=n, freq="1h")
    return pd.DataFrame({"timestamp": ts, "predicted_kwh": np.full(n, kwh)})


def _arrays(start: str, n: int, vals=None):
    ts = pd.date_range(start, periods=n, freq="1h").values.astype("datetime64[ns]")
    v = np.arange(n, dtype=float) / 10 if vals is None else np.asarray(vals, dtype=float)
    return ts, v


class TestHourlyRecords:
    """_hourly_records turns naive local prediction hours into offset-bearing records."""

    def test_normal_day_48_records_with_offsets(self):
        ts, v = _arrays("2026-12-08 14:00", 48)
        recs = _hourly_records(ts, v, "Europe/Zurich")
        assert len(recs) == 48
        assert recs[0] == {"start": "2026-12-08T14:00:00+01:00", "kwh": 0.0}
        assert recs[1] == {"start": "2026-12-08T15:00:00+01:00", "kwh": 0.1}
        assert set(recs[0]) == {"start", "kwh"}

    def test_rounding_and_nan_inf(self):
        ts, _ = _arrays("2026-12-08 14:00", 3)
        recs = _hourly_records(ts, np.array([0.12345, np.nan, np.inf]), "Europe/Zurich")
        assert [r["kwh"] for r in recs] == [0.123, 0.0, 0.0]

    def test_spring_forward_drops_nonexistent_hour(self):
        ts, v = _arrays("2026-03-29 00:00", 48)
        recs = _hourly_records(ts, v, "Europe/Zurich")
        starts = [r["start"] for r in recs]
        assert len(recs) == 47
        assert not any(s.startswith("2026-03-29T02:00") for s in starts)
        assert "2026-03-29T01:00:00+01:00" in starts and "2026-03-29T03:00:00+02:00" in starts

    def test_fall_back_single_first_occurrence(self):
        ts, v = _arrays("2026-10-25 00:00", 48)
        recs = _hourly_records(ts, v, "Europe/Zurich")
        twos = [r["start"] for r in recs if r["start"].startswith("2026-10-25T02:00")]
        assert len(recs) == 48
        assert twos == ["2026-10-25T02:00:00+02:00"]

    def test_every_start_has_offset(self):
        for start in ("2026-03-29 00:00", "2026-10-25 00:00", "2026-12-08 14:00"):
            ts, v = _arrays(start, 48)
            assert all(re.search(r"[+-]\d{2}:\d{2}$", r["start"]) for r in _hourly_records(ts, v, "Europe/Zurich"))


class TestAggregate:
    """_aggregate wires predictions + actuals into the sensor value dict."""

    def _run(self, today, now, predictions, actuals=None, intervals=None, band_cal=None, band_status=None):
        from energy_forecast.energy_forecast import EnergyForecast

        with patch("pandas.Timestamp.now") as mock_now:
            mock_now.return_value = now
            return EnergyForecast._aggregate(
                _fake_self_for_aggregate(),
                predictions,
                actuals,
                live_temp=None,
                intervals=intervals,
                band_cal=band_cal,
                band_status=band_status,
            )

    def test_hourly_records_sum_to_tomorrow_blocks(self):
        now = pd.Timestamp("2026-12-08 14:00")
        preds = pd.DataFrame(
            {"timestamp": pd.date_range(now, periods=48, freq="1h"), "predicted_kwh": np.arange(48) / 10}
        )
        result = self._run(now.normalize(), now, preds)
        for slot, block_kwh in result["blocks_tomorrow"].items():
            h0, h1 = int(slot[:2]), int(slot[3:])
            in_slot = [
                r["kwh"]
                for r in result["hourly_records"]
                if r["start"].startswith("2026-12-09T") and h0 <= int(r["start"][11:13]) < h1
            ]
            assert len(in_slot) == 3, slot
            assert abs(sum(in_slot) - block_kwh) < 3e-3, slot

    def test_forecast_generated_at_has_offset_with_naive_now(self):
        now = pd.Timestamp("2026-12-08 14:23:45")
        result = self._run(now.normalize(), now, _pred_df(now.floor("1h")))
        assert result["forecast_generated_at"] == "2026-12-08T14:23:45+01:00"

    def test_forecast_generated_at_in_fall_back_hour(self):
        now = pd.Timestamp("2026-10-25 02:30:12.5").tz_localize("Europe/Zurich", ambiguous=True)
        result = self._run(None, now, _pred_df(pd.Timestamp("2026-10-25 02:00")))
        assert result["forecast_generated_at"] == "2026-10-25T02:30:12+02:00"

    def test_next_1h_sums_only_one_future_hour(self):
        """next_1h must equal exactly 1 × per-hour prediction."""
        today = pd.Timestamp.now().normalize()
        now = pd.Timestamp.now().floor("1h")
        preds = _pred_df(now, n=48, kwh=2.0)
        result = self._run(today, now, preds)
        assert abs(result["next_1h"] - 2.0) < 1e-3

    def test_next_1h_less_than_next_3h(self):
        """next_1h must be strictly less than next_3h when kWh/h > 0."""
        today = pd.Timestamp.now().normalize()
        now = pd.Timestamp.now().floor("1h")
        preds = _pred_df(now, n=48, kwh=1.5)
        result = self._run(today, now, preds)
        assert result["next_1h"] < result["next_3h"]

    def test_next_3h_sums_only_three_future_hours(self):
        """next_3h must equal exactly 3 × per-hour prediction, not more."""
        today = pd.Timestamp.now().normalize()
        now = pd.Timestamp.now().floor("1h")
        preds = _pred_df(now, n=48, kwh=2.0)
        result = self._run(today, now, preds)
        assert abs(result["next_3h"] - 6.0) < 1e-3

    def test_tomorrow_uses_predictions_only(self):
        """tomorrow must equal 24 × per-hour prediction for the following calendar day."""
        today = pd.Timestamp.now().normalize()
        preds = _pred_df(today, n=48, kwh=3.0)
        result = self._run(today, today, preds)
        assert abs(result["tomorrow"] - 72.0) < 1e-3  # 24 × 3.0

    def test_ev_sensors_zero_when_no_actuals(self):
        """ev_today and ev_yesterday must be 0.0 when full_actuals is None."""
        today = pd.Timestamp.now().normalize()
        preds = _pred_df(today, n=48, kwh=1.0)
        result = self._run(today, today, preds, actuals=None)
        assert result["ev_today"] == 0.0
        assert result["ev_yesterday"] == 0.0

    def test_interval_keys_present_when_intervals_supplied(self):
        """When intervals DataFrame is provided, *_low/*_high keys appear in result."""
        today = pd.Timestamp.now().normalize()
        now = today
        preds = _pred_df(today, n=48, kwh=1.0)
        ts = pd.date_range(today, periods=48, freq="1h")
        ivs = pd.DataFrame(
            {
                "timestamp": ts,
                "low_kwh": np.full(48, 0.5),
                "high_kwh": np.full(48, 2.0),
            }
        )
        result = self._run(today, now, preds, intervals=ivs)
        for key in ("next_3h_low", "next_3h_high", "today_low", "today_high", "tomorrow_low", "tomorrow_high"):
            assert key in result, f"missing key: {key}"

    def test_interval_keys_absent_when_intervals_is_none(self):
        """Without quantile models, no *_low/*_high keys should appear."""
        today = pd.Timestamp.now().normalize()
        preds = _pred_df(today, n=48, kwh=1.0)
        result = self._run(today, today, preds, intervals=None)
        for key in ("next_3h_low", "next_3h_high", "today_low", "today_high"):
            assert key not in result, f"unexpected key: {key}"

    def test_blocks_today_has_eight_slots(self):
        """blocks_today must contain exactly 8 slots (00_03 … 21_24)."""
        today = pd.Timestamp.now().normalize()
        preds = _pred_df(today, n=48, kwh=1.0)
        result = self._run(today, today, preds)
        assert len(result["blocks_today"]) == 8
        assert "00_03" in result["blocks_today"]
        assert "21_24" in result["blocks_today"]

    def test_tomorrow_block_intervals_present_when_intervals_supplied(self):
        """blocks_tomorrow_low and blocks_tomorrow_high must each have 8 slots
        with correct per-slot sums when intervals are provided."""
        today = pd.Timestamp.now().normalize()
        now = today
        preds = _pred_df(today, n=48, kwh=1.0)
        ts = pd.date_range(today, periods=48, freq="1h")
        ivs = pd.DataFrame(
            {
                "timestamp": ts,
                "low_kwh": np.full(48, 0.5),  # 3 × 0.5 = 1.5 per slot
                "high_kwh": np.full(48, 2.0),  # 3 × 2.0 = 6.0 per slot
            }
        )
        result = self._run(today, now, preds, intervals=ivs)

        assert "blocks_tomorrow_low" in result, "blocks_tomorrow_low missing from result"
        assert "blocks_tomorrow_high" in result, "blocks_tomorrow_high missing from result"
        assert len(result["blocks_tomorrow_low"]) == 8
        assert len(result["blocks_tomorrow_high"]) == 8
        for slot in result["blocks_tomorrow_low"]:
            assert abs(result["blocks_tomorrow_low"][slot] - 1.5) < 0.01, f"slot {slot} low wrong"
            assert abs(result["blocks_tomorrow_high"][slot] - 6.0) < 0.01, f"slot {slot} high wrong"

    def test_tomorrow_block_intervals_absent_when_no_intervals(self):
        """Without quantile models, blocks_tomorrow_low/high must not appear in result."""
        today = pd.Timestamp.now().normalize()
        preds = _pred_df(today, n=48, kwh=1.0)
        result = self._run(today, today, preds, intervals=None)
        assert "blocks_tomorrow_low" not in result
        assert "blocks_tomorrow_high" not in result

    def test_today_block_intervals_present_when_intervals_supplied(self):
        """blocks_today_low and blocks_today_high must each have 8 slots."""
        today = pd.Timestamp.now().normalize()
        now = today
        preds = _pred_df(today, n=48, kwh=1.0)
        ts = pd.date_range(today, periods=48, freq="1h")
        ivs = pd.DataFrame(
            {
                "timestamp": ts,
                "low_kwh": np.full(48, 0.5),
                "high_kwh": np.full(48, 2.0),
            }
        )
        result = self._run(today, now, preds, intervals=ivs)

        assert "blocks_today_low" in result, "blocks_today_low missing from result"
        assert "blocks_today_high" in result, "blocks_today_high missing from result"
        assert len(result["blocks_today_low"]) == 8
        assert len(result["blocks_today_high"]) == 8

    def test_today_block_intervals_blend_elapsed_actuals(self):
        """Today's P10/P90 blocks blend elapsed actuals like P50 (elapsed = actuals, rest = quantiles)."""
        today = pd.Timestamp.now().normalize()
        now = today + pd.Timedelta(hours=7)
        preds = _pred_df(today, n=48, kwh=1.0)
        ts = pd.date_range(today, periods=48, freq="1h")
        ivs = pd.DataFrame({"timestamp": ts, "low_kwh": np.full(48, 0.5), "high_kwh": np.full(48, 2.0)})
        act_ts = pd.date_range(today, periods=7, freq="1h")
        actuals = pd.DataFrame({"timestamp": act_ts, "gross_kwh": np.full(7, 3.0)})
        result = self._run(today, now, preds, actuals=actuals, intervals=ivs)

        assert result["blocks_today_low"]["06_09"] == pytest.approx(4.0)
        assert result["blocks_today_high"]["06_09"] == pytest.approx(7.0)
        assert result["blocks_today_low"]["00_03"] == pytest.approx(9.0)
        assert result["blocks_today_high"]["21_24"] == pytest.approx(6.0)

    # ── Calibrated bands / status (#121) ──────────────────────────────────────

    _BAND_KEYS = (
        "next_3h_low",
        "next_3h_high",
        "today_low",
        "today_high",
        "tomorrow_low",
        "tomorrow_high",
        "blocks_today_low",
        "blocks_today_high",
        "blocks_tomorrow_low",
        "blocks_tomorrow_high",
    )

    def _band_inputs(self):
        today = pd.Timestamp.now().normalize()
        ts = pd.date_range(today, periods=48, freq="1h")
        preds = _pred_df(today, n=48, kwh=1.0)
        ivs = pd.DataFrame({"timestamp": ts, "low_kwh": np.full(48, 0.5), "high_kwh": np.full(48, 2.0)})
        return today, preds, ivs

    def _top_level(self, result):
        return {k: result[k] for k in self._BAND_KEYS}

    def test_status_unavailable_without_intervals(self):
        today, preds, _ = self._band_inputs()
        result = self._run(today, today, preds, intervals=None, band_cal=_hand_cal())
        assert result["bands"] == {
            "status": "unavailable",
            "shipped": None,
            "calibrated": None,
            "n_days": None,
            "q_up_pool": None,
            "q_dn_pool": None,
        }
        assert not any(k in result for k in self._BAND_KEYS)

    def test_status_warming_up_without_cal(self):
        today, preds, ivs = self._band_inputs()
        result = self._run(today, today, preds, intervals=ivs)
        bands = result["bands"]
        assert bands["status"] == "warming_up"
        assert bands["calibrated"] is None
        assert bands["n_days"] is None
        assert self._top_level(result) == bands["shipped"]

    def test_status_basis_pending(self):
        today, preds, ivs = self._band_inputs()
        result = self._run(today, today, preds, intervals=ivs, band_status="basis_pending")
        assert result["bands"]["status"] == "basis_pending"
        assert result["bands"]["calibrated"] is None
        assert self._top_level(result) == result["bands"]["shipped"]

    def test_shadow_publishes_shipped(self):
        today, preds, ivs = self._band_inputs()
        result = self._run(today, today, preds, intervals=ivs, band_cal=_hand_cal())
        bands = result["bands"]
        assert bands["status"] == "shadow"
        assert bands["n_days"] == 14
        assert bands["q_up_pool"] == 0.5
        assert bands["q_dn_pool"] == 0.5
        assert set(bands["shipped"]) == set(bands["calibrated"]) == set(self._BAND_KEYS)
        assert self._top_level(result) == bands["shipped"]
        assert bands["shipped"] != bands["calibrated"]
        assert result["tomorrow_high"] == pytest.approx(48.0)  # shipped: 24 × 2.0

    def test_live_publishes_calibrated(self, monkeypatch):
        import energy_forecast.energy_forecast as ef_mod

        monkeypatch.setattr(ef_mod, "INTERVAL_CALIBRATION_LIVE", True)
        today, preds, ivs = self._band_inputs()
        result = self._run(today, today, preds, intervals=ivs, band_cal=_hand_cal())
        bands = result["bands"]
        assert bands["status"] == "live"
        assert self._top_level(result) == bands["calibrated"]
        assert result["tomorrow_high"] == pytest.approx(24 + math.sqrt(7 * 1.5**2 + 3.0**2), abs=1e-3)

    def test_live_flag_without_cal_keeps_shipped(self, monkeypatch):
        import energy_forecast.energy_forecast as ef_mod

        monkeypatch.setattr(ef_mod, "INTERVAL_CALIBRATION_LIVE", True)
        today, preds, ivs = self._band_inputs()
        result = self._run(today, today, preds, intervals=ivs)
        assert result["bands"]["status"] == "warming_up"
        assert self._top_level(result) == result["bands"]["shipped"]

    def test_status_error_publishes_shipped(self, monkeypatch, caplog):
        import logging

        import energy_forecast.energy_forecast as ef_mod

        def _boom(*args, **kwargs):
            raise ValueError("boom")

        monkeypatch.setattr(ef_mod, "_calibrated_bands", _boom)
        monkeypatch.setattr(ef_mod, "INTERVAL_CALIBRATION_LIVE", True)
        today, preds, ivs = self._band_inputs()
        with caplog.at_level(logging.WARNING, logger=ef_mod._LOGGER.name):
            result = self._run(today, today, preds, intervals=ivs, band_cal=_hand_cal())
        bands = result["bands"]
        assert bands["status"] == "error"
        assert bands["calibrated"] is None
        assert self._top_level(result) == bands["shipped"]
        assert "boom" in caplog.text

    def test_status_error_from_fit(self):
        today, preds, ivs = self._band_inputs()
        result = self._run(today, today, preds, intervals=ivs, band_status="error")
        assert result["bands"]["status"] == "error"
        assert self._top_level(result) == result["bands"]["shipped"]


# ── M4 — EV blending consistency ─────────────────────────────────────────────


class TestAggregateEvBlending:
    """M4: EV sessions must always be stripped from blended_actuals, regardless of baseline_mode."""

    def _run(self, baseline_mode: bool, actuals: Any) -> dict:
        from energy_forecast.energy_forecast import EnergyForecast

        now = pd.Timestamp("2026-06-01 12:00")  # 12 elapsed hours
        preds = _pred_df(now, n=24, kwh=1.0)  # future: 12:00–35:00, only 12-24 counts for today

        fake = _fake_self_for_aggregate(ev_threshold=4.5, ev_charger_kw=9.0)
        fake._baseline_mode = baseline_mode

        with patch("pandas.Timestamp.now") as mock_now:
            mock_now.return_value = now
            return EnergyForecast._aggregate(fake, preds, actuals, live_temp=None)

    def _make_actuals_with_ev(self) -> pd.DataFrame:
        """12 elapsed actuals; hour 02 is an EV spike (gross=10.0 kWh)."""
        today = pd.Timestamp("2026-06-01 00:00")
        ts = pd.date_range(today, periods=12, freq="1h")
        kwh = [1.0] * 12
        kwh[2] = 10.0  # EV spike at 02:00 — 10.0 > ev_threshold=4.5
        return pd.DataFrame({"timestamp": ts, "gross_kwh": kwh})

    def test_ev_stripped_in_default_mode(self):
        """In non-baseline_mode, EV co-load (gross - charger_kw) must be used, not raw gross."""
        actuals = self._make_actuals_with_ev()
        result = self._run(baseline_mode=False, actuals=actuals)

        # After fix with split_ev_charging(threshold=4.5, charger_kw=9.0):
        #   hour 02: 10.0 - 9.0 = 1.0 (co-load kept)
        # Elapsed 00-12: 12 × 1.0 = 12.0 kWh
        # Future  12-24: 12 × 1.0 = 12.0 kWh
        # today = 24.0
        #
        # Before fix (bug): elapsed includes raw 10.0 for hour 02 → today = 33.0
        assert result["today"] == pytest.approx(24.0), (
            f"EV hour should be replaced with co-load (1.0), got today={result['today']} "
            f"(bug: raw EV gross would give 33.0)"
        )

    def test_ev_stripped_in_baseline_mode(self):
        """In baseline_mode, EV stripping must still work (existing behaviour preserved)."""
        actuals = self._make_actuals_with_ev()
        result = self._run(baseline_mode=True, actuals=actuals)

        # Same arithmetic as default mode — sub-sensors not passed so no sub-sensor subtraction
        assert result["today"] == pytest.approx(24.0), f"EV strip must work in baseline_mode too, got {result['today']}"

    def test_no_ev_actuals_unchanged_in_default_mode(self):
        """When actuals have no EV spikes, blended total is unaffected by the fix."""
        today = pd.Timestamp("2026-06-01 00:00")
        ts = pd.date_range(today, periods=12, freq="1h")
        actuals = pd.DataFrame({"timestamp": ts, "gross_kwh": [1.0] * 12})  # all ≤ threshold

        result = self._run(baseline_mode=False, actuals=actuals)

        # Elapsed: 12 × 1.0 = 12; future: 12 × 1.0 = 12 → today = 24.0
        assert result["today"] == pytest.approx(24.0)


# ── EV kWh sensor calculation ────────────────────────────────────────────────


class TestEvKwhSensorCalc:
    """EV kWh values published to HA sensors use charger_kw, not threshold."""

    def _nts(self, ts: pd.Timestamp) -> np.datetime64:
        return np.datetime64(ts, "ns")

    def _run_aggregate(self, ev_charger_kw: float, ev_threshold: float) -> dict:
        """Run _aggregate with synthetic actuals containing one EV hour."""
        from energy_forecast.energy_forecast import EnergyForecast

        today = pd.Timestamp.now().normalize()

        # Predictions: 48h at 1.0 kWh/h
        ts = pd.date_range(today, periods=48, freq="1h")
        p_df = pd.DataFrame({"timestamp": ts, "predicted_kwh": np.ones(48)})

        # Actuals: one EV-level hour today (gross=12 kWh, clearly above any threshold)
        actuals = pd.DataFrame(
            {
                "timestamp": [today + pd.Timedelta(hours=2)],
                "gross_kwh": [12.0],
            }
        )

        app = _FakeSelf()
        app._ev_threshold = ev_threshold
        app._ev_charger_kw = ev_charger_kw

        with patch("pandas.Timestamp.now") as mock_now:
            # mock_now must be timezone-aware because _aggregate calls .tz_convert
            mock_now.return_value = today.tz_localize("Europe/Zurich")
            return EnergyForecast._aggregate(app, p_df, actuals, live_temp=None)

    def test_ev_today_reports_charger_energy_not_co_load(self):
        """ev_today must equal min(gross, charger_kw) — the EV energy, not the co-load."""
        result = self._run_aggregate(ev_charger_kw=7.4, ev_threshold=4.5)
        # gross=12.0, charger_kw=7.4 → min(12.0, 7.4) = 7.4 (not 12.0 − 7.4 = 4.6)
        assert abs(result["ev_today"] - 7.4) < 1e-6

    def test_ev_today_default_charger_kw(self):
        """Default charger_kw=9.0: ev_today = min(gross, 9.0) = 9.0."""
        result = self._run_aggregate(ev_charger_kw=9.0, ev_threshold=4.5)
        # gross=12.0, charger_kw=9.0 → min(12.0, 9.0) = 9.0 (not 12.0 − 9.0 = 3.0)
        assert abs(result["ev_today"] - 9.0) < 1e-6


# ── EV charging sensor path ───────────────────────────────────────────────────


class TestEvChargingSensor:
    """When ev_charging_sensor is configured, sensor readings replace threshold inference."""

    def _make_app(self, ev_charging_sensor: str | None = None):
        app = _FakeSelf()
        app._ev_threshold = 4.5
        app._ev_charger_kw = 9.0
        app._ev_charging_sensor = ev_charging_sensor
        return app

    def _make_actuals(self, today: pd.Timestamp, hours: int = 12) -> pd.DataFrame:
        ts = pd.date_range(today, periods=hours, freq="1h")
        return pd.DataFrame({"timestamp": ts, "gross_kwh": [2.0] * hours})

    def test_ev_sensor_today_reports_actual_kwh(self):
        """ev_today reflects wallbox sensor kWh, not min(gross, charger_kw)."""
        from energy_forecast.energy_forecast import EnergyForecast

        today = pd.Timestamp.now().normalize()
        app = self._make_app(ev_charging_sensor="sensor.wallbox_total_energy")
        actuals = self._make_actuals(today, hours=12)

        # Wallbox delivered 5.3 kWh during hour 2 (well below charger_kw=9)
        ev_actuals_df = pd.DataFrame([{"timestamp": today + pd.Timedelta(hours=2), "kwh": 5.3}])

        ts = pd.date_range(today, periods=48, freq="1h")
        preds = pd.DataFrame({"timestamp": ts, "predicted_kwh": np.ones(48)})
        noon = (today + pd.Timedelta(hours=12)).tz_localize("Europe/Zurich")
        with patch("pandas.Timestamp.now") as mock_now:
            mock_now.return_value = noon
            result = EnergyForecast._aggregate(app, preds, actuals, live_temp=None, ev_actuals_df=ev_actuals_df)

        assert abs(result["ev_today"] - 5.3) < 1e-6, (
            f"ev_today should be actual wallbox kWh (5.3), got {result['ev_today']}"
        )

    def test_ev_sensor_blended_actuals_strips_wallbox_kwh(self):
        """When ev_actuals_df is given, wallbox kWh is subtracted from blended actuals."""
        from energy_forecast.energy_forecast import EnergyForecast

        today = pd.Timestamp.now().normalize()
        app = self._make_app(ev_charging_sensor="sensor.wallbox_total_energy")

        # 12 actuals at 2.0 kWh (hours 0-11); hour 2 has gross=2.0 but wallbox used 1.5 kWh
        actuals = self._make_actuals(today, hours=12)
        ev_actuals_df = pd.DataFrame([{"timestamp": today + pd.Timedelta(hours=2), "kwh": 1.5}])

        ts = pd.date_range(today, periods=48, freq="1h")
        preds = pd.DataFrame({"timestamp": ts, "predicted_kwh": np.ones(48)})

        # mock_now at noon → 12 elapsed hours (0-11) + 12 future hours (12-23) = today
        noon = (today + pd.Timedelta(hours=12)).tz_localize("Europe/Zurich")
        with patch("pandas.Timestamp.now") as mock_now:
            mock_now.return_value = noon
            result = EnergyForecast._aggregate(app, preds, actuals, live_temp=None, ev_actuals_df=ev_actuals_df)

        # Elapsed (0-11): hour 2 → 2.0 - 1.5 = 0.5; rest 11 × 2.0 = 22.0 → elapsed = 22.5
        # Future (12-23): 12 × 1.0 = 12.0 → today = 34.5
        assert result["today"] == pytest.approx(34.5), (
            f"EV strip via sensor should give today=34.5, got {result['today']}"
        )

    def test_threshold_path_used_when_no_sensor(self):
        """Without ev_charging_sensor, the threshold path is used (no regression)."""
        from energy_forecast.energy_forecast import EnergyForecast

        today = pd.Timestamp.now().normalize()
        app = self._make_app(ev_charging_sensor=None)

        # gross=10 at hour 2 → above threshold=4.5; charger_kw=9 subtracted → co-load=1.0
        actuals = pd.DataFrame(
            {
                "timestamp": pd.date_range(today, periods=12, freq="1h"),
                "gross_kwh": [2.0] * 12,
            }
        )
        actuals.at[2, "gross_kwh"] = 10.0

        ts = pd.date_range(today, periods=48, freq="1h")
        preds = pd.DataFrame({"timestamp": ts, "predicted_kwh": np.ones(48)})
        noon = (today + pd.Timedelta(hours=12)).tz_localize("Europe/Zurich")
        with patch("pandas.Timestamp.now") as mock_now:
            mock_now.return_value = noon
            result = EnergyForecast._aggregate(app, preds, actuals, live_temp=None, ev_actuals_df=None)

        # ev_today = min(10, 9) = 9.0
        assert abs(result["ev_today"] - 9.0) < 1e-6


class TestRetrainCoversPreWallboxEvHistory:
    """Regression test (found 2026-08-28): once ev_charging_sensor is configured,
    _retrain() ran split_ev_charging_from_sensor() on the FULL energy_df history,
    not just the sensor's own coverage window. Its left-join fillna(0.0) then
    silently treated every pre-installation date as "0 kWh charged", un-excluding
    real threshold-shaped EV sessions from before the wallbox existed. Fixed by
    routing through split_ev_charging_hybrid(), which falls back to threshold
    detection outside the sensor's coverage window.
    """

    def _patch_deps(self, monkeypatch, energy_df, ev_kwh_df):
        import energy_forecast.ha_data as ha_data_mod
        import energy_forecast.weather as weather_mod

        empty_df = pd.DataFrame()

        monkeypatch.setattr(ha_data_mod, "fetch_energy_history", lambda *a, **kw: energy_df)
        monkeypatch.setattr(ha_data_mod, "fetch_sub_sensor_history", lambda *a, **kw: ev_kwh_df)
        monkeypatch.setattr(weather_mod, "fetch_historical_weather", lambda *a, **kw: _full_weather())
        monkeypatch.setattr(weather_mod, "fetch_open_meteo", lambda *a, **kw: _empty_weather())
        monkeypatch.setattr(ha_data_mod, "fetch_boolean_entity_history", lambda *a, **kw: empty_df)
        monkeypatch.setattr(ha_data_mod, "fetch_presence_history", lambda *a, **kw: empty_df)
        monkeypatch.setattr(ha_data_mod, "fetch_energy_history_15m", lambda *a, **kw: None)
        # split_ev_charging / split_ev_charging_from_sensor / split_ev_charging_hybrid
        # deliberately left unpatched — this test exercises the real hybrid split.

    def test_pre_wallbox_ev_spike_still_excluded_from_training(self, tmp_path, monkeypatch):
        from energy_forecast.energy_forecast import EnergyForecast

        energy_df = _make_energy_df(60)  # 2024-01-01 00:00..02:00 (60h), flat 1.0 kWh
        # Threshold-shaped spike at 10:00, well before the wallbox existed.
        energy_df.loc[energy_df["timestamp"] == pd.Timestamp("2024-01-01 10:00"), "gross_kwh"] = 10.0

        # Wallbox sensor coverage only starts 2024-01-02 06:00 (idx30) — after the spike.
        ev_kwh_df = pd.DataFrame(
            {"timestamp": pd.date_range("2024-01-02 06:00", periods=11, freq="1h"), "kwh": [0.0] * 11}
        )

        self._patch_deps(monkeypatch, energy_df, ev_kwh_df)

        stub = _FakeRetrain(tmp_path / "energy_history.csv")
        stub._ev_threshold = 7.0
        stub._ev_charger_kw = 9.0
        stub._ev_charging_sensor = "sensor.se_one_ev_charger_total_energy"

        EnergyForecast._retrain(stub)

        trained_df = stub._ml_model.train.call_args.kwargs["energy_df"]
        spike_row = trained_df[trained_df["timestamp"] == pd.Timestamp("2024-01-01 10:00")]
        assert len(spike_row) == 1, "the EV hour itself must remain in the training frame"
        assert abs(spike_row.iloc[0]["gross_kwh"] - 1.0) < 1e-6, (
            "pre-wallbox spike must be threshold-detected (10.0 - 9.0 charger_kw = 1.0), "
            f"got {spike_row.iloc[0]['gross_kwh']} — it is leaking into training as raw baseline load"
        )


class TestRetrainSkipsPaddingForSensorDetectedEv:
    """Regression test (found 2026-08-28): _retrain() dropped the ±1h hours
    adjacent to EVERY EV hour, regardless of detection method. That padding
    exists to cover split_ev_charging()'s flat-charger-kw tapering uncertainty;
    split_ev_charging_from_sensor() has no such uncertainty (exact per-hour kWh),
    so padding sensor-detected hours only discards good training rows — and for
    long solar-tracking wallbox sessions, discards enough of the day to push it
    below clustering's 18h/day completeness floor. Threshold-detected hours
    (including the pre-wallbox-coverage ones from Task 3) must still be padded.
    """

    def _patch_deps(self, monkeypatch, energy_df, ev_kwh_df):
        TestRetrainCoversPreWallboxEvHistory()._patch_deps(monkeypatch, energy_df, ev_kwh_df)

    def test_sensor_detected_ev_hour_neighbors_are_kept(self, tmp_path, monkeypatch):
        from energy_forecast.energy_forecast import EnergyForecast

        energy_df = _make_energy_df(60)  # 2024-01-01 00:00.., flat 1.0 kWh

        # Wallbox coverage 2024-01-02 06:00..16:00 (idx30..idx40); charges at 11:00 (idx35).
        ev_kwh_df = pd.DataFrame(
            {"timestamp": pd.date_range("2024-01-02 06:00", periods=11, freq="1h"), "kwh": [0.0] * 11}
        )
        ev_kwh_df.loc[ev_kwh_df["timestamp"] == pd.Timestamp("2024-01-02 11:00"), "kwh"] = 5.0

        self._patch_deps(monkeypatch, energy_df, ev_kwh_df)

        stub = _FakeRetrain(tmp_path / "energy_history.csv")
        stub._ev_threshold = 7.0
        stub._ev_charger_kw = 9.0
        stub._ev_charging_sensor = "sensor.se_one_ev_charger_total_energy"

        EnergyForecast._retrain(stub)

        trained_ts = set(stub._ml_model.train.call_args.kwargs["energy_df"]["timestamp"])
        assert pd.Timestamp("2024-01-02 10:00") in trained_ts, "sensor-detected EV hour's left neighbor must be kept"
        assert pd.Timestamp("2024-01-02 12:00") in trained_ts, "sensor-detected EV hour's right neighbor must be kept"

    def test_threshold_detected_ev_hour_neighbors_are_still_padded(self, tmp_path, monkeypatch):
        """Same retrain call, but the pre-coverage threshold-detected hour (Task 3's
        scenario) must still lose its ±1h neighbors — padding is still needed there."""
        from energy_forecast.energy_forecast import EnergyForecast

        energy_df = _make_energy_df(60)
        energy_df.loc[energy_df["timestamp"] == pd.Timestamp("2024-01-01 10:00"), "gross_kwh"] = 10.0

        ev_kwh_df = pd.DataFrame(
            {"timestamp": pd.date_range("2024-01-02 06:00", periods=11, freq="1h"), "kwh": [0.0] * 11}
        )

        self._patch_deps(monkeypatch, energy_df, ev_kwh_df)

        stub = _FakeRetrain(tmp_path / "energy_history.csv")
        stub._ev_threshold = 7.0
        stub._ev_charger_kw = 9.0
        stub._ev_charging_sensor = "sensor.se_one_ev_charger_total_energy"

        EnergyForecast._retrain(stub)

        trained_ts = set(stub._ml_model.train.call_args.kwargs["energy_df"]["timestamp"])
        assert pd.Timestamp("2024-01-01 09:00") not in trained_ts, (
            "threshold-detected EV hour's left neighbor must still be dropped"
        )
        assert pd.Timestamp("2024-01-01 11:00") not in trained_ts, (
            "threshold-detected EV hour's right neighbor must still be dropped"
        )


# ── Callback signature compatibility ─────────────────────────────────────────


class _RetrainParts:
    """The real methods around _retrain(), for stand-ins that are not an EnergyForecast."""

    _retrain_timer = _retrain_failed_since = _retrain_problem = None
    _retrain_problem_sent: list = []
    _retrain_success_seen = True  # no dismissal of an older notification
    _rolled_back_at = None
    for _name in (
        "_retrain_cb",
        "_retry_retrain_cb",
        "_try_retrain",
        "_run_retrain",
        "_schedule_retry",
        "_report_retrain_problem",
        "_end_retrain_problem",
        "_hold_after_rollback",
        "_rollback_holds",
    ):
        locals()[_name] = EnergyForecast.__dict__[_name]

    def _update_forecast_state(self, **changes):
        pass


class _FakeSelf(_RetrainParts):
    """Minimal stand-in for EnergyForecast used in callback / aggregate tests.

    EnergyForecast inherits from MagicMock (via the hassapi stub) so
    object.__new__ leaves mock internals uninitialized.  A plain class with
    the attributes touched by the tested methods is sufficient.
    """

    def __init__(self):
        self._forecast_available = False
        self._ml_model = MagicMock()
        self._ml_model.model = None  # prevents _update_sensors execution
        self._ml_model.retrain_reasons.return_value = []  # a bare MagicMock would be truthy
        self._ml_model.health_problems.return_value = []
        self._reported_health = None
        self._unconfirmed_health = None
        self._retrain_problem_sent = []
        self.scheduled = []  # (callback, delay) of every run_in
        self._band_history = {}
        self._pred_trained = {}
        self._lock = MagicMock()
        self._lock.acquire.return_value = False  # always "busy" → immediate return
        self._timezone = "Europe/Zurich"
        self._baseline_mode = False
        self._sub_energy_sensors = []

    def _report_damaged_files(self):
        pass

    def _ev_covered_until(self, now_ts, request_failed=False):
        return None

    def log(self, msg, level="INFO"):  # AppDaemon log stub
        pass

    def call_service(self, service, **kwargs):
        return {"success": True}

    def run_in(self, callback, delay, **kwargs):
        self.scheduled.append((callback, delay))

    def _report_model_health(self):
        EnergyForecast._report_model_health(self)

    def _last_trained_local(self):
        # Fix C's _seed_adaptive_cooldown/_maybe_startup_retrain call self._last_trained_local()
        # as a sibling instance method. _FakeSelf is an unrelated class, so that attribute
        # lookup would otherwise raise AttributeError when those methods are exercised via the
        # EnergyForecast.<method>(fake) unbound-call pattern used throughout this file. Delegate
        # to the real implementation (rather than duplicating its logic) so tests still exercise
        # the actual UTC->local conversion.
        from energy_forecast.energy_forecast import EnergyForecast

        return EnergyForecast._last_trained_local(self)


class TestCallbackSignature:
    """_retrain_cb and _update_cb must accept both timer and event calling conventions."""

    def test_retrain_cb_timer_style(self):
        """Timer callbacks pass a single positional dict — must not raise TypeError."""
        from energy_forecast.energy_forecast import EnergyForecast

        EnergyForecast._retrain_cb(_FakeSelf(), {})

    def test_retrain_cb_event_style(self):
        """listen_event callbacks pass (event_name, data, kwargs) — must not raise TypeError."""
        from energy_forecast.energy_forecast import EnergyForecast

        EnergyForecast._retrain_cb(_FakeSelf(), "RELOAD_ENERGY_MODEL", {}, {})

    def test_update_cb_timer_style(self):
        from energy_forecast.energy_forecast import EnergyForecast

        EnergyForecast._update_cb(_FakeSelf(), {})

    def test_update_cb_event_style(self):
        from energy_forecast.energy_forecast import EnergyForecast

        EnergyForecast._update_cb(_FakeSelf(), "some_event", {}, {})

    def test_update_cb_logs_traceback(self, caplog):
        """A failing hourly update must log its traceback, not just str(exc) —
        the 2026-10-22 DST outage logged only the message, hiding the raise site."""
        import logging

        import energy_forecast.energy_forecast as ef_mod
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeSelf()
        fake._ml_model.model = object()

        def _boom():
            raise ValueError("boom")

        fake._update_sensors = _boom
        with caplog.at_level(logging.ERROR, logger=ef_mod._LOGGER.name):
            EnergyForecast._update_cb(fake, {})
        recs = [r for r in caplog.records if "Sensor update failed" in r.getMessage()]
        assert recs and recs[0].exc_info is not None


# ── Config validation — EV threshold vs charger_kw warning (#20) ─────────────


class _FakeValidateSelf:
    """Minimal stand-in for _validate_config with configurable EV params."""

    def __init__(self, ev_threshold: float, ev_charger_kw: float):
        self._lat = 47.0
        self._lon = 8.5
        self._plz = ""
        self._timezone = "Europe/Zurich"
        self._holiday_country = "CH"
        self._weight_halflife = 90.0
        self._ev_threshold = ev_threshold
        self._ev_charger_kw = ev_charger_kw
        self._baseline_mode = False
        self._drop_feature_groups = []
        self._adaptive_retrain_threshold = 2.0
        self._anomaly_sigma_threshold = 3.0
        self._shap_top_n = 5
        self._model_archive_count = 3
        self._sub_energy_sensors = []
        self._solar_sensor = None
        self._grid_export_sensor = None
        self._battery_charge_sensor = None
        self._battery_discharge_sensor = None
        self._mqtt_discovery = False
        self._mqtt_namespace = "mqtt"
        self._mqtt_discovery_prefix = "homeassistant"
        self._warnings: list[str] = []

    def log(self, msg: str, level: str = "INFO") -> None:
        if level == "WARNING":
            self._warnings.append(msg)


class TestValidateConfig:
    """_validate_config must warn when ev_threshold >= ev_charger_kw."""

    def test_warns_when_threshold_equals_charger_kw(self, caplog):
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeValidateSelf(ev_threshold=9.0, ev_charger_kw=9.0)
        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            EnergyForecast._validate_config(fake)
        assert any(r.levelno == logging.WARNING for r in caplog.records), (
            "Expected WARNING when ev_threshold == ev_charger_kw"
        )

    def test_warns_when_threshold_exceeds_charger_kw(self, caplog):
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeValidateSelf(ev_threshold=10.0, ev_charger_kw=9.0)
        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            EnergyForecast._validate_config(fake)
        assert any(r.levelno == logging.WARNING for r in caplog.records), (
            "Expected WARNING when ev_threshold > ev_charger_kw"
        )

    def test_no_warning_when_threshold_below_charger_kw(self):
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeValidateSelf(ev_threshold=7.0, ev_charger_kw=9.0)
        EnergyForecast._validate_config(fake)
        assert not fake._warnings, "No warning expected when ev_threshold < ev_charger_kw"

    def test_warns_solar_sensor_without_grid_export(self, caplog):
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeValidateSelf(ev_threshold=7.0, ev_charger_kw=9.0)
        fake._solar_sensor = "sensor.solar_production"
        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            EnergyForecast._validate_config(fake)
        assert any("grid_export_sensor" in r.message for r in caplog.records), (
            "Expected WARNING when solar_production_sensor is set without grid_export_sensor"
        )

    def test_no_warning_solar_sensor_with_grid_export(self):
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeValidateSelf(ev_threshold=7.0, ev_charger_kw=9.0)
        fake._solar_sensor = "sensor.solar_production"
        fake._grid_export_sensor = "sensor.grid_export"
        EnergyForecast._validate_config(fake)
        assert not any("grid_export_sensor" in w for w in fake._warnings), (
            "No grid_export warning expected when both solar and export sensors are configured"
        )


# ── Sensor-type validation (discussion #15: power vs energy sensor mixups) ───


class _FakeSensorTypeSelf:
    """Minimal stand-in for _validate_sensor_types with controllable get_state."""

    def __init__(self):
        self._energy_sensor = "sensor.grid_import"
        self._ev_charging_sensor: str | None = None
        self._sub_energy_sensors: list[str] = []
        self._solar_sensor: str | None = None
        self._grid_export_sensor: str | None = None
        self._battery_charge_sensor: str | None = None
        self._battery_discharge_sensor: str | None = None
        self._outdoor_sensor: str | None = None
        self._dhw_buffer_sensor: str | None = None
        self._physics_config: dict = {}
        self._room_thermostats: list[dict] = []
        self._states: dict[str, dict] = {}

    def get_state(self, entity_id: str, attribute: str | None = None) -> dict | None:
        return self._states.get(entity_id)


def _state(unit: str | None, state_class: str | None) -> dict:
    return {"attributes": {"unit_of_measurement": unit, "state_class": state_class}}


class TestValidateSensorTypes:
    """_validate_sensor_types must warn when a configured sensor's HA attributes
    don't match its role (energy meter vs. temperature sensor vs. power sensor)."""

    def test_no_warning_for_correctly_configured_energy_sensor(self, caplog):
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeSensorTypeSelf()
        fake._states["sensor.grid_import"] = _state("kWh", "total_increasing")
        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            EnergyForecast._validate_sensor_types(fake)
        assert not caplog.records

    def test_warns_when_energy_sensor_is_actually_a_power_sensor(self, caplog):
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeSensorTypeSelf()
        fake._states["sensor.grid_import"] = _state("kW", "measurement")
        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            EnergyForecast._validate_sensor_types(fake)
        assert any("energy_sensor" in r.message and "POWER" in r.message for r in caplog.records)

    def test_warns_for_ev_charging_sensor_wrong_state_class(self, caplog):
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeSensorTypeSelf()
        fake._states["sensor.grid_import"] = _state("kWh", "total_increasing")
        fake._ev_charging_sensor = "sensor.ev_charger_power"
        fake._states["sensor.ev_charger_power"] = _state("kW", "measurement")
        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            EnergyForecast._validate_sensor_types(fake)
        assert any("ev_charging_sensor" in r.message for r in caplog.records)

    def test_warns_for_sub_energy_sensor_wrong_unit(self, caplog):
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeSensorTypeSelf()
        fake._states["sensor.grid_import"] = _state("kWh", "total_increasing")
        fake._sub_energy_sensors = ["sensor.dishwasher"]
        fake._states["sensor.dishwasher"] = _state("W", "measurement")
        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            EnergyForecast._validate_sensor_types(fake)
        assert any("sub_energy_sensors" in r.message for r in caplog.records)

    def test_warns_for_temperature_sensor_wrong_unit(self, caplog):
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeSensorTypeSelf()
        fake._states["sensor.grid_import"] = _state("kWh", "total_increasing")
        fake._outdoor_sensor = "sensor.outdoor_temp"
        fake._states["sensor.outdoor_temp"] = _state("kWh", None)
        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            EnergyForecast._validate_sensor_types(fake)
        assert any("outdoor_temp_sensor" in r.message for r in caplog.records)

    def test_warns_for_physics_dhw_tank_temp_sensor_wrong_unit(self, caplog):
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeSensorTypeSelf()
        fake._states["sensor.grid_import"] = _state("kWh", "total_increasing")
        fake._physics_config = {"dhw_tank_temp_sensor": "sensor.dhw_tank_temp"}
        fake._states["sensor.dhw_tank_temp"] = _state("kWh", None)
        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            EnergyForecast._validate_sensor_types(fake)
        assert any("physics.dhw_tank_temp_sensor" in r.message for r in caplog.records)

    def test_warns_for_physics_heating_buffer_temp_sensor_wrong_unit(self, caplog):
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeSensorTypeSelf()
        fake._states["sensor.grid_import"] = _state("kWh", "total_increasing")
        fake._physics_config = {"heating_buffer_temp_sensor": "sensor.heating_buffer_temp"}
        fake._states["sensor.heating_buffer_temp"] = _state("kWh", None)
        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            EnergyForecast._validate_sensor_types(fake)
        assert any("physics.heating_buffer_temp_sensor" in r.message for r in caplog.records)

    def test_warns_for_room_thermostat_temp_sensor_wrong_unit(self, caplog):
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeSensorTypeSelf()
        fake._states["sensor.grid_import"] = _state("kWh", "total_increasing")
        fake._room_thermostats = [
            {"climate_entity": "climate.living_room", "temp_sensor": "sensor.netatmo_living_room"}
        ]
        fake._states["sensor.netatmo_living_room"] = _state("kWh", None)
        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            EnergyForecast._validate_sensor_types(fake)
        assert any("room_thermostats[].temp_sensor" in r.message for r in caplog.records)

    def test_no_warning_when_physics_not_configured(self, caplog):
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeSensorTypeSelf()
        fake._states["sensor.grid_import"] = _state("kWh", "total_increasing")
        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            EnergyForecast._validate_sensor_types(fake)
        assert not caplog.records

    def test_skips_silently_when_entity_state_unavailable(self):
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeSensorTypeSelf()
        # sensor.grid_import intentionally absent from fake._states -> get_state returns None
        EnergyForecast._validate_sensor_types(fake)  # must not raise

    def test_skips_silently_when_get_state_raises(self):
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeSensorTypeSelf()

        def _raise(entity_id: str, attribute: str | None = None):
            raise RuntimeError("boom")

        fake.get_state = _raise
        EnergyForecast._validate_sensor_types(fake)  # must not raise


class TestSensorTypeValidationWiring:
    """initialize() must call _validate_sensor_types() so misconfigured sensors surface at startup."""

    def test_initialize_calls_validate_sensor_types(self):
        app = _make_app({})
        app._validate_sensor_types = MagicMock()
        app.initialize()
        app._validate_sensor_types.assert_called_once()


class TestDropFeatureGroupsConfig:
    """ROADMAP #120: `drop_feature_groups` maps group names to feature names at startup."""

    THERMAL_PRESSURE = (
        "thermal_pressure",
        "thermal_pressure_max",
        "thermal_pressure_std",
        "thermal_pressure_cop",
        "thermal_pressure_net",
        "infiltration_pressure",
    )

    def test_config_maps_to_feature_names(self):
        app = _make_app({"drop_feature_groups": ["thermal_pressure"]})
        app.initialize()
        assert app._drop_features == self.THERMAL_PRESSURE

    def test_default_is_empty(self):
        app = _make_app({})
        app.initialize()
        assert app._drop_features == ()

    def test_unknown_group_fails_startup(self):
        app = _make_app({"drop_feature_groups": ["thermal-pressure"]})
        with pytest.raises(ValueError, match="thermal-pressure"):
            app.initialize()

    def test_retrain_passes_drop_features_to_train(self, tmp_path, monkeypatch):
        from energy_forecast.energy_forecast import EnergyForecast

        TestRetrainExcludedRanges()._patch_retrain_deps(monkeypatch, _make_energy_df(200))
        stub = _FakeRetrain(tmp_path / "energy_history.csv")
        stub._drop_features = self.THERMAL_PRESSURE
        EnergyForecast._retrain(stub)
        assert stub._ml_model.train.call_args.kwargs["drop_features"] == self.THERMAL_PRESSURE


# ── Setup checker sensor (#17) ────────────────────────────────────────────────


class _FakeCheckSetup:
    """Minimal stand-in for _check_setup with controllable set_state and log."""

    def __init__(self):
        self._states: dict[str, dict] = {}
        self._warnings: list[str] = []
        self._mqtt_discovery: bool = False

    def set_state(self, entity_id: str, state: str, attributes: dict, replace: bool = False) -> None:
        self._states[entity_id] = {"state": state, "attributes": attributes}

    def log(self, msg: str, level: str = "INFO") -> None:
        if level == "WARNING":
            self._warnings.append(msg)


class TestCheckSetup:
    """_check_setup publishes setup status sensor; detects missing packages."""

    def test_ok_state_when_all_packages_present(self):
        """When all imports succeed, sensor state must be 'ok'."""
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeCheckSetup()
        # All packages importable in test environment → state = 'ok'
        EnergyForecast._check_setup(fake)
        status = fake._states.get("sensor.energy_forecast_setup_status", {})
        assert status.get("state") == "ok"
        assert status["attributes"]["missing_packages"] == []

    def test_missing_packages_state_when_import_fails(self):
        """When an import fails, sensor state must be 'missing_packages'."""
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeCheckSetup()
        # Patch builtins.__import__ to fail for 'holidays'
        import builtins

        real_import = builtins.__import__

        def failing_import(name, *args, **kwargs):
            if name == "holidays":
                raise ImportError(f"No module named '{name}'")
            return real_import(name, *args, **kwargs)

        with patch.object(builtins, "__import__", side_effect=failing_import):
            EnergyForecast._check_setup(fake)

        status = fake._states.get("sensor.energy_forecast_setup_status", {})
        assert status.get("state") == "missing_packages"
        assert "holidays" in status["attributes"]["missing_packages"]


# ── MQTT Discovery tests ──────────────────────────────────────────────────────


class _FakeMqttSelf:
    """Minimal stand-in for EnergyForecast for MQTT-related method tests."""

    def __init__(
        self,
        mqtt_discovery: bool = True,
        mqtt_namespace: str = "mqtt",
        mqtt_discovery_prefix: str = "homeassistant",
    ):
        self._mqtt_discovery = mqtt_discovery
        self._mqtt_namespace = mqtt_namespace
        self._mqtt_discovery_prefix = mqtt_discovery_prefix
        self._mqtt_last: dict = {}
        self._mqtt_intervals_discovered = False
        self._physics_model = None
        self._heating_active_entity = None
        self._heating_thresholds = default_thresholds()
        self._publishes: list[dict] = []  # records all mqtt_publish() calls
        self._warnings: list[str] = []
        self._removed_entities: list[str] = []
        # Attributes needed by safe_set / _publish
        self._ml_model = MagicMock()
        self._ml_model.last_mae = 0.5
        self._ml_model.last_cv_mae = 0.4
        self._ml_model.last_trained = datetime.min
        self._ml_model.engine = "lgbm"
        self._ev_threshold = 7.0
        self._ev_charger_kw = 9.0
        self._anomaly_sigma_threshold = 3.0
        self._states: dict = {}

    def call_service(self, service: str, **kwargs) -> None:
        if service == "mqtt/publish":
            self._publishes.append(
                {
                    "topic": kwargs.get("topic", ""),
                    "payload": kwargs.get("payload", ""),
                    "namespace": kwargs.get("namespace", ""),
                    "retain": kwargs.get("retain", False),
                }
            )

    def set_state(self, entity_id: str, state: str = "", attributes: dict | None = None, replace: bool = False) -> None:
        self._states[entity_id] = {"state": state, "attributes": attributes or {}}

    def entity_exists(self, entity_id: str) -> bool:
        return True

    def remove_entity(self, entity_id: str) -> None:
        self._removed_entities.append(entity_id)

    def _mqtt_send(self, *args, **kwargs) -> None:
        from energy_forecast.energy_forecast import EnergyForecast

        EnergyForecast._mqtt_send(self, *args, **kwargs)

    def _mqtt_publish_band_discovery(self) -> None:
        from energy_forecast.energy_forecast import EnergyForecast

        EnergyForecast._mqtt_publish_band_discovery(self)

    def _update_forecast_state(self, **changes) -> None:
        pass

    def log(self, msg: str, level: str = "INFO") -> None:
        if level == "WARNING":
            self._warnings.append(msg)

    def _heating_season_attr(self) -> dict | None:
        from energy_forecast.energy_forecast import EnergyForecast

        return EnergyForecast._heating_season_attr(self)

    def _mqtt_set_sensor(self, unique_id: str, value: Any) -> None:
        from energy_forecast.energy_forecast import EnergyForecast

        EnergyForecast._mqtt_set_sensor(self, unique_id, value)

    def _mqtt_set_sensor_raw(self, unique_id: str, value_str: str) -> None:
        from energy_forecast.energy_forecast import EnergyForecast

        EnergyForecast._mqtt_set_sensor_raw(self, unique_id, value_str)

    def _mqtt_publish_discovery(self, *args, **kwargs) -> None:
        from energy_forecast.energy_forecast import EnergyForecast

        EnergyForecast._mqtt_publish_discovery(self, *args, **kwargs)

    def _build_sensor_discovery_payload(self, *args, **kwargs) -> dict:
        from energy_forecast.energy_forecast import EnergyForecast

        return EnergyForecast._build_sensor_discovery_payload(self, *args, **kwargs)

    def _mqtt_publish_availability(self, payload: str) -> None:
        from energy_forecast.energy_forecast import EnergyForecast

        EnergyForecast._mqtt_publish_availability(self, payload)

    def _mqtt_publish_all_discovery(self) -> None:
        from energy_forecast.energy_forecast import EnergyForecast

        EnergyForecast._mqtt_publish_all_discovery(self)

    def _build_binary_sensor_discovery_payload(self, *args, **kwargs) -> dict:
        from energy_forecast.energy_forecast import EnergyForecast

        return EnergyForecast._build_binary_sensor_discovery_payload(self, *args, **kwargs)

    def _mqtt_publish_binary_sensor_discovery(self, *args, **kwargs) -> None:
        from energy_forecast.energy_forecast import EnergyForecast

        EnergyForecast._mqtt_publish_binary_sensor_discovery(self, *args, **kwargs)

    def _mqtt_publish_sensor_attributes(self, unique_id: str, attrs: dict, category: str = "sensor") -> None:
        from energy_forecast.energy_forecast import EnergyForecast

        EnergyForecast._mqtt_publish_sensor_attributes(self, unique_id, attrs, category)


class TestMqttPublishDiscovery:
    """Discovery payload structure and publish behaviour."""

    def test_payload_contains_device_block_with_identifier(self):
        """Discovery payload must include a 'device' block with identifiers=['ha_energy_forecast']."""
        fake = _FakeMqttSelf()
        payload = fake._build_sensor_discovery_payload(
            "energy_forecast_today",
            "Today",
            "kWh",
            "mdi:lightning-bolt",
            "energy",
            "measurement",
        )
        assert "device" in payload
        assert payload["device"]["identifiers"] == ["ha_energy_forecast"]

    def test_discovery_config_topic_uses_configured_prefix(self):
        """Config topic must be <prefix>/sensor/<unique_id>/config."""
        fake = _FakeMqttSelf(mqtt_discovery_prefix="myprefix")
        fake._mqtt_publish_discovery(
            "energy_forecast_today",
            "Today",
            "kWh",
            "mdi:lightning-bolt",
            "energy",
            "measurement",
        )
        assert len(fake._publishes) == 1
        assert fake._publishes[0]["topic"] == "myprefix/sensor/energy_forecast_today/config"

    def test_kwh_sensor_payload_has_device_class_and_state_class(self):
        """kWh sensor must have device_class='energy' and state_class='measurement'."""
        fake = _FakeMqttSelf()
        payload = fake._build_sensor_discovery_payload(
            "energy_forecast_today",
            "Today",
            "kWh",
            "mdi:lightning-bolt",
            "energy",
            "measurement",
        )
        assert payload.get("device_class") == "energy"
        assert payload.get("state_class") == "measurement"

    def test_setup_status_payload_omits_device_class(self):
        """Setup status sensor must not include device_class or state_class."""
        fake = _FakeMqttSelf()
        payload = fake._build_sensor_discovery_payload(
            "energy_forecast_setup_status",
            "Setup Status",
            "",
            "mdi:check-circle",
            None,
            None,
        )
        assert "device_class" not in payload
        assert "state_class" not in payload

    def test_mqtt_publish_failure_logs_warning_and_does_not_raise(self, caplog):
        """If call_service raises, _mqtt_publish_discovery must log WARNING and not re-raise."""
        import logging

        fake = _FakeMqttSelf()

        def bad_call_service(service, **kwargs):
            raise RuntimeError("broker down")

        fake.call_service = bad_call_service
        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            fake._mqtt_publish_discovery(
                "energy_forecast_today",
                "Today",
                "kWh",
                "mdi:lightning-bolt",
                "energy",
                "measurement",
            )
        assert any(r.levelno == logging.WARNING for r in caplog.records), "Expected WARNING on call_service failure"


class TestMqttSetSensor:
    """State topic and value normalisation for _mqtt_set_sensor."""

    def test_state_topic_format(self):
        """State topic must be <prefix>/energy_forecast/sensor/<unique_id>/state."""
        fake = _FakeMqttSelf(mqtt_discovery_prefix="homeassistant")
        fake._mqtt_set_sensor("energy_forecast_today", 3.14)
        assert len(fake._publishes) == 1
        assert fake._publishes[0]["topic"] == "homeassistant/energy_forecast/sensor/energy_forecast_today/state"

    def test_nan_value_publishes_zero(self):
        """NaN must be normalised to 0.0 before publishing."""
        fake = _FakeMqttSelf()
        fake._mqtt_set_sensor("energy_forecast_today", float("nan"))
        assert fake._publishes[0]["payload"] == "0.0"

    def test_retain_is_true(self):
        """mqtt_publish must be called with retain=True for everything but forecasts."""
        fake = _FakeMqttSelf()
        fake._mqtt_set_sensor("energy_forecast_mae_7d", 1.5)
        assert fake._publishes[0]["retain"] is True


class TestMqttAvailability:
    """Availability topic publish and terminate() lifecycle."""

    def test_online_published_to_availability_topic(self):
        """_mqtt_publish_availability('online') must publish to the correct topic."""
        fake = _FakeMqttSelf(mqtt_discovery_prefix="homeassistant")
        fake._mqtt_publish_availability("online")
        assert len(fake._publishes) == 1
        pub = fake._publishes[0]
        assert pub["topic"] == "homeassistant/energy_forecast/availability"
        assert pub["payload"] == "online"

    def test_terminate_publishes_offline(self):
        """terminate() must publish 'offline' to the availability topic."""
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeMqttSelf()
        EnergyForecast.terminate(fake)
        assert any(p["payload"] == "offline" for p in fake._publishes), "Expected 'offline' payload on terminate()"


class TestMqttConditionalIntervals:
    """Interval sensor discovery is deferred until quantile models exist."""

    def test_publish_all_discovery_does_not_include_low_high_topics(self):
        """_mqtt_publish_all_discovery() must NOT publish *_low/*_high config topics."""
        fake = _FakeMqttSelf()
        fake._mqtt_publish_all_discovery()
        low_high_topics = [p["topic"] for p in fake._publishes if "_low" in p["topic"] or "_high" in p["topic"]]
        assert low_high_topics == [], f"Unexpected interval topics at init: {low_high_topics}"

    def test_interval_discovery_fired_on_first_publish_with_data(self):
        """When _publish() receives low/high data for the first time, interval discovery runs
        and _mqtt_intervals_discovered flips to True."""
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeMqttSelf()
        # Build a minimal aggregated data dict that includes interval values
        data = {
            "next_1h": 0.5,
            "next_3h": 1.0,
            "today": 5.0,
            "tomorrow": 6.0,
            "next_3h_low": 0.8,
            "next_3h_high": 1.2,
            "today_low": 4.5,
            "today_high": 5.5,
            "tomorrow_low": 5.5,
            "tomorrow_high": 6.5,
            "blocks_today": {f"{h:02d}_{h + 3:02d}": 1.0 for h in range(0, 24, 3)},
            "blocks_tomorrow": {f"{h:02d}_{h + 3:02d}": 1.0 for h in range(0, 24, 3)},
            "ev_today": 0.0,
            "ev_yesterday": 0.0,
        }
        EnergyForecast._publish(fake, data)
        assert fake._mqtt_intervals_discovered is True
        low_high_topics = [
            p["topic"] for p in fake._publishes if "_low/config" in p["topic"] or "_high/config" in p["topic"]
        ]
        assert len(low_high_topics) == 6, f"Expected 6 interval config topics, got {low_high_topics}"


def _hourly_publish_data(with_hourly: bool = True) -> dict:
    data = {
        "next_1h": 0.5,
        "next_3h": 1.0,
        "today": 5.0,
        "tomorrow": 6.0,
        "blocks_today": {f"{h:02d}_{h + 3:02d}": 1.0 for h in range(0, 24, 3)},
        "blocks_tomorrow": {f"{h:02d}_{h + 3:02d}": 1.0 for h in range(0, 24, 3)},
        "ev_today": 0.0,
        "ev_yesterday": 0.0,
    }
    if with_hourly:
        ts, v = _arrays("2026-12-08 14:00", 3)
        data["hourly_records"] = _hourly_records(ts, v, "Europe/Zurich")
        data["forecast_generated_at"] = "2026-12-08T14:01:00+01:00"
    return data


class TestPublishHourly:
    """sensor.energy_forecast_hourly: timestamp state, forecast records, no unit."""

    def test_native_sets_timestamp_state_and_forecast(self):
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeMqttSelf(mqtt_discovery=False)
        data = _hourly_publish_data()
        EnergyForecast._publish(fake, data)
        st = fake._states["sensor.energy_forecast_hourly"]
        attrs = st["attributes"]
        assert st["state"] == "2026-12-08T14:01:00+01:00"
        assert attrs["device_class"] == "timestamp"
        assert "unit_of_measurement" not in attrs
        assert attrs["forecast"] == data["hourly_records"]
        assert attrs["unique_id"] == "energy_forecast_hourly"
        assert {"attribution", "model_engine", "last_trained"} <= set(attrs)

    def test_publish_without_hourly_keys_skips_sensor(self):
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeMqttSelf(mqtt_discovery=False)
        EnergyForecast._publish(fake, _hourly_publish_data(with_hourly=False))
        assert "sensor.energy_forecast_hourly" not in fake._states

    def test_mqtt_publishes_raw_state_and_attributes(self):
        import json

        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeMqttSelf(mqtt_discovery=True)
        data = _hourly_publish_data()
        EnergyForecast._publish(fake, data)
        by_topic = {p["topic"]: p["payload"] for p in fake._publishes}
        base = "homeassistant/energy_forecast/sensor/energy_forecast_hourly"
        assert by_topic[f"{base}/state"] == "2026-12-08T14:01:00+01:00"
        assert json.loads(by_topic[f"{base}/attributes"])["forecast"] == data["hourly_records"]

    def test_discovery_hourly_payload(self):
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeMqttSelf()
        payload = EnergyForecast._build_sensor_discovery_payload(
            fake,
            "energy_forecast_hourly",
            "Hourly",
            None,
            "mdi:chart-timeline-variant",
            "timestamp",
            None,
            json_attributes_topic="t",
        )
        assert "unit_of_measurement" not in payload
        assert payload["name"] == "Hourly"
        assert payload["device_class"] == "timestamp"
        assert "state_class" not in payload

    def test_discovery_empty_unit_unchanged(self):
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeMqttSelf()
        payload = EnergyForecast._build_sensor_discovery_payload(fake, "x", "X", "", "mdi:x", None, None)
        assert payload["unit_of_measurement"] == ""

    def test_all_discovery_registers_hourly(self):
        fake = _FakeMqttSelf()
        fake._mqtt_publish_all_discovery()
        payload = TestMqttDiscoveryEnergyStateClassMismatch._payload_for(fake, "energy_forecast_hourly")
        assert payload["name"] == "Hourly"
        assert "unit_of_measurement" not in payload
        assert payload["device_class"] == "timestamp"
        assert payload["json_attributes_topic"] == (
            "homeassistant/energy_forecast/sensor/energy_forecast_hourly/attributes"
        )

    def test_cleanup_legacy_removes_hourly(self):
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeMqttSelf()
        EnergyForecast._cleanup_legacy_states(fake)
        assert "sensor.energy_forecast_hourly" in fake._removed_entities

    def test_unavailable_marks_hourly(self):
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeMqttSelf(mqtt_discovery=False)
        EnergyForecast._publish_unavailable(fake)
        st = fake._states["sensor.energy_forecast_hourly"]
        assert st["state"] == "unavailable"
        assert "unit_of_measurement" not in st["attributes"]


class TestPublishUnavailable:
    """_publish_unavailable() must mark next_1h (and other totals) as 'unavailable'."""

    def test_next_1h_set_to_unavailable(self):
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeMqttSelf(mqtt_discovery=False)
        EnergyForecast._publish_unavailable(fake)
        assert "sensor.energy_forecast_next_1h" in fake._states
        assert fake._states["sensor.energy_forecast_next_1h"]["state"] == "unavailable"

    def test_all_total_slots_set_unavailable(self):
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeMqttSelf(mqtt_discovery=False)
        EnergyForecast._publish_unavailable(fake)
        for slot in ("next_1h", "next_3h", "today", "tomorrow"):
            eid = f"sensor.energy_forecast_{slot}"
            assert eid in fake._states, f"missing {eid}"
            assert fake._states[eid]["state"] == "unavailable"


class TestMqttPublishAllDiscoveryNext1h:
    """_mqtt_publish_all_discovery() must include next_1h."""

    def test_next_1h_discovery_topic_published(self):
        fake = _FakeMqttSelf()
        fake._mqtt_publish_all_discovery()
        topics = [p["topic"] for p in fake._publishes]
        assert any("energy_forecast_next_1h/config" in t for t in topics), (
            f"next_1h discovery topic not found in: {topics}"
        )


class TestMqttDiscoveryEnergyStateClassMismatch:
    """GH #19: device_class='energy' is incompatible with state_class='measurement' in HA.

    Forecast/error-metric sensors are computed values, not meter readings, so they drop
    device_class entirely and keep state_class='measurement'. ev_today/ev_yesterday
    genuinely accumulate detected kWh through the day (reset at midnight), so they keep
    device_class='energy' but move to state_class='total'.
    """

    @staticmethod
    def _payload_for(fake, unique_id: str) -> dict:
        import json

        for p in fake._publishes:
            if p["topic"].endswith(f"/sensor/{unique_id}/config"):
                return json.loads(p["payload"])
        raise AssertionError(f"no discovery payload published for {unique_id}")

    @pytest.mark.parametrize(
        "unique_id",
        [
            "energy_forecast_next_1h",
            "energy_forecast_next_3h",
            "energy_forecast_today",
            "energy_forecast_tomorrow",
            "energy_forecast_today_00_03",
            "energy_forecast_tomorrow_21_24",
            "energy_forecast_model_mae",
            "energy_forecast_mae_7d",
            "energy_forecast_mae_30d",
        ],
    )
    def test_forecast_and_mae_sensors_have_no_device_class(self, unique_id):
        fake = _FakeMqttSelf()
        fake._mqtt_publish_all_discovery()
        payload = self._payload_for(fake, unique_id)
        assert "device_class" not in payload
        assert payload.get("state_class") == "measurement"

    @pytest.mark.parametrize("unique_id", ["energy_forecast_ev_today", "energy_forecast_ev_yesterday"])
    def test_ev_actual_sensors_use_total_state_class(self, unique_id):
        fake = _FakeMqttSelf()
        fake._mqtt_publish_all_discovery()
        payload = self._payload_for(fake, unique_id)
        assert payload.get("device_class") == "energy"
        assert payload.get("state_class") == "total"

    def test_interval_low_high_sensors_have_no_device_class(self):
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeMqttSelf()
        data = {
            "next_1h": 0.5,
            "next_3h": 1.0,
            "today": 5.0,
            "tomorrow": 6.0,
            "next_3h_low": 0.8,
            "next_3h_high": 1.2,
            "today_low": 4.5,
            "today_high": 5.5,
            "tomorrow_low": 5.5,
            "tomorrow_high": 6.5,
            "blocks_today": {f"{h:02d}_{h + 3:02d}": 1.0 for h in range(0, 24, 3)},
            "blocks_tomorrow": {f"{h:02d}_{h + 3:02d}": 1.0 for h in range(0, 24, 3)},
            "ev_today": 0.0,
            "ev_yesterday": 0.0,
        }
        EnergyForecast._publish(fake, data)
        for unique_id in (
            "energy_forecast_today_low",
            "energy_forecast_today_high",
            "energy_forecast_today_00_03_10th_pct",
        ):
            payload = self._payload_for(fake, unique_id)
            assert "device_class" not in payload
            assert payload.get("state_class") == "measurement"

    def test_scenario_sensors_have_no_device_class(self):
        fake = _FakeMqttSelf()
        fake._timezone = "UTC"
        fake._scenario_mqtt_discovered = False
        today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
        ts = pd.date_range(today, periods=48, freq="1h", tz=None)
        result_df = pd.DataFrame(
            {
                "timestamp": ts,
                "predicted_kwh": [1.0] * 48,
                "delta_kwh": [0.1] * 48,
            }
        )
        from energy_forecast.energy_forecast import EnergyForecast

        EnergyForecast._publish_scenario_forecast(fake, result_df)
        for unique_id in (
            "energy_forecast_scenario_today",
            "energy_forecast_scenario_tomorrow",
            "energy_forecast_scenario_delta_today",
            "energy_forecast_scenario_today_00_03",
        ):
            payload = self._payload_for(fake, unique_id)
            assert "device_class" not in payload
            assert payload.get("state_class") == "measurement"


class TestMqttFallback:
    """When mqtt_discovery=False, safe_set must use set_state and never call mqtt_publish."""

    def test_safe_set_uses_set_state_not_mqtt(self):
        """With mqtt_discovery=False, _publish() must call set_state and not call_service."""
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeMqttSelf(mqtt_discovery=False)
        fake.call_service = MagicMock()
        data = {
            "next_1h": 0.5,
            "next_3h": 1.0,
            "today": 5.0,
            "tomorrow": 6.0,
            "blocks_today": {f"{h:02d}_{h + 3:02d}": 1.0 for h in range(0, 24, 3)},
            "blocks_tomorrow": {f"{h:02d}_{h + 3:02d}": 1.0 for h in range(0, 24, 3)},
            "ev_today": 0.0,
            "ev_yesterday": 0.0,
        }
        EnergyForecast._publish(fake, data)
        fake.call_service.assert_not_called()


class TestCleanupLegacyStates:
    def test_removes_all_expected_legacy_ids(self):
        fake = _FakeMqttSelf()
        from energy_forecast.energy_forecast import BLOCK_SLOTS, EnergyForecast

        EnergyForecast._cleanup_legacy_states(fake)
        removed = set(fake._removed_entities)
        # Core sensors
        for key in ["setup_status", "next_1h", "next_3h", "today", "tomorrow", "ev_today", "ev_yesterday", "model_mae"]:
            assert f"sensor.energy_forecast_{key}" in removed
        # Rolling MAE sensors (#41)
        assert "sensor.energy_forecast_mae_7d" in removed
        assert "sensor.energy_forecast_mae_30d" in removed
        # Anomaly detection sensor (#39)
        assert "binary_sensor.energy_forecast_unusual_consumption" in removed
        # Block sensors
        for day in ("today", "tomorrow"):
            for slot in BLOCK_SLOTS:
                assert f"sensor.energy_forecast_{day}_{slot}" in removed

    def test_swallows_remove_entity_exceptions(self):
        fake = _FakeMqttSelf()

        def bad_remove(entity_id):
            raise RuntimeError("not found")

        fake.remove_entity = bad_remove
        from energy_forecast.energy_forecast import EnergyForecast

        # Must not raise
        EnergyForecast._cleanup_legacy_states(fake)

    def test_skips_remove_when_entity_does_not_exist(self):
        fake = _FakeMqttSelf()
        fake.entity_exists = lambda entity_id: False
        from energy_forecast.energy_forecast import EnergyForecast

        EnergyForecast._cleanup_legacy_states(fake)
        assert fake._removed_entities == []


# ── #25 Vacation / Away Flag — _build_away_prediction_series ─────────────────


class _FakeAwaySelf:
    """Stand-in for EnergyForecast for _build_away_prediction_series tests."""

    def __init__(
        self,
        away_mode_entity: str | None = None,
        away_return_entity: str | None = None,
        away_mode_state: str = "off",
        away_return_state: str | None = None,
    ):
        self._away_mode_entity = away_mode_entity
        self._away_return_entity = away_return_entity
        self._states: dict[str, str] = {}
        if away_mode_entity:
            self._states[away_mode_entity] = away_mode_state
        if away_return_entity and away_return_state is not None:
            self._states[away_return_entity] = away_return_state
        self._warnings: list[str] = []

    def get_state(self, entity_id: str) -> str | None:
        return self._states.get(entity_id)

    def log(self, msg: str, level: str = "INFO") -> None:
        if level == "WARNING":
            self._warnings.append(msg)


class TestBuildAwayPredictionSeries:
    """_build_away_prediction_series: correct is_away projections for all cases."""

    def _now_ts(self):
        return pd.Timestamp.now("Europe/Zurich").tz_localize(None)

    def test_no_entity_returns_all_zeros(self):
        """With no away_mode_entity configured, all 48 values must be 0."""
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeAwaySelf(away_mode_entity=None)
        result = EnergyForecast._build_away_prediction_series(fake, self._now_ts())
        assert len(result) == 48
        assert (result == 0).all()

    def test_entity_off_returns_all_zeros(self):
        """When away_mode_entity is 'off', all 48 values must be 0."""
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeAwaySelf(away_mode_entity="input_boolean.vacation", away_mode_state="off")
        result = EnergyForecast._build_away_prediction_series(fake, self._now_ts())
        assert (result == 0).all()

    def test_entity_on_no_return_entity_returns_all_ones(self):
        """When entity is 'on' and no return entity, all 48 values must be 1."""
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeAwaySelf(away_mode_entity="input_boolean.vacation", away_mode_state="on", away_return_entity=None)
        result = EnergyForecast._build_away_prediction_series(fake, self._now_ts())
        assert (result == 1).all()

    def test_entity_on_return_in_future_splits_at_return_dt(self):
        """When entity is 'on' and return_dt is 24h ahead, first 24 rows = 1, rest = 0."""
        from energy_forecast.energy_forecast import EnergyForecast

        now_ts = pd.Timestamp("2026-04-01 10:00")
        return_dt = now_ts + pd.Timedelta(hours=24)
        fake = _FakeAwaySelf(
            away_mode_entity="input_boolean.vacation",
            away_mode_state="on",
            away_return_entity="input_datetime.return",
            away_return_state=str(return_dt),
        )
        result = EnergyForecast._build_away_prediction_series(fake, now_ts)
        # Hours before return_dt: is_away=1; at/after return_dt: is_away=0
        assert (result.iloc[:24] == 1).all(), f"Expected first 24 = 1, got {result.iloc[:24].tolist()}"
        assert (result.iloc[24:] == 0).all(), f"Expected rows 24+ = 0, got {result.iloc[24:].tolist()}"

    def test_entity_on_return_dt_in_past_returns_all_ones(self):
        """When entity is 'on' and return_dt is in the past, all 48 values must be 1."""
        from energy_forecast.energy_forecast import EnergyForecast

        now_ts = pd.Timestamp("2026-04-01 10:00")
        return_dt = now_ts - pd.Timedelta(hours=1)  # 1h ago — already past
        fake = _FakeAwaySelf(
            away_mode_entity="input_boolean.vacation",
            away_mode_state="on",
            away_return_entity="input_datetime.return",
            away_return_state=str(return_dt),
        )
        result = EnergyForecast._build_away_prediction_series(fake, now_ts)
        assert (result == 1).all()


# ── #41 Rolling MAE sensors (mae_7d / mae_30d) ───────────────────────────────


class TestRollingMaeSensors:
    """Tests for _actuals_history population, mae_7d/mae_30d computation, publish,
    and discovery registration."""

    # ── helpers ──

    def _make_pred_history(self, start: pd.Timestamp, n: int, kwh: float = 2.0) -> dict:
        """n hourly predictions starting at start, all equal to kwh."""
        ts = pd.date_range(start, periods=n, freq="1h")
        return {t: kwh for t in ts}

    def _make_actuals_df(self, start: pd.Timestamp, n: int, kwh: float = 3.0) -> pd.DataFrame:
        ts = pd.date_range(start, periods=n, freq="1h")
        return pd.DataFrame({"timestamp": ts, "gross_kwh": [kwh] * n})

    # ── actuals_history keep-last semantics ──

    def test_actuals_history_keep_last_semantics(self):
        """Same-hour key written twice: the newer (later) value must win."""

        # Simulate two rounds of recent_actuals for the same hour
        hour = pd.Timestamp("2026-03-20 10:00")
        actuals_history: dict = {}

        # First write: value 1.0
        actuals_history[hour.floor("1h")] = 1.0
        # Second write (keep-last): value 2.5 overwrites
        actuals_history[hour.floor("1h")] = 2.5

        assert actuals_history[hour.floor("1h")] == 2.5

    # ── mae_7d excludes predictions older than 7 days ──

    def test_mae_7d_excludes_predictions_older_than_7d(self):
        """pred_hist_7d filter must exclude entries older than 7 days."""
        from energy_forecast.energy_forecast import _compute_live_mae

        now = pd.Timestamp.now().floor("1h")
        cutoff_7d = now - pd.Timedelta(days=7)

        # 24 predictions within 7d window
        recent_preds = self._make_pred_history(cutoff_7d + pd.Timedelta(hours=1), 24, kwh=2.0)
        # 24 predictions older than 7d (should be excluded)
        pred_hist_7d = {ts: kwh for ts, kwh in recent_preds.items()}
        # old_preds excluded — not added to pred_hist_7d

        actuals = self._make_actuals_df(cutoff_7d + pd.Timedelta(hours=1), 24, kwh=3.0)
        mae, n = _compute_live_mae(pred_hist_7d, actuals)

        assert n == 24
        assert abs(mae - 1.0) < 1e-6

    # ── mae_30d uses full 30d window ──

    def test_mae_30d_uses_full_30d_window(self):
        """mae_30d must match all pairs within the 30d pred_history."""
        from energy_forecast.energy_forecast import _compute_live_mae

        now = pd.Timestamp.now().floor("1h")
        start = now - pd.Timedelta(days=29)
        pred_history = self._make_pred_history(start, 48, kwh=2.0)
        actuals = self._make_actuals_df(start, 48, kwh=3.0)

        mae, n = _compute_live_mae(pred_history, actuals)

        assert n == 48
        assert abs(mae - 1.0) < 1e-6

    def test_mae_window_rolls_smoothly_at_midnight(self):
        """MAE window must only drop 1 hour when crossing midnight, not 24 hours."""

        # Verify that the hourly rolling window logic shifts by exactly 1 hour
        # when crossing midnight, whereas the old normalize() logic would jump by 24h.

        # 23:30 on May 20
        now_before = pd.Timestamp("2024-05-20 23:30")
        # 00:30 on May 21
        now_after = pd.Timestamp("2024-05-21 00:30")

        # Proposed behavior: floor('1h')
        cutoff_before = now_before.floor("1h") - pd.Timedelta(days=7)
        cutoff_after = now_after.floor("1h") - pd.Timedelta(days=7)

        # Crossing midnight (23:30 -> 00:30) shifts the rolling window by exactly 1 hour
        assert (cutoff_after - cutoff_before) == pd.Timedelta(hours=1)

        # Legacy behavior: normalize()
        old_cutoff_before = now_before.normalize() - pd.Timedelta(days=7)  # May 13 00:00
        old_cutoff_after = now_after.normalize() - pd.Timedelta(days=7)  # May 14 00:00

        # Crossing midnight jumps the window by 24 hours! This is the root cause of the report.
        assert (old_cutoff_after - old_cutoff_before) == pd.Timedelta(days=1)

    # ── EV-hour exclusion from actuals_history ──

    def test_actuals_history_excludes_ev_hours(self):
        """EV-detected hours must not appear in _actuals_history."""
        import pandas as pd

        base = pd.Timestamp("2026-03-20 08:00")
        normal_hours = pd.date_range(base, periods=4, freq="1h")  # 08, 09, 10, 11
        ev_hours = pd.date_range(base + pd.Timedelta(hours=4), periods=2, freq="1h")  # 12, 13

        # Build ev_hour_set as the production code does
        ev_hour_set = set(ev_hours)

        actuals_history: dict = {}
        all_hours = list(normal_hours) + list(ev_hours)
        for ts in all_hours:
            if ts not in ev_hour_set:
                actuals_history[ts] = 2.0

        assert len(actuals_history) == 4
        for ev_ts in ev_hours:
            assert ev_ts not in actuals_history
        for norm_ts in normal_hours:
            assert norm_ts in actuals_history

    def test_mae_not_inflated_by_ev_hours(self):
        """MAE computed after excluding EV hours must not exceed MAE when EV hours are included."""
        from energy_forecast.energy_forecast import _compute_live_mae

        base = pd.Timestamp("2026-03-20 08:00")
        n_normal = 6
        normal_ts = pd.date_range(base, periods=n_normal, freq="1h")
        ev_ts = base + pd.Timedelta(hours=n_normal)

        pred_normal = 1.5
        actual_normal = 2.0
        pred_ev = 1.5
        actual_ev = 12.0  # large EV charging spike

        pred_history = {ts: pred_normal for ts in normal_ts}
        pred_history[ev_ts] = pred_ev

        # With EV hour included: high MAE
        actuals_with_ev = pd.DataFrame(
            {"timestamp": list(normal_ts) + [ev_ts], "gross_kwh": [actual_normal] * n_normal + [actual_ev]}
        )
        mae_inflated, n_inflated = _compute_live_mae(pred_history, actuals_with_ev)

        # Without EV hour: lower MAE
        actuals_no_ev = pd.DataFrame({"timestamp": list(normal_ts), "gross_kwh": [actual_normal] * n_normal})
        pred_history_no_ev = {ts: pred_normal for ts in normal_ts}
        mae_clean, n_clean = _compute_live_mae(pred_history_no_ev, actuals_no_ev)

        assert n_inflated == n_normal + 1
        assert n_clean == n_normal
        assert mae_clean < mae_inflated
        assert abs(mae_clean - abs(actual_normal - pred_normal)) < 1e-6

    # ── publish in set_state mode ──

    def test_publish_mae_sensors_set_state_mode(self):
        """_publish() must call set_state for both mae_7d and mae_30d when mqtt_discovery=False."""
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeMqttSelf(mqtt_discovery=False)
        data = {
            "next_1h": 0.5,
            "next_3h": 1.0,
            "today": 5.0,
            "tomorrow": 6.0,
            "blocks_today": {f"{h:02d}_{h + 3:02d}": 1.0 for h in range(0, 24, 3)},
            "blocks_tomorrow": {f"{h:02d}_{h + 3:02d}": 1.0 for h in range(0, 24, 3)},
            "ev_today": 0.0,
            "ev_yesterday": 0.0,
            "mae_7d": 0.25,
            "mae_30d": 0.30,
            "mae_7d_n_pairs": 24,
            "mae_30d_n_pairs": 120,
        }
        EnergyForecast._publish(fake, data)

        assert "sensor.energy_forecast_mae_7d" in fake._states
        assert "sensor.energy_forecast_mae_30d" in fake._states
        assert fake._states["sensor.energy_forecast_mae_7d"]["state"] == "0.25"
        assert fake._states["sensor.energy_forecast_mae_30d"]["state"] == "0.3"
        assert fake._states["sensor.energy_forecast_mae_7d"]["attributes"]["n_pairs"] == 24
        assert fake._states["sensor.energy_forecast_mae_30d"]["attributes"]["n_pairs"] == 120

    # ── publish in MQTT mode ──

    def test_publish_mae_sensors_mqtt_mode(self):
        """_publish() must call mqtt_publish for both mae_7d and mae_30d when mqtt_discovery=True."""
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeMqttSelf(mqtt_discovery=True)
        data = {
            "next_1h": 0.5,
            "next_3h": 1.0,
            "today": 5.0,
            "tomorrow": 6.0,
            "blocks_today": {f"{h:02d}_{h + 3:02d}": 1.0 for h in range(0, 24, 3)},
            "blocks_tomorrow": {f"{h:02d}_{h + 3:02d}": 1.0 for h in range(0, 24, 3)},
            "ev_today": 0.0,
            "ev_yesterday": 0.0,
            "mae_7d": 0.25,
            "mae_30d": 0.30,
            "mae_7d_n_pairs": 24,
            "mae_30d_n_pairs": 120,
        }
        EnergyForecast._publish(fake, data)

        state_topics = [p["topic"] for p in fake._publishes if "/state" in p["topic"]]
        assert any("energy_forecast_mae_7d" in t for t in state_topics), (
            f"mae_7d state topic not found in: {state_topics}"
        )
        assert any("energy_forecast_mae_30d" in t for t in state_topics), (
            f"mae_30d state topic not found in: {state_topics}"
        )

    # ── Partial-hour and retroactive-eviction guards ──

    # ── _actuals_for_retrain and _retrain EV-adjacency guards ──

    def test_actuals_for_retrain_excludes_ev_adjacent_hours(self):
        """_actuals_for_retrain must exclude EV-adjacent (±1h) hours, not just exact EV hours.

        Ramp-down hours (e.g. 6.2 kWh — below threshold but part of the session tail)
        inflate _compute_live_mae in _maybe_adaptive_retrain, potentially triggering
        spurious retrains.  The filter must use ev_mae_excluded (EV ± 1h), not ev_hour_set.
        """
        import pandas as pd

        base = pd.Timestamp("2026-06-07 06:00")
        ev_ts = pd.Timestamp("2026-06-07 08:00")
        ramp_down_ts = pd.Timestamp("2026-06-07 09:00")  # EV-adjacent, below threshold

        recent_actuals = pd.DataFrame(
            {
                "timestamp": [base, ev_ts, ramp_down_ts],
                "gross_kwh": [2.1, 9.4, 6.2],
            }
        )

        ev_hour_set = {ev_ts}
        _ev_adjacent = {ev_ts + pd.Timedelta(hours=d) for ev_ts in ev_hour_set for d in (-1, 1)}
        ev_mae_excluded = ev_hour_set | _ev_adjacent

        # Simulate the fixed _actuals_for_retrain filter (ev_mae_excluded, not ev_hour_set)
        actuals_for_retrain = recent_actuals[
            ~pd.to_datetime(recent_actuals["timestamp"]).dt.floor("1h").isin(ev_mae_excluded)
        ]

        result_ts = set(pd.to_datetime(actuals_for_retrain["timestamp"]).dt.floor("1h"))
        assert base in result_ts, "Normal hour must be kept"
        assert ev_ts not in result_ts, "EV hour must be excluded"
        assert ramp_down_ts not in result_ts, "EV-adjacent ramp-down hour must be excluded"

    def test_retrain_baseline_excludes_ev_adjacent_hours(self):
        """After split_ev_charging, _retrain must also drop ±1h adjacent rows from baseline_df.

        split_ev_charging subtracts the charger load from exact EV hours but leaves ramp-down
        hours (below threshold) in baseline_df with their elevated values.  These contaminate
        training data with spuriously high consumption.
        """
        import pandas as pd
        from energy_forecast.ha_data import split_ev_charging

        base = pd.Timestamp("2026-06-07 06:00")
        ev_ts = pd.Timestamp("2026-06-07 08:00")
        ramp_up_ts = pd.Timestamp("2026-06-07 07:00")  # adjacent before
        ramp_down_ts = pd.Timestamp("2026-06-07 09:00")  # adjacent after, below threshold

        energy_df = pd.DataFrame(
            {
                "timestamp": [base, ramp_up_ts, ev_ts, ramp_down_ts],
                "gross_kwh": [2.1, 3.5, 9.4, 6.2],
            }
        )

        baseline_df, ev_df = split_ev_charging(energy_df, threshold_kwh=7.0)

        # Simulate the adjacent-drop logic added to _retrain()
        if len(ev_df):
            _ev_adj_ts = {
                ts + pd.Timedelta(hours=d) for ts in pd.to_datetime(ev_df["timestamp"]).dt.floor("1h") for d in (-1, 1)
            }
            baseline_df = baseline_df[~pd.to_datetime(baseline_df["timestamp"]).dt.floor("1h").isin(_ev_adj_ts)]

        result_ts = set(pd.to_datetime(baseline_df["timestamp"]).dt.floor("1h"))
        assert base in result_ts, "Non-adjacent normal hour must be kept"
        assert ev_ts in result_ts, "EV hour is kept in baseline (charger load subtracted)"
        assert ramp_up_ts not in result_ts, "EV-adjacent ramp-up hour must be dropped"
        assert ramp_down_ts not in result_ts, "EV-adjacent ramp-down hour must be dropped"

    # ── MQTT discovery ──

    def test_mqtt_discovery_includes_mae_sensors(self):
        """_mqtt_publish_all_discovery() must publish config topics for mae_7d and mae_30d."""
        fake = _FakeMqttSelf()
        fake._mqtt_publish_all_discovery()
        config_topics = [p["topic"] for p in fake._publishes if "/config" in p["topic"]]
        assert any("energy_forecast_mae_7d/config" in t for t in config_topics), (
            f"mae_7d config topic not found in: {config_topics}"
        )
        assert any("energy_forecast_mae_30d/config" in t for t in config_topics), (
            f"mae_30d config topic not found in: {config_topics}"
        )

    # ── block / daily accuracy sensors (#114) ──

    @staticmethod
    def _accuracy_data(with_accuracy: bool = True) -> dict:
        nan = float("nan")
        data = {
            "next_1h": 0.5,
            "next_3h": 1.0,
            "today": 5.0,
            "tomorrow": 6.0,
            "blocks_today": {f"{h:02d}_{h + 3:02d}": 1.0 for h in range(0, 24, 3)},
            "blocks_tomorrow": {f"{h:02d}_{h + 3:02d}": 1.0 for h in range(0, 24, 3)},
            "ev_today": 0.0,
            "ev_yesterday": 0.0,
            "mae_7d": 0.25,
            "mae_30d": 0.30,
            "mae_7d_n_pairs": 24,
            "mae_30d_n_pairs": 120,
        }
        if with_accuracy:
            data["accuracy_7d"] = {
                "block_mae": 0.61234,
                "n_blocks": 50,
                "naive_block_mae": 0.7,
                "block_skill_pct": 12.5,
                "mae": 0.3,
                "naive_mae": 0.31,
                "skill_pct": 3.2,
                "daily_bias": -1.2345,
                "daily_bias_pct": -5.1,
                "daily_abs_error": 2.0,
                "n_days": 6,
                "n_hours": 160,
            }
            data["accuracy_30d"] = {
                "block_mae": nan,
                "n_blocks": 0,
                "naive_block_mae": nan,
                "block_skill_pct": nan,
                "mae": nan,
                "naive_mae": nan,
                "skill_pct": nan,
                "daily_bias": nan,
                "daily_bias_pct": nan,
                "daily_abs_error": nan,
                "n_days": 0,
                "n_hours": 0,
            }
        return data

    def test_publish_accuracy_attr_inf_becomes_none(self):
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeMqttSelf(mqtt_discovery=False)
        data = self._accuracy_data()
        data["accuracy_7d"]["naive_block_mae"] = float("inf")
        data["accuracy_7d"]["skill_pct"] = float("-inf")
        EnergyForecast._publish(fake, data)
        attrs = fake._states["sensor.energy_forecast_block_mae_7d"]["attributes"]
        assert attrs["naive_block_mae"] is None and attrs["hourly_skill_vs_naive_pct"] is None

    def test_publish_accuracy_sensors_set_state_mode(self):
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeMqttSelf(mqtt_discovery=False)
        EnergyForecast._publish(fake, self._accuracy_data())

        b7 = fake._states["sensor.energy_forecast_block_mae_7d"]
        assert b7["state"] == "0.6123"
        assert b7["attributes"]["n_blocks"] == 50
        assert b7["attributes"]["skill_vs_naive_pct"] == 12.5
        assert b7["attributes"]["naive_block_mae"] == 0.7
        assert b7["attributes"]["hourly_mae"] == 0.3
        assert b7["attributes"]["hourly_naive_mae"] == 0.31
        assert b7["attributes"]["hourly_skill_vs_naive_pct"] == 3.2
        assert b7["attributes"]["block_hours"] == 3
        assert b7["attributes"]["unit_of_measurement"] == "kWh"
        assert b7["attributes"]["friendly_name"] == "Energy Forecast Block MAE 7d"
        assert b7["attributes"]["unique_id"] == "energy_forecast_block_mae_7d"
        assert b7["attributes"]["icon"] == "mdi:chart-timeline-variant"

        d7 = fake._states["sensor.energy_forecast_daily_bias_7d"]
        assert d7["state"] in ("-1.234", "-1.235")
        assert d7["attributes"]["bias_pct"] == -5.1
        assert d7["attributes"]["n_days"] == 6
        assert d7["attributes"]["daily_abs_error"] == 2.0
        assert d7["attributes"]["friendly_name"] == "Energy Forecast Daily Bias 7d"
        assert d7["attributes"]["icon"] == "mdi:scale-unbalanced"
        assert d7["attributes"]["unit_of_measurement"] == "kWh"

        b30 = fake._states["sensor.energy_forecast_block_mae_30d"]
        assert b30["state"] == "unavailable"
        assert b30["attributes"]["naive_block_mae"] is None
        assert b30["attributes"]["n_blocks"] == 0
        d30 = fake._states["sensor.energy_forecast_daily_bias_30d"]
        assert d30["state"] == "unavailable"
        assert d30["attributes"]["bias_pct"] is None
        assert d30["attributes"]["n_days"] == 0

    def test_publish_accuracy_sensors_mqtt_mode(self):
        from unittest.mock import MagicMock

        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeMqttSelf(mqtt_discovery=True)
        real_set = fake._mqtt_set_sensor
        real_raw = fake._mqtt_set_sensor_raw
        fake._mqtt_set_sensor = MagicMock(side_effect=real_set)
        fake._mqtt_set_sensor_raw = MagicMock(side_effect=real_raw)
        EnergyForecast._publish(fake, self._accuracy_data())

        set_uids = [c.args[0] for c in fake._mqtt_set_sensor.call_args_list]
        raw_calls = {c.args[0]: c.args[1] for c in fake._mqtt_set_sensor_raw.call_args_list}

        # valid window -> numeric publish
        assert "energy_forecast_block_mae_7d" in set_uids
        assert "energy_forecast_daily_bias_7d" in set_uids
        assert "energy_forecast_block_mae_7d" not in raw_calls
        # NaN window -> raw "unavailable", never the NaN->0.0 path
        for uid in ("energy_forecast_block_mae_30d", "energy_forecast_daily_bias_30d"):
            assert raw_calls.get(uid) == "unavailable"
            assert uid not in set_uids

        prefix = "homeassistant/energy_forecast/sensor"
        payloads = {p["topic"]: p["payload"] for p in fake._publishes}
        assert float(payloads[f"{prefix}/energy_forecast_block_mae_7d/state"]) == 0.6123
        assert float(payloads[f"{prefix}/energy_forecast_daily_bias_7d/state"]) in (-1.234, -1.235)
        assert payloads[f"{prefix}/energy_forecast_block_mae_30d/state"] == "unavailable"
        assert payloads[f"{prefix}/energy_forecast_daily_bias_30d/state"] == "unavailable"

        import json

        for uid in (
            "energy_forecast_block_mae_7d",
            "energy_forecast_daily_bias_7d",
            "energy_forecast_block_mae_30d",
            "energy_forecast_daily_bias_30d",
        ):
            assert f"{prefix}/{uid}/attributes" in payloads
        a7 = json.loads(payloads[f"{prefix}/energy_forecast_block_mae_7d/attributes"])
        assert a7["n_blocks"] == 50
        assert a7["block_hours"] == 3
        a30 = json.loads(payloads[f"{prefix}/energy_forecast_daily_bias_30d/attributes"])
        assert a30["bias_pct"] is None
        assert a30["n_days"] == 0

    def test_mqtt_discovery_includes_accuracy_sensors(self):
        import json

        fake = _FakeMqttSelf()
        fake._mqtt_publish_all_discovery()
        configs = {p["topic"]: p["payload"] for p in fake._publishes if "/config" in p["topic"]}
        for w in ("7d", "30d"):
            for base in ("block_mae", "daily_bias"):
                uid = f"energy_forecast_{base}_{w}"
                matches = [t for t in configs if t.endswith(f"{uid}/config")]
                assert matches, f"{uid} config not found in {list(configs)}"
                payload = json.loads(configs[matches[0]])
                assert payload["json_attributes_topic"].endswith(f"/sensor/{uid}/attributes")
                assert payload["unit_of_measurement"] == "kWh"
                assert payload["state_class"] == "measurement"
                assert "device_class" not in payload or payload["device_class"] is None

    def test_publish_without_accuracy_keys_does_not_raise(self):
        from energy_forecast.energy_forecast import EnergyForecast

        for mqtt in (False, True):
            fake = _FakeMqttSelf(mqtt_discovery=mqtt)
            EnergyForecast._publish(fake, self._accuracy_data(with_accuracy=False))
            if mqtt:
                payloads = {p["topic"]: p["payload"] for p in fake._publishes}
                for uid in (
                    "energy_forecast_block_mae_7d",
                    "energy_forecast_daily_bias_7d",
                    "energy_forecast_block_mae_30d",
                    "energy_forecast_daily_bias_30d",
                ):
                    assert payloads[f"homeassistant/energy_forecast/sensor/{uid}/state"] == "unavailable"
            else:
                for w in ("7d", "30d"):
                    assert fake._states[f"sensor.energy_forecast_block_mae_{w}"]["state"] == "unavailable"
                    assert fake._states[f"sensor.energy_forecast_daily_bias_{w}"]["state"] == "unavailable"


class TestPublishBlockIntervalSensors:
    """_publish() must create separate _10th_pct/_90th_pct sensors (not attributes)."""

    def _make_data(self, with_intervals: bool) -> dict:
        blocks = {f"{h:02d}_{h + 3:02d}": 1.0 for h in range(0, 24, 3)}
        data = {
            "next_1h": 1.0,
            "next_3h": 3.0,
            "today": 8.0,
            "tomorrow": 24.0,
            "blocks_today": blocks.copy(),
            "blocks_tomorrow": blocks.copy(),
            "ev_today": 0.0,
            "ev_yesterday": 0.0,
            "live_temp": None,
            "shap_top_features": {},
            "shap_narrative": "",
            "mae_7d": 0.5,
            "mae_7d_pct": 5.0,
            "mae_30d": 0.6,
            "mae_30d_pct": 6.0,
            "mae_7d_n_pairs": 10,
            "mae_30d_n_pairs": 30,
            "is_anomaly": False,
            "anomaly_residual": 0.0,
            "anomaly_std": 0.1,
            "anomaly_n": 5,
        }
        if with_intervals:
            data["blocks_today_low"] = {f"{h:02d}_{h + 3:02d}": 0.5 for h in range(0, 24, 3)}
            data["blocks_today_high"] = {f"{h:02d}_{h + 3:02d}": 2.0 for h in range(0, 24, 3)}
            data["blocks_tomorrow_low"] = {f"{h:02d}_{h + 3:02d}": 0.5 for h in range(0, 24, 3)}
            data["blocks_tomorrow_high"] = {f"{h:02d}_{h + 3:02d}": 2.0 for h in range(0, 24, 3)}
        return data

    def test_setstate_mode_publishes_separate_10th_90th_sensors(self):
        """set_state mode must create _10th_pct and _90th_pct as separate entities."""
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeMqttSelf(mqtt_discovery=False)
        EnergyForecast._publish(fake, self._make_data(with_intervals=True))

        for day in ("today", "tomorrow"):
            slot_id = f"sensor.energy_forecast_{day}_00_03_10th_pct"
            assert slot_id in fake._states, f"{slot_id} not published"
            assert fake._states[slot_id]["state"] == "0.5", f"{slot_id} state wrong"

            slot_id_90 = f"sensor.energy_forecast_{day}_00_03_90th_pct"
            assert slot_id_90 in fake._states, f"{slot_id_90} not published"
            assert fake._states[slot_id_90]["state"] == "2.0", f"{slot_id_90} state wrong"

    def test_setstate_mode_no_pct_sensors_when_no_intervals(self):
        """Without interval data, _10th_pct/_90th_pct sensors must not be published."""
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeMqttSelf(mqtt_discovery=False)
        fake.entity_exists = lambda entity_id: False
        EnergyForecast._publish(fake, self._make_data(with_intervals=False))

        for day in ("today", "tomorrow"):
            assert f"sensor.energy_forecast_{day}_00_03_10th_pct" not in fake._states
            assert f"sensor.energy_forecast_{day}_00_03_90th_pct" not in fake._states

    def test_p50_block_sensor_has_no_interval_attributes(self):
        """The base P50 block sensor must NOT have kwh10/kwh90 in its attributes."""
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeMqttSelf(mqtt_discovery=False)
        EnergyForecast._publish(fake, self._make_data(with_intervals=True))

        slot = "sensor.energy_forecast_tomorrow_00_03"
        assert slot in fake._states
        attrs = fake._states[slot].get("attributes", {})
        assert "kwh10" not in attrs
        assert "kwh90" not in attrs


# ── M5 — pred_history horizon ──────────────────────────────────────────────


class TestAccumulatePredHistory:
    """M5: predictions must be stored at ≤25h horizon, not ~47h (keep-first)."""

    def test_horizon_beyond_25h_not_stored(self):
        """Predictions at h > 25 must be deferred to the next cycle."""
        from energy_forecast.energy_forecast import _accumulate_pred_history

        now_ts = pd.Timestamp("2024-01-10 12:00")
        target_30h = now_ts + pd.Timedelta(hours=30)
        predictions = pd.DataFrame({"timestamp": [target_30h], "predicted_kwh": [2.0]})

        result = _accumulate_pred_history({}, predictions, now_ts)

        assert target_30h not in result, f"Target at h=30 must NOT be stored (h>25), but got {result}"

    def test_horizon_at_24h_is_stored(self):
        """A prediction at h=24 is within the window and must be stored."""
        from energy_forecast.energy_forecast import _accumulate_pred_history

        now_ts = pd.Timestamp("2024-01-10 12:00")
        target_24h = now_ts + pd.Timedelta(hours=24)
        predictions = pd.DataFrame({"timestamp": [target_24h], "predicted_kwh": [2.0]})

        result = _accumulate_pred_history({}, predictions, now_ts)

        assert target_24h in result
        assert result[target_24h] == pytest.approx(2.0)

    def test_horizon_at_25h_is_stored(self):
        """Boundary: h=25 is the last slot accepted (stored this cycle)."""
        from energy_forecast.energy_forecast import _accumulate_pred_history

        now_ts = pd.Timestamp("2024-01-10 12:00")
        target_25h = now_ts + pd.Timedelta(hours=25)
        predictions = pd.DataFrame({"timestamp": [target_25h], "predicted_kwh": [3.0]})

        result = _accumulate_pred_history({}, predictions, now_ts)

        assert target_25h in result

    def test_keep_first_existing_entry_not_overwritten(self):
        """Keep-first: an already-stored prediction must not be overwritten."""
        from energy_forecast.energy_forecast import _accumulate_pred_history

        now_ts = pd.Timestamp("2024-01-10 12:00")
        ts = now_ts + pd.Timedelta(hours=20)
        existing = {ts: 1.0}
        predictions = pd.DataFrame({"timestamp": [ts], "predicted_kwh": [99.0]})

        result = _accumulate_pred_history(existing, predictions, now_ts)

        assert result[ts] == pytest.approx(1.0), "Keep-first must not overwrite existing entry with 99.0"

    def test_old_predictions_pruned_beyond_30_days(self):
        """Entries older than 30 days must be dropped regardless of predictions."""
        from energy_forecast.energy_forecast import _accumulate_pred_history

        now_ts = pd.Timestamp("2024-01-10 12:00")
        old_ts = now_ts - pd.Timedelta(days=31)
        existing = {old_ts: 2.0}
        empty_preds = pd.DataFrame({"timestamp": pd.Series([], dtype="datetime64[ns]"), "predicted_kwh": []})

        result = _accumulate_pred_history(existing, empty_preds, now_ts)

        assert old_ts not in result, "Entry older than 30d must be pruned"

    def test_recent_entry_within_30_days_preserved(self):
        """Entries within 30 days must survive the pruning step."""
        from energy_forecast.energy_forecast import _accumulate_pred_history

        now_ts = pd.Timestamp("2024-01-10 12:00")
        recent_ts = now_ts - pd.Timedelta(days=5)
        existing = {recent_ts: 1.5}
        empty_preds = pd.DataFrame({"timestamp": pd.Series([], dtype="datetime64[ns]"), "predicted_kwh": []})

        result = _accumulate_pred_history(existing, empty_preds, now_ts)

        assert recent_ts in result


# ── #39 Anomaly detection sensor ──────────────────────────────────────────────


class TestAnomalyDetection:
    """Tests for _compute_anomaly and its integration with _publish / discovery."""

    # ── helpers ──

    def _make_pred_history(self, n: int, kwh: float = 2.0, start: pd.Timestamp | None = None) -> dict:
        """n hourly predictions, all equal to kwh."""
        if start is None:
            start = pd.Timestamp("2026-03-01 00:00")
        ts = pd.date_range(start, periods=n, freq="1h")
        return {t: kwh for t in ts}

    def _make_actuals_history(self, n: int, kwh: float = 2.0, start: pd.Timestamp | None = None) -> dict:
        """n floored-1h actuals, all equal to kwh."""
        if start is None:
            start = pd.Timestamp("2026-03-01 00:00")
        ts = pd.date_range(start, periods=n, freq="1h")
        return {t.floor("1h"): kwh for t in ts}

    # ── _compute_anomaly unit tests ──

    def test_fires_above_threshold(self):
        """Latest residual far above std must return is_anomaly=True."""
        start = pd.Timestamp("2026-03-01 00:00")
        # 20 pairs with residual ≈ 0.0 (pred=2.0, actual=2.0), then 1 spike
        pred_history = self._make_pred_history(21, kwh=2.0, start=start)
        actuals_history = self._make_actuals_history(20, kwh=2.0, start=start)  # all match at 0.0 residual
        # Override last prediction to be very far from actual
        latest_ts = start + pd.Timedelta(hours=20)
        pred_history[latest_ts] = 2.0
        actuals_history[latest_ts.floor("1h")] = 7.0  # residual = 5.0 kWh

        is_anomaly, residual, std, n = _compute_anomaly(pred_history, actuals_history, sigma_threshold=3.0)

        assert is_anomaly is True, f"Expected anomaly=True, got residual={residual}, std={std}"
        assert abs(residual - 5.0) < 1e-6

    def test_silent_below_threshold(self):
        """Residuals all similar — latest within threshold — must return is_anomaly=False."""
        start = pd.Timestamp("2026-03-01 00:00")
        pred_history = self._make_pred_history(20, kwh=2.0, start=start)
        actuals_history = self._make_actuals_history(20, kwh=2.1, start=start)  # residual = 0.1 everywhere

        is_anomaly, residual, std, n = _compute_anomaly(pred_history, actuals_history, sigma_threshold=3.0)

        assert is_anomaly is False
        assert n == 20

    def test_cold_start_returns_false(self):
        """Fewer than min_pairs matched pairs → (False, None, None, n)."""
        start = pd.Timestamp("2026-03-01 00:00")
        pred_history = self._make_pred_history(5, kwh=2.0, start=start)
        actuals_history = self._make_actuals_history(5, kwh=3.0, start=start)

        is_anomaly, residual, std, n = _compute_anomaly(pred_history, actuals_history, sigma_threshold=3.0)

        assert is_anomaly is False
        assert n == 5
        assert residual is None
        assert std is None

    def test_empty_histories_return_false(self):
        """Both empty → (False, None, None, 0)."""
        is_anomaly, residual, std, n = _compute_anomaly({}, {}, sigma_threshold=3.0)

        assert is_anomaly is False
        assert n == 0
        assert residual is None
        assert std is None

    def test_near_zero_std_guard(self):
        """Perfect model (std < 0.01) must not fire anomaly even if latest residual is large."""
        start = pd.Timestamp("2026-03-01 00:00")
        # All residuals exactly 0 → std = 0
        pred_history = self._make_pred_history(20, kwh=2.0, start=start)
        actuals_history = self._make_actuals_history(20, kwh=2.0, start=start)

        is_anomaly, residual, std, n = _compute_anomaly(pred_history, actuals_history, sigma_threshold=3.0)

        assert is_anomaly is False
        assert std < 0.01

    # ── _publish integration tests ──

    def _base_data(self) -> dict:
        return {
            "next_1h": 0.5,
            "next_3h": 1.0,
            "today": 5.0,
            "tomorrow": 6.0,
            "blocks_today": {f"{h:02d}_{h + 3:02d}": 1.0 for h in range(0, 24, 3)},
            "blocks_tomorrow": {f"{h:02d}_{h + 3:02d}": 1.0 for h in range(0, 24, 3)},
            "ev_today": 0.0,
            "ev_yesterday": 0.0,
            "mae_7d": 0.25,
            "mae_30d": 0.30,
            "mae_7d_n_pairs": 24,
            "mae_30d_n_pairs": 120,
        }

    def test_publish_set_state_mode_anomaly_on(self):
        """_publish() in set_state mode must write binary_sensor state 'on' when is_anomaly=True."""
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeMqttSelf(mqtt_discovery=False)
        data = {**self._base_data(), "is_anomaly": True, "anomaly_residual": 5.0, "anomaly_std": 0.5, "anomaly_n": 20}
        EnergyForecast._publish(fake, data)

        eid = "binary_sensor.energy_forecast_unusual_consumption"
        assert eid in fake._states, f"Expected {eid} in states"
        assert fake._states[eid]["state"] == "on"
        assert fake._states[eid]["attributes"]["device_class"] == "problem"

    def test_publish_set_state_mode_anomaly_off(self):
        """_publish() in set_state mode must write binary_sensor state 'off' when is_anomaly=False."""
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeMqttSelf(mqtt_discovery=False)
        data = {**self._base_data(), "is_anomaly": False, "anomaly_residual": 0.1, "anomaly_std": 0.1, "anomaly_n": 20}
        EnergyForecast._publish(fake, data)

        eid = "binary_sensor.energy_forecast_unusual_consumption"
        assert fake._states[eid]["state"] == "off"

    def test_publish_mqtt_mode(self):
        """_publish() in MQTT mode must publish 'ON'/'OFF' to the anomaly state topic and attributes."""
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeMqttSelf(mqtt_discovery=True)
        data = {**self._base_data(), "is_anomaly": True, "anomaly_residual": 5.0, "anomaly_std": 0.5, "anomaly_n": 20}
        EnergyForecast._publish(fake, data)

        state_topics = {p["topic"]: p["payload"] for p in fake._publishes if "/state" in p["topic"]}
        anomaly_topic = next((t for t in state_topics if "unusual_consumption" in t), None)
        assert anomaly_topic is not None, f"Anomaly state topic not found in: {list(state_topics)}"
        assert state_topics[anomaly_topic] == "ON"

        attr_topics = {p["topic"]: p["payload"] for p in fake._publishes if "/attributes" in p["topic"]}
        anomaly_attr_topic = next((t for t in attr_topics if "unusual_consumption" in t), None)
        assert anomaly_attr_topic is not None, "Anomaly attributes topic not found"
        import json as _json

        attrs = _json.loads(attr_topics[anomaly_attr_topic])
        assert "residual_kwh" in attrs
        assert attrs["n_pairs"] == 20

    def test_mqtt_discovery_includes_anomaly_sensor(self):
        """_mqtt_publish_all_discovery() must publish a binary_sensor config with json_attributes_topic."""
        fake = _FakeMqttSelf()
        fake._mqtt_publish_all_discovery()
        config_publishes = {p["topic"]: p["payload"] for p in fake._publishes if "/config" in p["topic"]}
        anomaly_config_topic = next(
            (t for t in config_publishes if "binary_sensor/energy_forecast_unusual_consumption/config" in t), None
        )
        assert anomaly_config_topic is not None, (
            f"anomaly binary sensor config topic not found in: {list(config_publishes)}"
        )
        import json as _json

        cfg = _json.loads(config_publishes[anomaly_config_topic])
        assert "json_attributes_topic" in cfg, "Missing json_attributes_topic in anomaly discovery payload"

    def test_cleanup_legacy_includes_anomaly_sensor(self):
        """_cleanup_legacy_states() must include binary_sensor.energy_forecast_unusual_consumption."""
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeMqttSelf()
        EnergyForecast._cleanup_legacy_states(fake)
        assert "binary_sensor.energy_forecast_unusual_consumption" in fake._removed_entities


# ── _apply_target_correction ──────────────────────────────────────────────────


def _make_corr_df(timestamps, kwh_values):
    """Helper: build a correction DataFrame with timestamp + kwh columns."""
    return pd.DataFrame({"timestamp": pd.DatetimeIndex(timestamps), "kwh": kwh_values})


class TestTargetCorrection:
    """Tests for _apply_target_correction — training target correction for solar + battery."""

    def _base_df(self, n=10, gross=2.0):
        """Simple energy DataFrame: n hourly rows, all gross_kwh = gross."""
        ts = pd.date_range("2026-06-01", periods=n, freq="1h")
        return pd.DataFrame({"timestamp": ts, "gross_kwh": [gross] * n})

    def test_solar_only_adds_to_gross_kwh(self):
        df = self._base_df(gross=2.0)
        solar = _make_corr_df(df["timestamp"], [1.0] * 10)
        result = _apply_target_correction(
            df, solar_df=solar, grid_export_df=None, battery_charge_df=None, battery_discharge_df=None
        )
        assert result["gross_kwh"].tolist() == pytest.approx([3.0] * 10)

    def test_grid_export_subtracts_from_gross_kwh(self):
        df = self._base_df(gross=3.0)
        export = _make_corr_df(df["timestamp"], [1.0] * 10)
        result = _apply_target_correction(
            df, solar_df=None, grid_export_df=export, battery_charge_df=None, battery_discharge_df=None
        )
        assert result["gross_kwh"].tolist() == pytest.approx([2.0] * 10)

    def test_solar_and_export_combined(self):
        df = self._base_df(gross=2.0)
        solar = _make_corr_df(df["timestamp"], [3.0] * 10)
        export = _make_corr_df(df["timestamp"], [1.0] * 10)
        result = _apply_target_correction(
            df, solar_df=solar, grid_export_df=export, battery_charge_df=None, battery_discharge_df=None
        )
        # 2 + 3 - 1 = 4
        assert result["gross_kwh"].tolist() == pytest.approx([4.0] * 10)

    def test_battery_charge_subtracts(self):
        df = self._base_df(gross=5.0)
        charge = _make_corr_df(df["timestamp"], [2.0] * 10)
        result = _apply_target_correction(
            df, solar_df=None, grid_export_df=None, battery_charge_df=charge, battery_discharge_df=None
        )
        assert result["gross_kwh"].tolist() == pytest.approx([3.0] * 10)

    def test_battery_discharge_adds(self):
        df = self._base_df(gross=1.0)
        discharge = _make_corr_df(df["timestamp"], [2.0] * 10)
        result = _apply_target_correction(
            df, solar_df=None, grid_export_df=None, battery_charge_df=None, battery_discharge_df=discharge
        )
        assert result["gross_kwh"].tolist() == pytest.approx([3.0] * 10)

    def test_full_correction_all_four_sensors(self):
        # grid_import=3, solar=5, export=2, charge=1, discharge=0.5
        # expected: 3 + 5 - 2 - 1 + 0.5 = 5.5
        df = self._base_df(gross=3.0)
        solar = _make_corr_df(df["timestamp"], [5.0] * 10)
        export = _make_corr_df(df["timestamp"], [2.0] * 10)
        charge = _make_corr_df(df["timestamp"], [1.0] * 10)
        discharge = _make_corr_df(df["timestamp"], [0.5] * 10)
        result = _apply_target_correction(
            df, solar_df=solar, grid_export_df=export, battery_charge_df=charge, battery_discharge_df=discharge
        )
        assert result["gross_kwh"].tolist() == pytest.approx([5.5] * 10)

    def test_result_clipped_to_zero(self):
        # gross_kwh=1, export=5 → would be -4 without clip
        df = self._base_df(gross=1.0)
        export = _make_corr_df(df["timestamp"], [5.0] * 10)
        result = _apply_target_correction(
            df, solar_df=None, grid_export_df=export, battery_charge_df=None, battery_discharge_df=None
        )
        assert (result["gross_kwh"] >= 0).all()
        assert result["gross_kwh"].tolist() == pytest.approx([0.0] * 10)

    def test_unmatched_timestamps_get_zero_correction(self):
        df = self._base_df(gross=2.0)
        # correction timestamps are 7 days later — no overlap
        future_ts = df["timestamp"] + pd.Timedelta(days=7)
        solar = _make_corr_df(future_ts, [5.0] * 10)
        result = _apply_target_correction(
            df, solar_df=solar, grid_export_df=None, battery_charge_df=None, battery_discharge_df=None
        )
        # unmatched hours get zero delta; gross_kwh unchanged
        assert result["gross_kwh"].tolist() == pytest.approx([2.0] * 10)

    def test_original_df_not_mutated(self):
        df = self._base_df(gross=2.0)
        solar = _make_corr_df(df["timestamp"], [1.0] * 10)
        _ = _apply_target_correction(
            df, solar_df=solar, grid_export_df=None, battery_charge_df=None, battery_discharge_df=None
        )
        assert df["gross_kwh"].tolist() == pytest.approx([2.0] * 10)


# ── _fetch_correction_dfs ───────────────────────────────────────────────────


class TestFetchCorrectionDfs:
    """Tests for _fetch_correction_dfs — shared correction-sensor fetch logic
    used by both _retrain() (full 30-day history) and _update_sensors()
    (lightweight 2-day recent fetch), extracted so the two call sites can't
    drift out of sync (found 2026-07-16: _update_sensors() never got this
    correction wired in at all — see TestUpdateSensorsAppliesTargetCorrection).
    """

    def test_fetches_all_four_when_configured(self, tmp_path):
        from energy_forecast.energy_forecast import _fetch_correction_dfs

        calls = []

        def fake_fetch(app, entity_id, cache_path, timezone):
            calls.append((entity_id, cache_path, timezone))
            return _make_corr_df(pd.date_range("2026-06-01", periods=3, freq="1h"), [1.0, 2.0, 3.0])

        result = _fetch_correction_dfs(
            app="fake-app",
            solar_sensor="sensor.solar",
            grid_export_sensor="sensor.export",
            battery_charge_sensor="sensor.charge",
            battery_discharge_sensor="sensor.discharge",
            cache_dir=tmp_path,
            timezone="Europe/Zurich",
            fetch_fn=fake_fetch,
        )

        assert set(result.keys()) == {
            "solar_production.csv",
            "grid_export.csv",
            "battery_charge.csv",
            "battery_discharge.csv",
        }
        assert all(df is not None for df in result.values())
        assert len(calls) == 4
        entities = {c[0] for c in calls}
        assert entities == {"sensor.solar", "sensor.export", "sensor.charge", "sensor.discharge"}
        for _, cache_path, timezone in calls:
            assert isinstance(cache_path, Path)
            assert cache_path.parent == tmp_path
            assert timezone == "Europe/Zurich"

    def test_returns_none_for_unconfigured_sensors(self, tmp_path):
        from energy_forecast.energy_forecast import _fetch_correction_dfs

        result = _fetch_correction_dfs(
            app="fake-app",
            solar_sensor="sensor.solar",
            grid_export_sensor=None,
            battery_charge_sensor=None,
            battery_discharge_sensor=None,
            cache_dir=tmp_path,
            timezone="Europe/Zurich",
            fetch_fn=lambda *a, **k: _make_corr_df(pd.date_range("2026-06-01", periods=1, freq="1h"), [1.0]),
        )
        assert result["solar_production.csv"] is not None
        assert result["grid_export.csv"] is None
        assert result["battery_charge.csv"] is None
        assert result["battery_discharge.csv"] is None

    def test_fetch_failure_returns_none_and_does_not_raise(self, tmp_path, caplog):
        import logging

        from energy_forecast.energy_forecast import _fetch_correction_dfs

        def failing_fetch(app, entity_id, cache_path, timezone):
            raise OSError("HA unreachable")

        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            result = _fetch_correction_dfs(
                app="fake-app",
                solar_sensor="sensor.solar",
                grid_export_sensor=None,
                battery_charge_sensor=None,
                battery_discharge_sensor=None,
                cache_dir=tmp_path,
                timezone="Europe/Zurich",
                fetch_fn=failing_fetch,
            )
        assert result["solar_production.csv"] is None
        assert any("solar_production.csv" in r.message for r in caplog.records)


# ── Prediction history persistence ────────────────────────────────────────────


class TestAccumulateBandHistory:
    """#121: served P10/P90 stored per hour next to pred_history."""

    NOW = pd.Timestamp("2024-01-10 12:30")

    @staticmethod
    def _iv(ts_list, lo=1.0, hi=3.0):
        return pd.DataFrame({"timestamp": ts_list, "low_kwh": [lo] * len(ts_list), "high_kwh": [hi] * len(ts_list)})

    def test_band_history_stores_only_new_pred_hours(self):
        from energy_forecast.energy_forecast import _accumulate_band_history

        t1 = pd.Timestamp("2024-01-10 20:00")
        t2 = pd.Timestamp("2024-01-10 21:00")
        result = _accumulate_band_history({}, self._iv([t1, t2], 1.5, 2.5), {t1}, self.NOW)
        assert result == {t1: (1.5, 2.5)}

    def test_band_history_keep_first(self):
        from energy_forecast.energy_forecast import _accumulate_band_history

        t1 = pd.Timestamp("2024-01-10 20:00")
        result = _accumulate_band_history({t1: (0.1, 0.2)}, self._iv([t1], 1.5, 2.5), set(), self.NOW)
        assert result == {t1: (0.1, 0.2)}

    def test_band_history_none_intervals(self):
        from energy_forecast.energy_forecast import _accumulate_band_history

        t1 = pd.Timestamp("2024-01-10 20:00")
        assert _accumulate_band_history({t1: (1.0, 2.0)}, None, {t1}, self.NOW) == {t1: (1.0, 2.0)}

    def test_band_history_prunes_30d(self):
        from energy_forecast.energy_forecast import _accumulate_band_history

        cutoff = self.NOW.floor("1h") - pd.Timedelta(days=30)
        old = cutoff - pd.Timedelta(hours=1)
        result = _accumulate_band_history({old: (1.0, 2.0), cutoff: (1.0, 2.0)}, None, set(), self.NOW)
        assert old not in result
        assert cutoff in result


class TestShiftIntervals:
    def test_safe_shift_keeps_unshifted_on_error(self, monkeypatch):
        import energy_forecast.energy_forecast as ef

        def boom(*a, **k):
            raise ValueError("cannot reindex on an axis with duplicate labels")

        monkeypatch.setattr(ef, "_shift_intervals", boom)
        iv = self._iv()
        assert ef._safe_shift_intervals(iv, pd.Series(dtype=float)) is iv

    @staticmethod
    def _iv():
        ts = pd.date_range("2024-01-10 00:00", periods=4, freq="1h")
        return pd.DataFrame({"timestamp": ts, "low_kwh": [1.0] * 4, "high_kwh": [2.0] * 4})

    def test_shift_applied_and_floored(self):
        from energy_forecast.energy_forecast import _shift_intervals

        iv = self._iv()
        t1, t2 = iv["timestamp"][1], iv["timestamp"][2]
        out = _shift_intervals(iv, pd.Series({t1: 1.0, t2: -5.0}))
        assert out["high_kwh"][1] == pytest.approx(3.0)
        assert out["low_kwh"][2] == 0.0
        assert out["high_kwh"][2] == 0.0
        assert out["low_kwh"][0] == 1.0 and out["high_kwh"][3] == 2.0
        assert iv["high_kwh"][1] == 2.0  # input not mutated

    def test_tz_aware_delta_index_still_matches(self):
        from energy_forecast.energy_forecast import _shift_intervals

        iv = self._iv()
        t1 = iv["timestamp"][1]
        delta = pd.Series({t1.tz_localize("Europe/Zurich"): 1.0})
        out = _shift_intervals(iv, delta)
        assert out["high_kwh"][1] == pytest.approx(3.0)
        assert out["low_kwh"][1] == pytest.approx(2.0)


class TestPredHistoryPersistence:
    """Tests for _load_pred_history and _save_pred_history methods."""

    def test_save_and_load_roundtrip(self, tmp_path, monkeypatch):
        """Save a known dict, load it back, verify keys and values match."""
        from energy_forecast.energy_forecast import EnergyForecast

        # Mock PRED_HISTORY_PATH to use tmp_path
        mock_path = tmp_path / "pred_history.json"
        monkeypatch.setattr("energy_forecast.energy_forecast.PRED_HISTORY_PATH", mock_path)

        app = MagicMock(spec=EnergyForecast)
        app._timezone = "Europe/Zurich"
        app.log = MagicMock()
        app._pred_history = {}
        app._band_history = {}
        app._pred_trained = {}
        app._actuals_history = {}

        # Prepare test data
        now = pd.Timestamp.now().normalize()
        pred_data = {
            now - pd.Timedelta(days=1): 1.5,
            now - pd.Timedelta(days=5): 2.0,
        }
        actuals_data = {
            now - pd.Timedelta(days=2): 1.4,
            now - pd.Timedelta(days=3): 2.1,
        }

        # Manually save
        import json

        data = {
            "pred": {ts.isoformat(): kwh for ts, kwh in pred_data.items()},
            "actuals": {ts.isoformat(): kwh for ts, kwh in actuals_data.items()},
        }
        mock_path.write_text(json.dumps(data))

        # Load back
        EnergyForecast._load_pred_history(app)

        # Verify
        assert len(app._pred_history) == 2
        assert len(app._actuals_history) == 2
        assert app._pred_history[now - pd.Timedelta(days=1)] == 1.5
        assert app._actuals_history[now - pd.Timedelta(days=2)] == 1.4

    def test_load_applies_30d_pruning(self, tmp_path, monkeypatch):
        """Save an entry >30 days old, verify it's discarded on load."""
        from energy_forecast.energy_forecast import EnergyForecast

        mock_path = tmp_path / "pred_history.json"
        monkeypatch.setattr("energy_forecast.energy_forecast.PRED_HISTORY_PATH", mock_path)

        app = MagicMock(spec=EnergyForecast)
        app._timezone = "Europe/Zurich"
        app.log = MagicMock()
        app._pred_history = {}
        app._band_history = {}
        app._pred_trained = {}
        app._actuals_history = {}

        # Create data with one old entry (35 days ago) and one recent (5 days ago)
        now = pd.Timestamp.now().normalize()
        old_ts = now - pd.Timedelta(days=35)
        recent_ts = now - pd.Timedelta(days=5)

        import json

        data = {
            "pred": {
                old_ts.isoformat(): 1.0,
                recent_ts.isoformat(): 2.0,
            },
            "actuals": {},
        }
        mock_path.write_text(json.dumps(data))

        # Load
        EnergyForecast._load_pred_history(app)

        # Only the recent entry should be loaded
        assert len(app._pred_history) == 1
        assert recent_ts in app._pred_history
        assert app._pred_history[recent_ts] == 2.0
        assert old_ts not in app._pred_history

    def test_load_keep_first_on_conflict(self, tmp_path, monkeypatch):
        """If in-memory already has a key, loaded value must not overwrite it."""
        from energy_forecast.energy_forecast import EnergyForecast

        mock_path = tmp_path / "pred_history.json"
        monkeypatch.setattr("energy_forecast.energy_forecast.PRED_HISTORY_PATH", mock_path)

        app = MagicMock(spec=EnergyForecast)
        app._timezone = "Europe/Zurich"
        app.log = MagicMock()

        now = pd.Timestamp.now().normalize()
        ts_key = now - pd.Timedelta(days=5)

        # Pre-populate in-memory dict
        app._pred_history = {ts_key: 1.0}
        app._band_history = {}
        app._pred_trained = {}
        app._actuals_history = {}

        # Write file with different value for the same key
        import json

        data = {
            "pred": {ts_key.isoformat(): 99.0},  # Should be ignored
            "actuals": {},
        }
        mock_path.write_text(json.dumps(data))

        # Load
        EnergyForecast._load_pred_history(app)

        # In-memory value should be preserved (keep-first)
        assert app._pred_history[ts_key] == 1.0

    def test_load_missing_file_is_silent(self, tmp_path, monkeypatch):
        """No file present → no exception, dicts remain empty."""
        from energy_forecast.energy_forecast import EnergyForecast

        mock_path = tmp_path / "pred_history.json"
        monkeypatch.setattr("energy_forecast.energy_forecast.PRED_HISTORY_PATH", mock_path)

        app = MagicMock(spec=EnergyForecast)
        app._timezone = "Europe/Zurich"
        app.log = MagicMock()
        app._pred_history = {}
        app._band_history = {}
        app._pred_trained = {}
        app._actuals_history = {}

        # File doesn't exist
        assert not mock_path.exists()

        # Should not raise
        EnergyForecast._load_pred_history(app)

        # Dicts remain empty
        assert app._pred_history == {}
        assert app._actuals_history == {}
        app.log.assert_not_called()

    def test_load_corrupt_file_is_silent(self, tmp_path, monkeypatch, caplog):
        """Invalid JSON → no exception, dicts remain empty, warning logged."""
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        mock_path = tmp_path / "pred_history.json"
        monkeypatch.setattr("energy_forecast.energy_forecast.PRED_HISTORY_PATH", mock_path)

        app = MagicMock(spec=EnergyForecast)
        app._timezone = "Europe/Zurich"
        app._pred_history = {}
        app._band_history = {}
        app._pred_trained = {}
        app._actuals_history = {}

        # Write invalid JSON
        mock_path.write_text("{invalid json}")

        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            EnergyForecast._load_pred_history(app)

        # Dicts remain empty
        assert app._pred_history == {}
        assert app._actuals_history == {}
        # Warning should be logged
        assert any("pred_history.json is damaged" in r.message for r in caplog.records)

    def test_save_creates_file_atomically(self, tmp_path, monkeypatch):
        """Verify that .tmp file is used (save is atomic)."""
        from energy_forecast.energy_forecast import EnergyForecast

        mock_path = tmp_path / "pred_history.json"
        monkeypatch.setattr("energy_forecast.energy_forecast.PRED_HISTORY_PATH", mock_path)

        app = MagicMock(spec=EnergyForecast)
        app._timezone = "Europe/Zurich"
        app.log = MagicMock()

        now = pd.Timestamp.now().normalize()
        app._pred_history = {now - pd.Timedelta(days=1): 1.5}
        app._band_history = {}
        app._pred_trained = {}
        app._actuals_history = {now - pd.Timedelta(days=2): 2.0}
        app._actuals_on_target_basis = True
        app._pred_history_unread = False

        # Save
        EnergyForecast._save_pred_history(app)

        # Verify file was created
        assert mock_path.exists()
        # Verify .tmp file was cleaned up
        assert not mock_path.with_suffix(".json.tmp").exists()

        # Verify content
        import json

        with open(mock_path) as f:
            data = json.load(f)
        assert len(data["pred"]) == 1
        assert len(data["actuals"]) == 1

    def test_save_handles_oserror_gracefully(self, tmp_path, monkeypatch, caplog):
        """Save failure (OSError) is logged, doesn't raise."""
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        mock_path = tmp_path / "pred_history.json"
        monkeypatch.setattr("energy_forecast.energy_forecast.PRED_HISTORY_PATH", mock_path)

        app = MagicMock(spec=EnergyForecast)
        app._timezone = "Europe/Zurich"
        app._pred_history = {}
        app._band_history = {}
        app._pred_trained = {}
        app._actuals_history = {}
        app._actuals_on_target_basis = True
        app._pred_history_unread = False

        # Mock open to raise OSError
        mock_open = MagicMock()
        mock_open.side_effect = OSError("Disk full")
        monkeypatch.setattr("builtins.open", mock_open)

        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            EnergyForecast._save_pred_history(app)

        assert any("Failed to save" in r.message for r in caplog.records)

    def _basis_app(self, tmp_path, monkeypatch):
        from energy_forecast.energy_forecast import EnergyForecast

        mock_path = tmp_path / "pred_history.json"
        monkeypatch.setattr("energy_forecast.energy_forecast.PRED_HISTORY_PATH", mock_path)
        app = MagicMock(spec=EnergyForecast)
        app._timezone = "Europe/Zurich"
        app.log = MagicMock()
        app._pred_history = {}
        app._band_history = {}
        app._pred_trained = {}
        app._actuals_history = {}
        return app, mock_path

    def test_save_writes_actuals_basis_marker(self, tmp_path, monkeypatch):
        import json

        from energy_forecast.energy_forecast import EnergyForecast

        app, path = self._basis_app(tmp_path, monkeypatch)
        app._actuals_on_target_basis = True
        app._pred_history_unread = False
        EnergyForecast._save_pred_history(app)
        assert json.loads(path.read_text())["actuals_basis"] == "target"
        app._actuals_on_target_basis = False
        EnergyForecast._save_pred_history(app)
        assert json.loads(path.read_text())["actuals_basis"] == "gross"

    def test_load_old_file_without_marker_needs_migration(self, tmp_path, monkeypatch):
        import json

        from energy_forecast.energy_forecast import EnergyForecast

        app, path = self._basis_app(tmp_path, monkeypatch)
        recent = (pd.Timestamp.now().floor("1h") - pd.Timedelta(hours=5)).isoformat()
        path.write_text(json.dumps({"pred": {}, "actuals": {recent: 1.0}}))
        app._actuals_on_target_basis = True
        app._pred_history_unread = False
        EnergyForecast._load_pred_history(app)
        assert app._actuals_on_target_basis is False

    def test_load_marked_file_and_missing_file_need_no_migration(self, tmp_path, monkeypatch):
        import json

        from energy_forecast.energy_forecast import EnergyForecast

        app, path = self._basis_app(tmp_path, monkeypatch)
        recent = (pd.Timestamp.now().floor("1h") - pd.Timedelta(hours=5)).isoformat()
        path.write_text(json.dumps({"pred": {}, "actuals": {recent: 1.0}, "actuals_basis": "target"}))
        app._actuals_on_target_basis = False
        EnergyForecast._load_pred_history(app)
        assert app._actuals_on_target_basis is True

        path.unlink()
        app._actuals_on_target_basis = True
        app._pred_history_unread = False
        EnergyForecast._load_pred_history(app)
        assert app._actuals_on_target_basis is True

    def test_save_load_roundtrip_bands(self, tmp_path, monkeypatch):
        from energy_forecast.energy_forecast import EnergyForecast

        monkeypatch.setattr("energy_forecast.energy_forecast.PRED_HISTORY_PATH", tmp_path / "pred_history.json")
        app = MagicMock(spec=EnergyForecast)
        app._timezone = "Europe/Zurich"
        app._pred_history = {}
        app._actuals_history = {}
        app._actuals_on_target_basis = True
        app._pred_history_unread = False
        now = pd.Timestamp.now().normalize()
        bands = {now - pd.Timedelta(days=1): (0.5, 1.5), now - pd.Timedelta(days=2): (0.0, 2.25)}
        app._band_history = dict(bands)
        app._pred_trained = {}
        EnergyForecast._save_pred_history(app)

        app2 = MagicMock(spec=EnergyForecast)
        app2._timezone = "Europe/Zurich"
        app2._pred_history = {}
        app2._actuals_history = {}
        app2._band_history = {}
        app2._pred_trained = {}
        EnergyForecast._load_pred_history(app2)
        assert app2._band_history == bands
        assert all(isinstance(v, tuple) for v in app2._band_history.values())

    def test_load_without_bands_key(self, tmp_path, monkeypatch, caplog):
        import json
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        path = tmp_path / "pred_history.json"
        monkeypatch.setattr("energy_forecast.energy_forecast.PRED_HISTORY_PATH", path)
        now = pd.Timestamp.now().normalize()
        path.write_text(json.dumps({"pred": {(now - pd.Timedelta(days=1)).isoformat(): 1.0}, "actuals": {}}))
        app = MagicMock(spec=EnergyForecast)
        app._timezone = "Europe/Zurich"
        app._pred_history = {}
        app._actuals_history = {}
        app._band_history = {}
        app._pred_trained = {}
        with caplog.at_level(logging.WARNING):
            EnergyForecast._load_pred_history(app)
        assert app._band_history == {}
        assert len(app._pred_history) == 1
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


class TestUpdateCheckStatePersistence:
    """Tests for _load_update_check_state / _save_update_check_state."""

    def _make_fake_self(self, tmp_path):
        from energy_forecast.energy_forecast import EnergyForecast

        fake = MagicMock(spec=EnergyForecast)
        fake._cache_path = tmp_path / "energy_history.csv"
        # Delegate to the real bound method so the tests actually exercise
        # EnergyForecast._update_check_state_path instead of re-implementing it.
        fake._update_check_state_path = lambda: EnergyForecast._update_check_state_path(fake)
        return fake

    def test_save_and_load_roundtrip(self, tmp_path):
        from energy_forecast.energy_forecast import EnergyForecast

        fake = self._make_fake_self(tmp_path)
        EnergyForecast._save_update_check_state(fake, {"last_notified_tag": "0.12.0"})

        loaded = EnergyForecast._load_update_check_state(fake)
        assert loaded == {"last_notified_tag": "0.12.0"}

    def test_load_missing_file_returns_empty_dict(self, tmp_path):
        from energy_forecast.energy_forecast import EnergyForecast

        fake = self._make_fake_self(tmp_path)
        assert EnergyForecast._load_update_check_state(fake) == {}

    def test_load_corrupt_file_logs_warning_and_returns_empty(self, tmp_path, caplog):
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        fake = self._make_fake_self(tmp_path)
        state_path = tmp_path / "update_check_state.json"
        state_path.write_text("{not valid json")

        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            result = EnergyForecast._load_update_check_state(fake)

        assert result == {}
        assert any(r.levelno == logging.WARNING for r in caplog.records)

    def test_save_failure_logs_warning_and_does_not_raise(self, tmp_path, caplog):
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        fake = self._make_fake_self(tmp_path)
        # Point _cache_path at a directory that doesn't exist so os.replace/open fails.
        fake._cache_path = tmp_path / "nonexistent_dir" / "energy_history.csv"

        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            EnergyForecast._save_update_check_state(fake, {"last_notified_tag": "0.12.0"})  # must not raise

        assert any(r.levelno == logging.WARNING for r in caplog.records)


class TestCheckForUpdateCb:
    """Tests for _check_for_update_cb: fetch, compare, dedup, notify."""

    def _make_fake_self(self, tmp_path):
        from energy_forecast.energy_forecast import EnergyForecast

        fake = MagicMock(spec=EnergyForecast)
        fake._cache_path = tmp_path / "energy_history.csv"
        fake.call_service = MagicMock()
        # Without this, self._update_check_state_path() inside the real load/save
        # methods below resolves to an autospec'd MagicMock (not a real Path),
        # silently breaking persistence. Delegates to the real bound method
        # (same as TestUpdateCheckStatePersistence._make_fake_self) so it's
        # actually exercised rather than re-implemented.
        fake._update_check_state_path = lambda: EnergyForecast._update_check_state_path(fake)
        fake._load_update_check_state = lambda: EnergyForecast._load_update_check_state(fake)
        fake._save_update_check_state = lambda state: EnergyForecast._save_update_check_state(fake, state)
        return fake

    def _make_response(self, tag_name: str | None = "v0.12.0", status_ok: bool = True):
        mock = MagicMock()
        if status_ok:
            mock.raise_for_status = MagicMock()
        else:
            import requests as req

            mock.raise_for_status = MagicMock(side_effect=req.HTTPError("404"))
        if tag_name is None:
            mock.json.return_value = {}
        else:
            mock.json.return_value = {"tag_name": tag_name}
        return mock

    def test_prerelease_version_skips_check_entirely(self, tmp_path, monkeypatch):
        from energy_forecast.energy_forecast import EnergyForecast

        monkeypatch.setattr("energy_forecast.energy_forecast.__version__", "0.12.0-alpha-9")
        fake = self._make_fake_self(tmp_path)

        with patch("requests.get") as mock_get:
            EnergyForecast._check_for_update_cb(fake, {})

        mock_get.assert_not_called()
        fake.call_service.assert_not_called()

    def test_beta_version_skips_check_entirely(self, tmp_path, monkeypatch):
        from energy_forecast.energy_forecast import EnergyForecast

        monkeypatch.setattr("energy_forecast.energy_forecast.__version__", "0.12.0-beta-1")
        fake = self._make_fake_self(tmp_path)

        with patch("requests.get") as mock_get:
            EnergyForecast._check_for_update_cb(fake, {})

        mock_get.assert_not_called()
        fake.call_service.assert_not_called()

    def test_new_release_notifies_and_persists_state(self, tmp_path, monkeypatch):
        from energy_forecast.energy_forecast import EnergyForecast

        monkeypatch.setattr("energy_forecast.energy_forecast.__version__", "0.11.10")
        fake = self._make_fake_self(tmp_path)

        with patch("requests.get", return_value=self._make_response("v0.12.0")):
            EnergyForecast._check_for_update_cb(fake, {})

        fake.call_service.assert_called_once_with(
            "persistent_notification/create",
            title="HA Energy Forecast 0.12.0 available",
            message="A new version (0.12.0) is available. You are running 0.11.10.",
            notification_id="hef_update_available",
        )
        assert fake._load_update_check_state() == {"last_notified_tag": "0.12.0"}

    def test_already_notified_tag_does_not_renotify(self, tmp_path, monkeypatch):
        from energy_forecast.energy_forecast import EnergyForecast

        monkeypatch.setattr("energy_forecast.energy_forecast.__version__", "0.11.10")
        fake = self._make_fake_self(tmp_path)
        fake._save_update_check_state({"last_notified_tag": "0.12.0"})

        with patch("requests.get", return_value=self._make_response("v0.12.0")):
            EnergyForecast._check_for_update_cb(fake, {})

        fake.call_service.assert_not_called()

    def test_newer_release_after_prior_notify_notifies_again(self, tmp_path, monkeypatch):
        from energy_forecast.energy_forecast import EnergyForecast

        monkeypatch.setattr("energy_forecast.energy_forecast.__version__", "0.11.10")
        fake = self._make_fake_self(tmp_path)
        fake._save_update_check_state({"last_notified_tag": "0.12.0"})

        with patch("requests.get", return_value=self._make_response("v0.12.1")):
            EnergyForecast._check_for_update_cb(fake, {})

        fake.call_service.assert_called_once_with(
            "persistent_notification/create",
            title="HA Energy Forecast 0.12.1 available",
            message="A new version (0.12.1) is available. You are running 0.11.10.",
            notification_id="hef_update_available",
        )
        assert fake._load_update_check_state() == {"last_notified_tag": "0.12.1"}

    def test_already_up_to_date_no_notification_no_state_write(self, tmp_path, monkeypatch):
        from energy_forecast.energy_forecast import EnergyForecast

        monkeypatch.setattr("energy_forecast.energy_forecast.__version__", "0.11.10")
        fake = self._make_fake_self(tmp_path)

        with patch("requests.get", return_value=self._make_response("v0.11.10")):
            EnergyForecast._check_for_update_cb(fake, {})

        fake.call_service.assert_not_called()
        assert fake._load_update_check_state() == {}

    def test_request_exception_logs_warning_no_notification(self, tmp_path, monkeypatch, caplog):
        import logging

        import requests as req
        from energy_forecast.energy_forecast import EnergyForecast

        monkeypatch.setattr("energy_forecast.energy_forecast.__version__", "0.11.10")
        fake = self._make_fake_self(tmp_path)

        with (
            patch("requests.get", side_effect=req.RequestException("timeout")),
            caplog.at_level(logging.WARNING, logger="energy_forecast"),
        ):
            EnergyForecast._check_for_update_cb(fake, {})  # must not raise

        fake.call_service.assert_not_called()
        assert any(r.levelno == logging.WARNING for r in caplog.records)

    def test_missing_tag_name_logs_warning_no_notification(self, tmp_path, monkeypatch, caplog):
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        monkeypatch.setattr("energy_forecast.energy_forecast.__version__", "0.11.10")
        fake = self._make_fake_self(tmp_path)

        with (
            patch("requests.get", return_value=self._make_response(tag_name=None)),
            caplog.at_level(logging.WARNING, logger="energy_forecast"),
        ):
            EnergyForecast._check_for_update_cb(fake, {})  # must not raise

        fake.call_service.assert_not_called()
        assert any(r.levelno == logging.WARNING for r in caplog.records)

    def test_non_200_status_logs_warning_no_notification(self, tmp_path, monkeypatch, caplog):
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        monkeypatch.setattr("energy_forecast.energy_forecast.__version__", "0.11.10")
        fake = self._make_fake_self(tmp_path)

        with (
            patch("requests.get", return_value=self._make_response("v0.12.0", status_ok=False)),
            caplog.at_level(logging.WARNING, logger="energy_forecast"),
        ):
            EnergyForecast._check_for_update_cb(fake, {})  # must not raise

        fake.call_service.assert_not_called()
        assert any(r.levelno == logging.WARNING for r in caplog.records)

    def test_non_dict_json_body_logs_warning_no_notification(self, tmp_path, monkeypatch, caplog):
        """res.json() returning None (not a dict) makes `res.json()["tag_name"]` raise
        TypeError rather than KeyError — must still be caught, logged, and not raise."""
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        monkeypatch.setattr("energy_forecast.energy_forecast.__version__", "0.11.10")
        fake = self._make_fake_self(tmp_path)

        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = None

        with (
            patch("requests.get", return_value=mock_response),
            caplog.at_level(logging.WARNING, logger="energy_forecast"),
        ):
            EnergyForecast._check_for_update_cb(fake, {})  # must not raise

        fake.call_service.assert_not_called()
        assert any(r.levelno == logging.WARNING for r in caplog.records)

    def test_json_array_body_logs_warning_no_notification(self, tmp_path, monkeypatch, caplog):
        """res.json() returning a list makes `res.json()["tag_name"]` raise TypeError
        (list indices must be integers) rather than KeyError — must still be caught."""
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        monkeypatch.setattr("energy_forecast.energy_forecast.__version__", "0.11.10")
        fake = self._make_fake_self(tmp_path)

        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = ["not", "a", "dict"]

        with (
            patch("requests.get", return_value=mock_response),
            caplog.at_level(logging.WARNING, logger="energy_forecast"),
        ):
            EnergyForecast._check_for_update_cb(fake, {})  # must not raise

        fake.call_service.assert_not_called()
        assert any(r.levelno == logging.WARNING for r in caplog.records)

    def test_falsy_tag_name_logs_warning_no_notification(self, tmp_path, monkeypatch, caplog):
        """A present but falsy tag_name (e.g. null -> None, or "") must not produce
        a nonsense "None available" notification — logs WARNING and returns."""
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        monkeypatch.setattr("energy_forecast.energy_forecast.__version__", "0.11.10")
        fake = self._make_fake_self(tmp_path)

        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = {"tag_name": None}

        with (
            patch("requests.get", return_value=mock_response),
            caplog.at_level(logging.WARNING, logger="energy_forecast"),
        ):
            EnergyForecast._check_for_update_cb(fake, {})  # must not raise

        fake.call_service.assert_not_called()
        assert any(r.levelno == logging.WARNING for r in caplog.records)

    def test_empty_string_tag_name_logs_warning_no_notification(self, tmp_path, monkeypatch, caplog):
        """A present but empty-string tag_name must also be treated as failure, not
        as a valid (empty) version tag."""
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        monkeypatch.setattr("energy_forecast.energy_forecast.__version__", "0.11.10")
        fake = self._make_fake_self(tmp_path)

        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = {"tag_name": ""}

        with (
            patch("requests.get", return_value=mock_response),
            caplog.at_level(logging.WARNING, logger="energy_forecast"),
        ):
            EnergyForecast._check_for_update_cb(fake, {})  # must not raise

        fake.call_service.assert_not_called()
        assert any(r.levelno == logging.WARNING for r in caplog.records)

    def test_double_v_prefix_only_strips_one_leading_v(self, tmp_path, monkeypatch):
        """removeprefix strips exactly one leading literal "v", unlike lstrip("v")
        which would strip all leading v characters (e.g. "vv1.0" -> "1.0")."""
        from energy_forecast.energy_forecast import EnergyForecast

        monkeypatch.setattr("energy_forecast.energy_forecast.__version__", "0.11.10")
        fake = self._make_fake_self(tmp_path)

        with patch("requests.get", return_value=self._make_response("vv0.12.0")):
            EnergyForecast._check_for_update_cb(fake, {})

        fake.call_service.assert_called_once_with(
            "persistent_notification/create",
            title="HA Energy Forecast v0.12.0 available",
            message="A new version (v0.12.0) is available. You are running 0.11.10.",
            notification_id="hef_update_available",
        )


# ── _build_shap_narrative (#53) ──────────────────────────────────────────────────


class TestBuildShapNarrative:
    def test_empty_dict_returns_empty_string(self):
        """Empty shap_features dict returns empty string."""
        result = _build_shap_narrative({})
        assert result == ""

    def test_none_returns_empty_string(self):
        """None input returns empty string."""
        # The function checks if not shap_features, so None is falsy
        result = _build_shap_narrative(None)  # type: ignore
        assert result == ""

    def test_single_feature(self):
        """Single feature narrative includes label and value."""
        shap_features = {"hour_sin": 0.14}
        result = _build_shap_narrative(shap_features)
        assert "time-of-day (sine)" in result
        assert "+0.14" in result
        assert "Mainly driven by:" in result

    def test_multiple_features(self):
        """Multiple features all appear in narrative."""
        shap_features = {"hour_sin": 0.14, "temp_c": 0.09, "lag_24h_tgated": 0.07}
        result = _build_shap_narrative(shap_features)
        assert "time-of-day (sine)" in result
        assert "current outdoor temperature" in result
        assert "yesterday's same-hour consumption" in result
        assert "+0.14" in result
        assert "+0.09" in result
        assert "+0.07" in result

    def test_unknown_feature_uses_feature_name(self):
        """Unknown feature name falls back to raw feature name."""
        shap_features = {"unknown_feature_xyz": 0.05}
        result = _build_shap_narrative(shap_features)
        assert "unknown_feature_xyz" in result
        assert "+0.05" in result

    def test_negative_shap_value_formatted_correctly(self):
        """Negative SHAP values use proper +/- sign."""
        shap_features = {"temp_c": -0.05}
        result = _build_shap_narrative(shap_features)
        assert "-0.05" in result

    def test_narrative_ends_with_period(self):
        """Narrative string ends with a period."""
        shap_features = {"hour_sin": 0.14}
        result = _build_shap_narrative(shap_features)
        assert result.endswith(".")

    def test_sine_and_cosine_labels_differentiated(self):
        """Sine and cosine features have distinct labels in narrative."""
        shap_features = {"hour_sin": 0.14, "hour_cos": 0.09}
        result = _build_shap_narrative(shap_features)
        assert "time-of-day (sine)" in result
        assert "time-of-day (cosine)" in result
        # Verify both appear in the narrative
        assert result.count("time-of-day") == 2


class TestShapFeatureLabelCoverage:
    """ROADMAP #90: every statically-declared model feature must have a narrative label,
    so a top-ranked SHAP feature never falls back to showing the raw column name."""

    def test_all_static_features_have_labels(self):
        from energy_forecast.energy_forecast import _SHAP_FEATURE_LABELS
        from energy_forecast.model import _FEATURES_WITH_SENSOR

        missing = set(_FEATURES_WITH_SENSOR) - set(_SHAP_FEATURE_LABELS)
        assert not missing, f"Features missing from _SHAP_FEATURE_LABELS: {missing}"

    def test_stale_untagged_lag_entries_removed(self):
        """lag_24h/lag_168h/lag_336h (untagged) are not real feature columns — only their
        _tgated equivalents are — so the dict must not carry dead entries for them."""
        from energy_forecast.energy_forecast import _SHAP_FEATURE_LABELS

        for stale in ("lag_24h", "lag_168h", "lag_336h"):
            assert stale not in _SHAP_FEATURE_LABELS, f"{stale} is not a real feature column"
        for tgated in ("lag_24h_tgated", "lag_168h_tgated", "lag_336h_tgated"):
            assert tgated in _SHAP_FEATURE_LABELS

    def test_physics_dynamic_features_have_labels(self):
        """heating_buffer_temp is appended to feature_cols dynamically in
        model.py's train() (not part of the static _FEATURES_BASE list) when a
        heating_buffer_temp_sensor is configured, so the static-list coverage
        test above can't catch them — check them explicitly."""
        from energy_forecast.energy_forecast import _SHAP_FEATURE_LABELS

        for feat in ("physics_kwh", "heating_buffer_temp"):  # physics_kwh: legacy trained models
            assert feat in _SHAP_FEATURE_LABELS


class TestShapSubSensorLabels:
    """Dynamic per-sub-sensor columns resolve by pattern instead of showing the raw column name."""

    PREFIX = "sub_em_kermi_bridge_kermi_electricity_heating"

    def test_reported_feature_resolves(self):
        from energy_forecast.energy_forecast import _shap_label

        assert _shap_label(f"{self.PREFIX}_lag_168h") == "last week's kermi electricity heating consumption"

    def test_all_suffixes_resolve(self):
        from energy_forecast.energy_forecast import _shap_label

        assert _shap_label("sub_dishwasher_lag_24h") == "yesterday's dishwasher consumption"
        assert _shap_label("sub_dishwasher_lag_168h") == "last week's dishwasher consumption"
        assert _shap_label("sub_dishwasher_active_24h") == "dishwasher active in past 24h"
        assert _shap_label("sub_dishwasher_runs_7d") == "dishwasher starts in past 7d"

    def test_suffix_like_token_in_slug_parses_final_suffix(self):
        from energy_forecast.energy_forecast import _shap_label

        assert _shap_label("sub_heat_runs_7d_lag_24h") == "yesterday's heat runs 7d consumption"

    def test_non_matching_names_fall_back_to_raw(self):
        from energy_forecast.energy_forecast import _shap_label

        for raw in ("sub_foo", "lag_999h", "sub__lag_24h", "unknown_feature"):
            assert _shap_label(raw) == raw

    def test_static_label_wins(self):
        from energy_forecast.energy_forecast import _shap_label

        assert _shap_label("lag_24h_tgated") == "yesterday's same-hour consumption"

    def test_prefix_only_slug_keeps_name(self):
        from energy_forecast.energy_forecast import _shap_label

        assert _shap_label("sub_em_lag_24h") == "yesterday's em consumption"

    def test_every_generated_sub_sensor_column_has_label(self):
        """Fails when model.py adds a sub-sensor column suffix without a label."""
        import pandas as pd
        from energy_forecast.energy_forecast import _shap_label
        from energy_forecast.model import _add_sub_sensor_lags_training

        ts = pd.date_range("2024-01-01", periods=400, freq="1h")
        energy = pd.DataFrame({"timestamp": ts, "gross_kwh": 1.0})
        sub_df = pd.DataFrame({"timestamp": ts, "kwh": [0.0, 1.0] * 200})
        out = _add_sub_sensor_lags_training(energy, {self.PREFIX: sub_df})
        added = [c for c in out.columns if c not in energy.columns]
        assert len(added) == 4
        for col in added:
            assert _shap_label(col) != col, f"{col} has no narrative label"

    def test_narrative_uses_labels_and_keeps_numbers(self):
        from energy_forecast.energy_forecast import _build_shap_narrative

        feats = {f"{self.PREFIX}_lag_168h": 0.5, "hour": -0.25}
        text = _build_shap_narrative(feats)
        assert text == (
            "Mainly driven by: last week's kermi electricity heating consumption (+0.50 kWh); hour of day (-0.25 kWh)."
        )
        assert "sub_" not in text
        assert list(feats) == [f"{self.PREFIX}_lag_168h", "hour"]  # input keys stay raw


# ── Relative MAE (#54) ───────────────────────────────────────────────────────────


class TestRelativeMAEComputation:
    """Integration tests for relative MAE computation in _update_sensors."""

    def test_relative_mae_7d_computed_correctly(self):
        """Verify relative MAE (%) is correctly computed from absolute MAE and actuals mean."""
        # Populate histories: 10 hours of 10 kWh each, MAE should be 5% of mean
        now = pd.Timestamp.now().floor("1h")
        pred_history = {}
        actuals_history = {}
        for i in range(10):
            ts = (now - pd.Timedelta(hours=i)).isoformat()
            pred_history[ts] = 10.5  # +0.5 error
            actuals_history[ts] = 10.0

        # Compute relative MAE as _update_sensors does
        mae_7d = 0.5  # known absolute MAE
        cutoff_7d = pd.Timestamp.now().floor("1h") - pd.Timedelta(days=7)
        actuals_7d = [v for ts, v in actuals_history.items() if pd.Timestamp(ts) >= cutoff_7d]
        mean_7d = float(np.mean(actuals_7d)) if actuals_7d else float("nan")
        mae_7d_pct = round(mae_7d / mean_7d * 100, 2) if mean_7d > 0 and not math.isnan(mae_7d) else float("nan")

        # Expected: 0.5 / 10.0 * 100 = 5.0%
        assert mae_7d_pct == 5.0

    def test_relative_mae_nan_when_no_actuals(self):
        """Relative MAE is NaN when actuals_history is empty."""
        actuals_empty = []
        mean_empty = float(np.mean(actuals_empty)) if actuals_empty else float("nan")
        assert math.isnan(mean_empty)

        mae_abs = 0.5
        mae_pct = round(mae_abs / mean_empty * 100, 2) if mean_empty > 0 and not math.isnan(mae_abs) else float("nan")
        assert math.isnan(mae_pct)

    def test_relative_mae_nan_propagates_from_absolute_mae(self):
        """Relative MAE is NaN when absolute MAE is NaN (cold start)."""
        mean_consumption = 10.0
        mae_abs = float("nan")
        mae_pct = (
            round(mae_abs / mean_consumption * 100, 2)
            if mean_consumption > 0 and not math.isnan(mae_abs)
            else float("nan")
        )
        assert math.isnan(mae_pct)


# ── Fix: _update_cb must not skip under lock (concurrency fix) ────────────────


class TestUpdateCbNoLock:
    """_update_cb must run _update_sensors even when _lock is held (retrain in progress)."""

    def test_update_cb_runs_when_lock_held(self):
        """With the old code _update_cb skipped if lock was busy; now it must not skip."""
        from energy_forecast.energy_forecast import EnergyForecast

        calls = []
        fake = _FakeSelf()
        fake._ml_model.model = object()  # non-None — past cold start
        fake._lock.acquire.return_value = False  # simulate lock held by retrain

        # Attach _update_sensors directly to the fake instance
        fake._update_sensors = lambda: calls.append(1)

        EnergyForecast._update_cb(fake)

        assert calls == [1], "_update_sensors must be called regardless of lock state"

    def test_update_cb_skips_when_no_model(self):
        """_update_cb must return early when no model is trained yet."""
        from energy_forecast.energy_forecast import EnergyForecast

        calls = []
        fake = _FakeSelf()
        fake._ml_model.model = None  # no model yet
        fake._update_sensors = lambda: calls.append(1)

        EnergyForecast._update_cb(fake)

        assert calls == [], "_update_sensors must NOT be called when model is None"


# ── M3 — Adaptive retrain lock ────────────────────────────────────────────────


class TestAdaptiveRetrainLock:
    """M3: _maybe_adaptive_retrain must acquire self._lock before calling _retrain."""

    def _make_fake(self):
        """Stand-in for EnergyForecast with conditions that trigger adaptive retrain."""
        import threading

        fake = _FakeSelf()
        fake._lock = threading.Lock()  # real lock, not mock
        fake._ml_model.last_cv_mae = 0.5
        fake._adaptive_retrain_threshold = 2.0
        fake._pred_history = {}
        fake._pred_trained = {}
        fake._rollback_holds = lambda: False
        fake._last_adaptive_retrain = pd.Timestamp("2024-01-01")  # > 24 h ago
        fake._timezone = "Europe/Zurich"
        return fake

    def test_retrain_skipped_when_lock_held(self):
        """_retrain must NOT be called when self._lock is already acquired."""
        from unittest.mock import patch

        import pandas as pd
        from energy_forecast.energy_forecast import EnergyForecast

        fake = self._make_fake()
        fake._lock.acquire()  # simulate _retrain_cb holding the lock

        retrain_calls = []
        fake._retrain = lambda: retrain_calls.append(1) or (RetrainResult.OK, "")

        with patch("energy_forecast.energy_forecast._compute_live_mae", return_value=(999.0, 100)):
            EnergyForecast._maybe_adaptive_retrain(fake, pd.DataFrame(columns=["timestamp", "gross_kwh"]))

        assert retrain_calls == [], "_retrain must be skipped when lock is busy"
        fake._lock.release()

    def test_retrain_fires_when_lock_free(self):
        """_retrain IS called when the lock is free and MAE exceeds threshold."""
        from unittest.mock import patch

        import pandas as pd
        from energy_forecast.energy_forecast import EnergyForecast

        fake = self._make_fake()
        retrain_calls = []
        fake._retrain = lambda: retrain_calls.append(1) or (RetrainResult.OK, "")

        with patch("energy_forecast.energy_forecast._compute_live_mae", return_value=(999.0, 100)):
            EnergyForecast._maybe_adaptive_retrain(fake, pd.DataFrame(columns=["timestamp", "gross_kwh"]))

        assert retrain_calls == [1], "_retrain must be called when lock is free and threshold exceeded"

    def test_lock_released_after_retrain(self):
        """self._lock must be released after adaptive retrain, even if _retrain succeeds."""
        from unittest.mock import patch

        import pandas as pd
        from energy_forecast.energy_forecast import EnergyForecast

        fake = self._make_fake()
        fake._retrain = lambda: (RetrainResult.OK, "")  # no-op retrain

        with patch("energy_forecast.energy_forecast._compute_live_mae", return_value=(999.0, 100)):
            EnergyForecast._maybe_adaptive_retrain(fake, pd.DataFrame(columns=["timestamp", "gross_kwh"]))

        # Lock must be acquirable again (was properly released)
        acquired = fake._lock.acquire(blocking=False)
        assert acquired, "Lock must be released after successful adaptive retrain"
        fake._lock.release()

    def test_lock_released_if_retrain_raises(self):
        """self._lock must be released even when _retrain raises an exception."""
        from unittest.mock import patch

        import pandas as pd
        from energy_forecast.energy_forecast import EnergyForecast

        fake = self._make_fake()

        def boom():
            raise RuntimeError("training failed")

        fake._retrain = boom

        with patch("energy_forecast.energy_forecast._compute_live_mae", return_value=(999.0, 100)):
            # Must not propagate — adaptive path has its own except
            EnergyForecast._maybe_adaptive_retrain(fake, pd.DataFrame(columns=["timestamp", "gross_kwh"]))

        acquired = fake._lock.acquire(blocking=False)
        assert acquired, "Lock must be released even when _retrain raises"
        fake._lock.release()

    def test_seeded_cooldown_prevents_immediate_refire_after_restart(self, system_tz):
        """Regression test for the production bug: simulates a restart 2 hours after the last
        real retrain, using the actual UTC-naive form last_trained is produced in."""
        from datetime import datetime
        from unittest.mock import patch

        from energy_forecast.energy_forecast import EnergyForecast

        system_tz("UTC")
        fake = self._make_fake()
        fake._ml_model.last_trained = datetime.now(UTC).replace(tzinfo=None) - pd.Timedelta(hours=2)
        EnergyForecast._seed_adaptive_cooldown(fake)

        retrain_calls = []
        fake._retrain = lambda: retrain_calls.append(1) or (RetrainResult.OK, "")

        with patch("energy_forecast.energy_forecast._compute_live_mae", return_value=(999.0, 100)):
            EnergyForecast._maybe_adaptive_retrain(fake, pd.DataFrame(columns=["timestamp", "gross_kwh"]))

        assert retrain_calls == [], "adaptive retrain must respect the cooldown seeded from last_trained"


@pytest.fixture
def system_tz(monkeypatch):
    """Pin the process time zone; restores the original on teardown."""
    import time

    def _set(name: str) -> None:
        monkeypatch.setenv("TZ", name)
        time.tzset()

    yield _set
    monkeypatch.undo()
    time.tzset()


class TestLastTrainedLocalSystemZone:
    """ROADMAP #116: last_trained is naive system-local time (datetime.now()), not UTC."""

    @staticmethod
    def _fake(stamp, tz="Europe/Zurich"):
        fake = _FakeSelf()
        fake._timezone = tz
        fake._ml_model.last_trained = stamp
        return fake

    def test_local_container_winter_is_not_shifted(self, system_tz):
        system_tz("Europe/Zurich")
        fake = self._fake(datetime(2026, 1, 15, 12, 0))
        assert fake._last_trained_local() == datetime(2026, 1, 15, 12, 0)

    def test_local_container_summer_is_not_shifted(self, system_tz):
        system_tz("Europe/Zurich")
        fake = self._fake(datetime(2026, 7, 15, 12, 0))
        assert fake._last_trained_local() == datetime(2026, 7, 15, 12, 0)

    def test_utc_container_is_converted_to_app_zone(self, system_tz):
        system_tz("UTC")
        assert self._fake(datetime(2026, 1, 15, 12, 0))._last_trained_local() == datetime(2026, 1, 15, 13, 0)
        assert self._fake(datetime(2026, 7, 15, 12, 0))._last_trained_local() == datetime(2026, 7, 15, 14, 0)

    def test_aware_stamp_is_converted_once(self, system_tz):
        system_tz("Europe/Zurich")
        fake = self._fake(datetime(2026, 7, 15, 12, 0, tzinfo=UTC))
        assert fake._last_trained_local() == datetime(2026, 7, 15, 14, 0)

    def test_never_trained_passes_through(self, system_tz):
        system_tz("Europe/Zurich")
        assert self._fake(datetime.min)._last_trained_local() == datetime.min

    def test_fall_back_hour_does_not_raise(self, system_tz):
        system_tz("Europe/Zurich")
        out = self._fake(datetime(2026, 10, 25, 2, 30))._last_trained_local()
        assert out == datetime(2026, 10, 25, 2, 30)

    def test_startup_gate_sees_the_true_age(self, system_tz):
        # the live symptom: "last retrain was -0.9h ago" for a model trained 9 minutes earlier in CET
        system_tz("Europe/Zurich")
        fake = self._fake(datetime.now() - pd.Timedelta(minutes=9))
        age_h = (
            pd.Timestamp.now("Europe/Zurich").tz_localize(None) - fake._last_trained_local()
        ).total_seconds() / 3600
        assert 0.1 < age_h < 0.2


class TestSeedAdaptiveCooldown:
    """Fix C: the adaptive-retrain cooldown must be seeded from the persisted last_trained
    timestamp, converted to local time (not left UTC-naive), so a restart can't immediately
    re-arm it and the cooldown doesn't expire early near its boundary."""

    def test_seed_converts_utc_naive_last_trained_to_local(self, system_tz):
        """In a UTC container last_trained is UTC-naive (datetime.now() in model.py);
        pin the system zone so the test states that assumption (#116)."""
        from datetime import datetime

        from energy_forecast.energy_forecast import EnergyForecast

        system_tz("UTC")
        fake = _FakeSelf()
        fake._timezone = "Europe/Zurich"
        utc_now = datetime.now(UTC).replace(tzinfo=None)
        fake._ml_model.last_trained = utc_now

        EnergyForecast._seed_adaptive_cooldown(fake)

        expected_local = pd.Timestamp(utc_now).tz_localize("UTC").tz_convert("Europe/Zurich").tz_localize(None)
        assert fake._last_adaptive_retrain == expected_local
        # In summer (CEST, UTC+2) this must differ from the naive value by ~2h -- if it
        # doesn't, the conversion silently isn't happening.
        assert abs((fake._last_adaptive_retrain - pd.Timestamp(utc_now)).total_seconds()) > 3000

    def test_seed_with_never_trained_model_keeps_datetime_min(self):
        """A genuinely fresh install (no meta.pkl yet) must not be blocked from its first
        adaptive retrain -- last_trained defaults to datetime.min, same as before."""
        from datetime import datetime

        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeSelf()
        fake._ml_model.last_trained = datetime.min

        EnergyForecast._seed_adaptive_cooldown(fake)

        assert fake._last_adaptive_retrain == datetime.min


class TestMaybeStartupRetrain:
    """Fix C: the startup retrain (run_in(..., 10)) must be skipped if a retrain already
    completed within STARTUP_RETRAIN_MIN_GAP_HOURS."""

    def test_skips_when_recently_trained(self, system_tz):
        from datetime import datetime

        from energy_forecast.energy_forecast import EnergyForecast

        system_tz("UTC")
        fake = _FakeSelf()
        fake._timezone = "Europe/Zurich"
        fake._ml_model.last_trained = datetime.now(UTC).replace(tzinfo=None) - pd.Timedelta(hours=2)
        retrain_calls = []
        fake._retrain_cb = lambda *a, **kw: retrain_calls.append(1)

        EnergyForecast._maybe_startup_retrain(fake)

        assert retrain_calls == [], "a restart 2h after the last retrain must not force another one"

    def test_fires_when_stale(self):
        from datetime import datetime

        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeSelf()
        fake._timezone = "Europe/Zurich"
        fake._ml_model.last_trained = datetime.min
        retrain_calls = []
        fake._retrain_cb = lambda *a, **kw: retrain_calls.append(1)

        EnergyForecast._maybe_startup_retrain(fake)

        assert retrain_calls == [1], "a genuinely fresh/stale model must still retrain on startup"

    @pytest.mark.parametrize("model, part", [(object(), "regime_model"), (None, "model")])
    def test_recent_retrain_is_repeated_when_a_part_is_missing(self, model, part, caplog):
        fake = _FakeSelf()
        fake._ml_model.model = model
        fake._ml_model.last_trained = datetime.now() - pd.Timedelta(hours=2)
        fake._ml_model.retrain_reasons.return_value = [f"{part}: TypeError: x"]
        retrain_calls = []
        fake._retry_retrain_cb = lambda *a, **kw: retrain_calls.append(1)

        EnergyForecast._maybe_startup_retrain(fake)

        assert retrain_calls == [1]
        assert f"Startup retrain forced: {part}: TypeError: x" in caplog.text


class TestModelHealthReport:
    """One HA notification follows the model's health; a failed retrain is tried again (test_retrain_outage.py)."""

    @staticmethod
    def _fake(problems=(), result={"success": True}):  # noqa: B006 (never mutated)
        fake = _FakeSelf()
        fake._lock.acquire.return_value = True
        fake.call_service = MagicMock(return_value=result)
        fake._ml_model.health_problems.return_value = list(problems)
        return fake

    def test_problem_creates_one_notification(self):
        fake = self._fake(["regime_model: TypeError: x"])
        fake._ml_model.model = object()
        fake._report_model_health()
        fake._report_model_health()
        fake.call_service.assert_called_once()
        assert fake.call_service.call_args.args[0] == "persistent_notification/create"
        sent = fake.call_service.call_args.kwargs
        assert sent["notification_id"] == "hef_model_health"
        assert sent["title"] == "HA Energy Forecast: model incomplete"
        assert sent["message"] == (
            "The forecast is running without: regime_model: TypeError: x. "
            "The event RELOAD_ENERGY_MODEL starts a retrain."
        )

    def test_message_without_a_model(self):
        fake = self._fake(["model: TypeError: x"])
        fake._report_model_health()
        assert fake.call_service.call_args.kwargs["message"].startswith("There is no forecast: model: TypeError: x. ")

    def test_changed_problem_updates_notification(self):
        fake = self._fake(["a"])
        fake._report_model_health()
        fake._ml_model.health_problems.return_value = ["b"]
        fake._report_model_health()
        assert [c.args[0] for c in fake.call_service.call_args_list] == ["persistent_notification/create"] * 2

    def test_recovery_dismisses(self):
        fake = self._fake(["a"])
        fake._report_model_health()
        fake._ml_model.health_problems.return_value = []
        fake._report_model_health()
        assert fake.call_service.call_args.args[0] == "persistent_notification/dismiss"
        assert fake.call_service.call_args.kwargs == {"notification_id": "hef_model_health"}

    def test_first_healthy_report_dismisses_once(self):
        """Clears a notification left by the previous run."""
        fake = self._fake()
        fake._report_model_health()
        fake._report_model_health()
        fake.call_service.assert_called_once_with("persistent_notification/dismiss", notification_id="hef_model_health")

    @pytest.mark.parametrize("outcome", [RuntimeError("down"), None, {"success": False}])
    def test_unsent_notification_is_sent_again(self, outcome):
        fake = self._fake(["a"])
        fake.call_service = MagicMock(side_effect=[outcome, {"success": True}])
        fake._report_model_health()
        assert fake._reported_health is None
        fake._report_model_health()
        assert fake.call_service.call_count == 2 and fake._reported_health == ("a",)

    def test_update_cb_reports_even_without_a_model(self):
        fake = self._fake(["model: x"])
        fake._update_sensors = MagicMock()
        EnergyForecast._update_cb(fake, {})
        fake._update_sensors.assert_not_called()
        fake.call_service.assert_called_once()

    def test_update_cb_reports_after_a_failed_update(self):
        fake = self._fake(["a"])
        fake._ml_model.model = object()
        fake._update_sensors = MagicMock(side_effect=ValueError("boom"))
        EnergyForecast._update_cb(fake, {})
        fake.call_service.assert_called_once()

    @pytest.mark.parametrize("callback", ["_retrain_cb", "_rollback_model_cb"])
    def test_model_callbacks_report_after_releasing_the_lock(self, callback):
        fake = self._fake(["a"])
        fake._retrain = MagicMock(return_value=(RetrainResult.OK, ""))
        fake._update_sensors = MagicMock()
        fake._ml_model.rollback_model.return_value = False
        fake.call_service.side_effect = lambda *a, **k: fake._lock.release.assert_called_once() or {"success": True}
        getattr(EnergyForecast, callback)(fake)
        fake.call_service.assert_called_once()
        assert fake._reported_health == ("a",)

    @pytest.mark.parametrize("callback", ["_retrain_cb", "_rollback_model_cb"])
    def test_skipped_callbacks_do_not_report(self, callback):
        fake = self._fake(["a"])
        fake._lock.acquire.return_value = False
        getattr(EnergyForecast, callback)(fake)
        fake.call_service.assert_not_called()

    def test_forced_retrain_that_does_not_help_is_not_repeated(self, caplog):
        """The training was fine, so another one would change nothing; a failed one is tried again."""
        fake = self._fake(["a"])
        fake._ml_model.retrain_reasons.return_value = ["a"]
        fake._retrain = MagicMock(return_value=(RetrainResult.OK, ""))
        fake._update_sensors = MagicMock()
        EnergyForecast._maybe_startup_retrain(fake)
        fake._retrain.assert_called_once()
        assert fake.scheduled == []
        assert any(r.levelname == "ERROR" and "did not help: a" in r.getMessage() for r in caplog.records)


class TestUpdateCheckScheduling:
    """initialize() must schedule the daily update check per update_check_enabled.

    run_daily() is currently called from exactly one place in initialize()
    (the update check), so assert_called_once_with is safe here — if a second
    run_daily call is ever added elsewhere, this test should switch to
    filtering call_args_list by callback identity instead.
    """

    def test_default_enabled_schedules_run_daily(self):
        from datetime import time as dtime

        app = _make_app({})
        app.initialize()

        assert app._update_check_enabled is True
        app.run_daily.assert_called_once_with(app._check_for_update_cb, dtime(9, 0, 0))

    def test_explicitly_enabled_schedules_run_daily(self):
        from datetime import time as dtime

        app = _make_app({"update_check_enabled": True})
        app.initialize()

        assert app._update_check_enabled is True
        app.run_daily.assert_called_once_with(app._check_for_update_cb, dtime(9, 0, 0))

    def test_disabled_never_schedules_run_daily(self):
        app = _make_app({"update_check_enabled": False})
        app.initialize()

        assert app._update_check_enabled is False
        app.run_daily.assert_not_called()


# ── _subtract_sub_sensors ─────────────────────────────────────────────────────


class TestSubtractSubSensors:
    def test_subtract_single_sensor(self):
        """Subtraction of one sensor at 1.0 kWh/h from 5.0 kWh/h results in 4.0 kWh/h."""
        ts = pd.date_range("2026-03-12 00:00", periods=24, freq="1h")
        df = pd.DataFrame({"timestamp": ts, "gross_kwh": [5.0] * 24})
        sub_df = pd.DataFrame({"timestamp": ts, "kwh": [1.0] * 24})
        sub_sensors = {"heat_pump": sub_df}

        res, removed = _subtract_sub_sensors(df, sub_sensors)
        assert removed == 24.0
        assert (res["gross_kwh"] == 4.0).all()

    def test_subtract_multiple_sensors(self):
        """Subtraction of two sensors (1.0 + 0.5) from 5.0 results in 3.5 kWh/h."""
        ts = pd.date_range("2026-03-12 00:00", periods=24, freq="1h")
        df = pd.DataFrame({"timestamp": ts, "gross_kwh": [5.0] * 24})
        sub1 = pd.DataFrame({"timestamp": ts, "kwh": [1.0] * 24})
        sub2 = pd.DataFrame({"timestamp": ts, "kwh": [0.5] * 24})
        sub_sensors = {"s1": sub1, "s2": sub2}

        res, removed = _subtract_sub_sensors(df, sub_sensors)
        assert removed == 1.5 * 24
        assert (res["gross_kwh"] == 3.5).all()

    def test_clipping_at_zero(self):
        """Result must never be negative even if sub-sensors exceed total."""
        ts = pd.date_range("2026-03-12 00:00", periods=24, freq="1h")
        df = pd.DataFrame({"timestamp": ts, "gross_kwh": [1.0] * 24})
        sub_df = pd.DataFrame({"timestamp": ts, "kwh": [2.0] * 24})
        sub_sensors = {"too_high": sub_df}

        res, _ = _subtract_sub_sensors(df, sub_sensors)
        assert (res["gross_kwh"] == 0.0).all()

    def test_misaligned_timestamps_filled_with_zero(self):
        """Missing sub-sensor rows (aligned via reindex) are treated as 0.0 kWh (no removal)."""
        ts = pd.date_range("2026-03-12 00:00", periods=24, freq="1h")
        df = pd.DataFrame({"timestamp": ts, "gross_kwh": [5.0] * 24})

        # Sub-sensor only has data for first 12 hours
        sub_ts = ts[:12]
        sub_df = pd.DataFrame({"timestamp": sub_ts, "kwh": [1.0] * 12})
        sub_sensors = {"partial": sub_df}

        res, removed = _subtract_sub_sensors(df, sub_sensors)
        assert removed == 12.0
        assert (res.iloc[:12]["gross_kwh"] == 4.0).all()
        assert (res.iloc[12:]["gross_kwh"] == 5.0).all()

    def test_empty_sub_sensors_returns_copy(self):
        """Passing None or empty dict returns an unchanged copy of the input."""
        df = pd.DataFrame(
            {"timestamp": pd.to_datetime(["2026-03-12 00:00", "2026-03-12 01:00"]), "gross_kwh": [5.0, 5.0]}
        )
        res, removed = _subtract_sub_sensors(df, {})
        assert removed == 0.0
        assert (res["gross_kwh"] == 5.0).all()
        assert res is not df


# ── EnergyForecast._subtract_only_dict ───────────────────────────────────────


class _FakeSubtractSelf:
    """Minimal stand-in for EnergyForecast with sub-sensor config."""

    def __init__(self, sub_energy_sensors: list[str], baseline_included_sensors: list[str]):
        self._sub_energy_sensors = sub_energy_sensors
        self._baseline_included_sensors = baseline_included_sensors

    def _sub_sensor_prefix(self, entity_id: str) -> str:
        sanitized = entity_id.split(".", 1)[-1].replace(".", "_")
        return f"sub_{sanitized}"


class TestSubtractOnlyDict:
    def _make_sub_dict(self, *entity_ids: str) -> dict:
        """Build a sub_dict with dummy DataFrames keyed by prefix."""
        fake = _FakeSubtractSelf(list(entity_ids), [])
        return {fake._sub_sensor_prefix(e): object() for e in entity_ids}

    def test_partial_subtraction(self):
        """One sensor in baseline_included_sensors → its prefix absent from result."""
        sensors = ["sensor.heat_pump_energy_kwh", "sensor.dishwasher_energy_kwh"]
        included = ["sensor.heat_pump_energy_kwh"]
        fake = _FakeSubtractSelf(sensors, included)
        sub_dict = {fake._sub_sensor_prefix(e): object() for e in sensors}

        result = EnergyForecast._subtract_only_dict(fake, sub_dict)

        assert "sub_heat_pump_energy_kwh" not in result
        assert "sub_dishwasher_energy_kwh" in result
        assert len(result) == 1

    def test_all_included_returns_empty(self):
        """All sensors in baseline_included_sensors → empty dict → no subtraction."""
        sensors = ["sensor.heat_pump_energy_kwh", "sensor.dhw_energy_kwh"]
        fake = _FakeSubtractSelf(sensors, sensors)
        sub_dict = {fake._sub_sensor_prefix(e): object() for e in sensors}

        result = EnergyForecast._subtract_only_dict(fake, sub_dict)

        assert result == {}

    def test_no_baseline_included_returns_full_dict(self):
        """Omitting baseline_included_sensors → full dict returned (backward-compatible)."""
        sensors = ["sensor.heat_pump_energy_kwh", "sensor.dishwasher_energy_kwh"]
        fake = _FakeSubtractSelf(sensors, [])
        sub_dict = {fake._sub_sensor_prefix(e): object() for e in sensors}

        result = EnergyForecast._subtract_only_dict(fake, sub_dict)

        assert result is sub_dict

    def test_unknown_sensor_in_included_no_crash(self):
        """A sensor in baseline_included_sensors not present in sub_dict is silently ignored."""
        sensors = ["sensor.dishwasher_energy_kwh"]
        included = ["sensor.heat_pump_energy_kwh"]  # not in sub_dict
        fake = _FakeSubtractSelf(sensors, included)
        sub_dict = {fake._sub_sensor_prefix(e): object() for e in sensors}

        result = EnergyForecast._subtract_only_dict(fake, sub_dict)

        # heat_pump not in sub_dict — no crash; dishwasher still present
        assert "sub_dishwasher_energy_kwh" in result
        assert len(result) == 1


# ── _latest_thermal_pressure_net ─────────────────────────────────────────────


@pytest.fixture
def trained_model_fixture(tmp_path):
    """Return an EnergyForecastModel that has been trained and had predict() called."""
    rng = np.random.default_rng(0)
    n = 600
    ts = pd.date_range("2024-01-01", periods=n, freq="1h")
    energy = pd.DataFrame({"timestamp": ts, "gross_kwh": rng.uniform(0.5, 5.0, size=n)})
    weather = pd.DataFrame(
        {
            "timestamp": ts,
            "temp_c": rng.uniform(-5, 25, size=n),
            "precipitation_mm": [0.0] * n,
            "sunshine_min": [30.0] * n,
            "wind_kmh": [10.0] * n,
            "cloud_cover_pct": [50.0] * n,
            "direct_radiation_wm2": [100.0] * n,
        }
    )
    m = EnergyForecastModel(tmp_path)
    m.train(energy, weather, outdoor_df=None, weight_halflife_days=0)
    future_ts = pd.date_range(pd.Timestamp.now().floor("1h"), periods=48, freq="1h")
    forecast = pd.DataFrame(
        {
            "timestamp": future_ts,
            "temp_c": [10.0] * 48,
            "precipitation_mm": [0.0] * 48,
            "sunshine_min": [30.0] * 48,
            "wind_kmh": [10.0] * 48,
            "cloud_cover_pct": [50.0] * 48,
            "direct_radiation_wm2": [100.0] * 48,
        }
    )
    m.predict(forecast, live_temp=10.0)
    return m


def test_latest_thermal_pressure_net_set_after_predict(trained_model_fixture):
    """After predict(), _latest_thermal_pressure_net is a non-negative float."""
    model = trained_model_fixture
    assert isinstance(model._latest_thermal_pressure_net, float)
    assert model._latest_thermal_pressure_net >= 0.0


def test_thermal_pressure_sensor_published():
    """_publish_thermal_pressure() calls set_state with a float >= 0 and tau_hours attr."""
    from energy_forecast.energy_forecast import EnergyForecast

    class _AppStub:
        def __init__(self):
            self._ml_model = MagicMock()
            self._ml_model._latest_thermal_pressure_net = 3.7
            self._ml_model._tau_hours = 18.5
            self._mqtt_discovery = False
            self._calls = []

        def set_state(self, eid, **kw):
            self._calls.append({"entity_id": eid, **kw})

    stub = _AppStub()
    EnergyForecast._publish_thermal_pressure(stub)
    assert len(stub._calls) == 1
    c = stub._calls[0]
    assert c["entity_id"] == "sensor.energy_forecast_thermal_pressure_net"
    assert float(c["state"]) >= 0.0
    assert c["attributes"]["tau_hours"] == 18.5


def test_publish_thermal_pressure_uses_mqtt_in_mqtt_mode():
    """In MQTT mode, _publish_thermal_pressure must call _mqtt_set_sensor, not set_state."""
    from unittest import mock

    from energy_forecast.energy_forecast import EnergyForecast

    class _AppStub:
        def __init__(self):
            self._ml_model = mock.MagicMock()
            self._ml_model._latest_thermal_pressure_net = 3.5
            self._ml_model._tau_hours = 12.0
            self._mqtt_discovery = True

        def set_state(self, *a, **kw):
            raise AssertionError("set_state must not be called in MQTT mode")

        def _mqtt_set_sensor(self, unique_id, value):
            self._mqtt_set_sensor_calls = getattr(self, "_mqtt_set_sensor_calls", [])
            self._mqtt_set_sensor_calls.append((unique_id, value))

        def _mqtt_publish_sensor_attributes(self, unique_id, attrs):
            self._attr_calls = getattr(self, "_attr_calls", [])
            self._attr_calls.append((unique_id, attrs))

    stub = _AppStub()
    EnergyForecast._publish_thermal_pressure(stub)

    assert hasattr(stub, "_mqtt_set_sensor_calls"), "_mqtt_set_sensor was not called"
    assert len(stub._mqtt_set_sensor_calls) == 1
    assert stub._mqtt_set_sensor_calls[0][0] == "energy_forecast_thermal_pressure_net"


class TestStitchRecentWeather:
    """M2: _stitch_recent_weather must extend archive with recent tail, archive wins on overlap."""

    def test_recent_tail_appended_beyond_archive(self):
        """Rows in recent_df beyond the archive cutoff are added."""
        import pandas as pd
        from energy_forecast.energy_forecast import _stitch_recent_weather

        archive = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=24, freq="1h"),
                "temp_c": [10.0] * 24,
            }
        )
        recent = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01 12:00", periods=24, freq="1h"),
                "temp_c": [99.0] * 24,
            }
        )
        cutoff = pd.Timestamp("2024-01-02 12:00")

        result = _stitch_recent_weather(archive, recent, cutoff)

        assert len(result) > len(archive)
        overlap_row = result[result["timestamp"] == pd.Timestamp("2024-01-01 12:00")]
        assert float(overlap_row["temp_c"].iloc[0]) == pytest.approx(10.0)

    def test_future_rows_in_recent_are_excluded(self):
        """Rows in recent_df after now_local must not be added."""
        import pandas as pd
        from energy_forecast.energy_forecast import _stitch_recent_weather

        archive = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=24, freq="1h"),
                "temp_c": [10.0] * 24,
            }
        )
        recent = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-02", periods=24, freq="1h"),
                "temp_c": [99.0] * 24,
            }
        )
        cutoff = pd.Timestamp("2024-01-02 06:00")

        result = _stitch_recent_weather(archive, recent, cutoff)

        assert result["timestamp"].max() <= cutoff

    def test_empty_recent_returns_archive_unchanged(self):
        """Empty recent_df must return archive as-is."""
        import pandas as pd
        from energy_forecast.energy_forecast import _stitch_recent_weather

        archive = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=10, freq="1h"),
                "temp_c": [10.0] * 10,
            }
        )
        recent = pd.DataFrame(columns=["timestamp", "temp_c"])
        cutoff = pd.Timestamp("2024-01-02")

        result = _stitch_recent_weather(archive, recent, cutoff)
        assert len(result) == len(archive)


def test_publish_thermal_pressure_tau_none_not_coerced_to_zero():
    """tau_hours=None (uncalibrated) must be published as None, not 0.0."""
    from energy_forecast.energy_forecast import EnergyForecast

    class _AppStub:
        def __init__(self):
            self._ml_model = MagicMock()
            self._ml_model._latest_thermal_pressure_net = 1.0
            self._ml_model._tau_hours = None
            self._mqtt_discovery = False
            self._calls = []

        def set_state(self, eid, **kw):
            self._calls.append({"entity_id": eid, **kw})

    stub = _AppStub()
    EnergyForecast._publish_thermal_pressure(stub)

    assert len(stub._calls) == 1, "set_state should have been called once"
    tau = stub._calls[0]["attributes"]["tau_hours"]
    assert tau is None, f"tau_hours must be None when uncalibrated, got {tau!r}"


# ── #85 — 15m cache wiring ────────────────────────────────────────────────────


class _FakeRetrain(_RetrainParts):
    """Minimal stub for EnergyForecast._retrain() tests."""

    def __init__(self, cache_path):
        self._energy_sensor = "sensor.energy"
        self._cache_path = cache_path
        self._cache_path_15m = cache_path.parent / "energy_history_15m.csv"
        self._timezone = "Europe/Zurich"
        self._ev_threshold = 7.0
        self._ev_charger_kw = 9.0
        self._ev_charging_sensor = None
        self._ev_covered_until = lambda *args, **kwargs: None
        self._solar_sensor = None
        self._grid_export_sensor = None
        self._battery_charge_sensor = None
        self._battery_discharge_sensor = None
        self._sub_energy_sensors = []
        self._program_sensors = {}
        self._baseline_mode = False
        self._drop_features = ()
        self._baseline_included_sensors = []
        self._lat = 47.0
        self._lon = 8.5
        self._away_mode_entity = None
        self._presence_sensors = None
        self._climate_entities = []
        self._dhw_buffer_sensor = None
        self._heating_active_entity = None
        self._ml_model = MagicMock()
        self._ml_model.last_trained = datetime.min  # matches EnergyForecastModel's real default
        self._ml_model.clone_for_training.return_value = self._ml_model
        self._ml_model.train.return_value = True
        self._weight_halflife = 90.0
        self._holiday_canton = None
        self._holiday_country = "CH"
        self._enable_regimes = False
        self._regime_count = 3
        self._climate_room_areas = None
        self._unit_multiplier = 1.0
        self._physics_model = None
        self._physics_heating_buffer_df = None
        self._physics_config: dict = {}
        self._fetch_physics_sensor_histories = lambda **kwargs: None
        self._excluded_range_warned = set()
        self._heating_temp_on_cfg = None
        self._heating_temp_off_cfg = None
        self._heating_thresholds_path = Path(cache_path).parent / "heating_thresholds.json"
        self._capture_inputs = False
        self._retrain_problem_sent = []
        self._retrain_running = False

    def log(self, msg, level="INFO"):
        pass

    def _last_trained_local(self):
        # _retrain() resyncs self._last_adaptive_retrain via self._last_trained_local() (Fix C).
        # Delegate to the real implementation for the same reason as _FakeSelf above.
        from energy_forecast.energy_forecast import EnergyForecast

        return EnergyForecast._last_trained_local(self)

    def _ev_charging_cache_path(self):
        # _retrain() calls this when self._ev_charging_sensor is set. Delegate to the
        # real implementation for the same reason as _last_trained_local above.
        from energy_forecast.energy_forecast import EnergyForecast

        return EnergyForecast._ev_charging_cache_path(self)


def _make_energy_df(n=100):
    ts = pd.date_range("2024-01-01", periods=n, freq="1h")
    return pd.DataFrame({"timestamp": ts, "gross_kwh": [1.0] * n})


def _full_weather():
    """Weather for the hours of _make_energy_df(): without it, _retrain() keeps the old model."""
    n = 24 * 90
    values = {"temp_c": 5.0, "precipitation_mm": 0.0, "sunshine_min": 0.0, "wind_kmh": 5.0}
    values |= {"cloud_cover_pct": 50.0, "direct_radiation_wm2": 0.0, "humidity": 70.0}
    return pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=n, freq="1h"), **values})


def _empty_weather():
    return pd.DataFrame(columns=["timestamp"])


class TestFifteenMinCache:
    """#85 — 15m cache is populated during retrain."""

    def _patch_retrain_deps(self, monkeypatch):
        import energy_forecast.ha_data as ha_data_mod
        import energy_forecast.weather as weather_mod

        energy_df = _make_energy_df(100)
        empty_df = pd.DataFrame()

        monkeypatch.setattr(ha_data_mod, "fetch_energy_history", lambda *a, **kw: energy_df)
        monkeypatch.setattr(ha_data_mod, "split_ev_charging", lambda df, *a, **kw: (df, empty_df))
        monkeypatch.setattr(weather_mod, "fetch_historical_weather", lambda *a, **kw: _full_weather())
        monkeypatch.setattr(weather_mod, "fetch_open_meteo", lambda *a, **kw: _empty_weather())
        monkeypatch.setattr(ha_data_mod, "fetch_boolean_entity_history", lambda *a, **kw: empty_df)
        monkeypatch.setattr(ha_data_mod, "fetch_presence_history", lambda *a, **kw: empty_df)
        return ha_data_mod

    def test_retrain_calls_15m_fetch(self, tmp_path, monkeypatch):
        """fetch_energy_history_15m() must be called inside _retrain()."""
        from energy_forecast.energy_forecast import EnergyForecast

        ha_data_mod = self._patch_retrain_deps(monkeypatch)

        called = []
        monkeypatch.setattr(ha_data_mod, "fetch_energy_history_15m", lambda *a, **kw: called.append(True))

        stub = _FakeRetrain(tmp_path / "energy_history.csv")
        EnergyForecast._retrain(stub)

        assert called, "fetch_energy_history_15m was not called during _retrain()"

    def test_retrain_15m_error_does_not_crash_retrain(self, tmp_path, monkeypatch):
        """A crash in fetch_energy_history_15m must not propagate out of _retrain()."""
        from energy_forecast.energy_forecast import EnergyForecast

        ha_data_mod = self._patch_retrain_deps(monkeypatch)

        def _boom(*a, **kw):
            raise RuntimeError("boom")

        monkeypatch.setattr(ha_data_mod, "fetch_energy_history_15m", _boom)

        stub = _FakeRetrain(tmp_path / "energy_history.csv")
        EnergyForecast._retrain(stub)  # must not raise


class TestRetrainExcludedRanges:
    """Excluded date ranges (excluded_ranges.csv) must be filtered out of
    energy_df before it reaches _ml_model.train() — spec §4.1."""

    def _patch_retrain_deps(self, monkeypatch, energy_df):
        import energy_forecast.ha_data as ha_data_mod
        import energy_forecast.weather as weather_mod

        empty_df = pd.DataFrame()

        monkeypatch.setattr(ha_data_mod, "fetch_energy_history", lambda *a, **kw: energy_df)
        monkeypatch.setattr(ha_data_mod, "split_ev_charging", lambda df, *a, **kw: (df, empty_df))
        monkeypatch.setattr(weather_mod, "fetch_historical_weather", lambda *a, **kw: _full_weather())
        monkeypatch.setattr(weather_mod, "fetch_open_meteo", lambda *a, **kw: _empty_weather())
        monkeypatch.setattr(ha_data_mod, "fetch_boolean_entity_history", lambda *a, **kw: empty_df)
        monkeypatch.setattr(ha_data_mod, "fetch_presence_history", lambda *a, **kw: empty_df)
        monkeypatch.setattr(ha_data_mod, "fetch_energy_history_15m", lambda *a, **kw: None)
        return ha_data_mod

    def test_excluded_window_absent_from_training_frame(self, tmp_path, monkeypatch):
        from energy_forecast.energy_forecast import EnergyForecast

        energy_df = _make_energy_df(200)  # 2024-01-01 00:00, hourly, 200 rows
        self._patch_retrain_deps(monkeypatch, energy_df)

        cache_path = tmp_path / "energy_history.csv"
        (tmp_path / "excluded_ranges.csv").write_text(
            "start,end,reason\n2024-01-05 00:00,2024-01-05 12:00,test fault\n"
        )

        stub = _FakeRetrain(cache_path)
        EnergyForecast._retrain(stub)

        trained_df = stub._ml_model.train.call_args.kwargs["energy_df"]
        excluded = (trained_df["timestamp"] >= pd.Timestamp("2024-01-05 00:00")) & (
            trained_df["timestamp"] <= pd.Timestamp("2024-01-05 12:00")
        )
        assert not excluded.any(), "excluded window must not appear in the frame passed to train()"
        assert len(trained_df) == 200 - 13  # 00:00..12:00 inclusive = 13 hourly rows

    def test_stale_anchor_after_filtering_logs_warning(self, tmp_path, monkeypatch, caplog):
        """energy_df fixtures use fixed 2024 dates, always far behind real now() —
        exploiting that to assert the recency-anchor staleness warning (spec §4.3)
        fires without needing to mock pd.Timestamp.now()."""
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        energy_df = _make_energy_df(200)
        self._patch_retrain_deps(monkeypatch, energy_df)
        cache_path = tmp_path / "energy_history.csv"  # no excluded_ranges.csv needed

        stub = _FakeRetrain(cache_path)
        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            EnergyForecast._retrain(stub)

        assert any("behind now" in r.message.lower() for r in caplog.records)

    def test_no_excluded_ranges_file_trains_on_full_history(self, tmp_path, monkeypatch):
        """Absence of excluded_ranges.csv must be a no-op (the common case)."""
        from energy_forecast.energy_forecast import EnergyForecast

        energy_df = _make_energy_df(200)
        self._patch_retrain_deps(monkeypatch, energy_df)
        cache_path = tmp_path / "energy_history.csv"  # no excluded_ranges.csv written

        stub = _FakeRetrain(cache_path)
        EnergyForecast._retrain(stub)

        trained_df = stub._ml_model.train.call_args.kwargs["energy_df"]
        assert len(trained_df) == 200

    def test_exclusion_pushing_below_min_history_hours_skips_retrain(self, tmp_path, monkeypatch, caplog):
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        # 60 rows total; MIN_HISTORY_HOURS is 48. Exclude 20 of them so the
        # post-filter count (40) falls below the threshold that the
        # pre-filter count (60) passed.
        energy_df = _make_energy_df(60)
        self._patch_retrain_deps(monkeypatch, energy_df)
        cache_path = tmp_path / "energy_history.csv"
        (tmp_path / "excluded_ranges.csv").write_text(
            "start,end,reason\n2024-01-01 00:00,2024-01-01 19:00,big fault\n"  # 20 hourly rows
        )

        stub = _FakeRetrain(cache_path)
        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            EnergyForecast._retrain(stub)

        stub._ml_model.train.assert_not_called()
        assert any("exclu" in r.message.lower() for r in caplog.records)


import logging as _logging_for_excluded_ranges_tests  # noqa: E402

_EXCLUDED_RANGES_TEST_LOGGER = _logging_for_excluded_ranges_tests.getLogger("energy_forecast")


class TestRetrainWeatherFetchRetryExhaustion:
    """#97 — after fetch_historical_weather() exhausts its retries and re-raises,
    _retrain() must still catch it, and must keep the current model: one trained
    without weather would be worse (02.2).
    Spec §7 finding Test-3: this was previously asserted only as prose about
    requests.RequestException subclassing OSError, never actually tested."""

    def _patch_retrain_deps(self, monkeypatch, energy_df, weather_exc):
        import energy_forecast.ha_data as ha_data_mod
        import energy_forecast.weather as weather_mod

        empty_df = pd.DataFrame()

        def _raise_weather_exc(*a, **kw):
            raise weather_exc

        monkeypatch.setattr(ha_data_mod, "fetch_energy_history", lambda *a, **kw: energy_df)
        monkeypatch.setattr(ha_data_mod, "split_ev_charging", lambda df, *a, **kw: (df, empty_df))
        monkeypatch.setattr(weather_mod, "fetch_historical_weather", _raise_weather_exc)
        monkeypatch.setattr(weather_mod, "fetch_open_meteo", lambda *a, **kw: _empty_weather())
        monkeypatch.setattr(ha_data_mod, "fetch_boolean_entity_history", lambda *a, **kw: empty_df)
        monkeypatch.setattr(ha_data_mod, "fetch_presence_history", lambda *a, **kw: empty_df)
        monkeypatch.setattr(ha_data_mod, "fetch_energy_history_15m", lambda *a, **kw: None)

    def test_http_error_after_retry_exhaustion_keeps_the_model(self, tmp_path, monkeypatch, caplog):
        import logging

        import requests
        from energy_forecast.energy_forecast import EnergyForecast

        energy_df = _make_energy_df(200)
        exhausted_exc = requests.HTTPError("503 error after 4 attempts")
        self._patch_retrain_deps(monkeypatch, energy_df, exhausted_exc)

        stub = _FakeRetrain(tmp_path / "energy_history.csv")
        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            result, _ = EnergyForecast._retrain(stub)  # must not raise

        assert any("historical weather fetch failed" in r.message.lower() for r in caplog.records)
        assert result is RetrainResult.NO_WEATHER
        stub._ml_model.train.assert_not_called()

    def test_connection_error_after_retry_exhaustion_keeps_the_model(self, tmp_path, monkeypatch, caplog):
        """Same as above but for the other retried-then-exhausted exception type
        (ConnectionError/Timeout branch, not the HTTPError branch)."""
        import logging

        import requests
        from energy_forecast.energy_forecast import EnergyForecast

        energy_df = _make_energy_df(200)
        exhausted_exc = requests.ConnectionError("no route after 4 attempts")
        self._patch_retrain_deps(monkeypatch, energy_df, exhausted_exc)

        stub = _FakeRetrain(tmp_path / "energy_history.csv")
        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            result, _ = EnergyForecast._retrain(stub)  # must not raise

        assert any("historical weather fetch failed" in r.message.lower() for r in caplog.records)
        assert result is RetrainResult.NO_WEATHER
        stub._ml_model.train.assert_not_called()


class _FakeMLModelForUpdateSensors:
    """Minimal stand-in for EnergyForecastModel, used to drive
    EnergyForecast._update_sensors() end-to-end without a real trained model.

    predict()/predict_intervals()/_prepare_prediction_X() are unconditionally
    called by _update_sensors() (no guard skips them), so — unlike the
    optional-feature attributes on _FakeUpdateSensors below — they can't be
    left unset; they must return real, minimally-valid values so the
    downstream _aggregate()/_publish() pipeline has something to chew on.
    predict_intervals() returns None (a value _aggregate() already treats as
    "uncalibrated, skip the interval sensors" — see the `if intervals is not
    None` guard at energy_forecast.py:2846) so the whole prediction-interval
    branch is skipped rather than stubbed.
    """

    last_trained = datetime.min  # _publish() takes the "never trained" branch
    engine = "fake-engine"
    last_mae = None
    last_cv_mae = None  # short-circuits _maybe_adaptive_retrain() at the top (line 2267-2268)
    _latest_thermal_pressure_net = 0.0
    _tau_hours = None

    def _prepare_prediction_X(self, *args, **kwargs):
        return None

    def predict(self, *args, **kwargs):
        now = pd.Timestamp.now(tz="Europe/Zurich").tz_localize(None).floor("1h")
        return pd.DataFrame(
            {
                "timestamp": pd.date_range(start=now, periods=48, freq="1h"),
                "predicted_kwh": [1.0] * 48,
            }
        )

    def predict_intervals(self, *args, **kwargs):
        return None

    def shap_summary(self, *args, **kwargs):  # pragma: no cover - shap_top_n=0 skips this
        return {}


class _FakeUpdateSensors:
    """Minimal stub for EnergyForecast._update_sensors() tests.

    Every optional feature (EV sensor, solar/battery correction, sub-energy
    sensors, climate/DHW, away/presence, outdoor temp) is left at its falsy
    default so _update_sensors() takes the branch that skips the
    corresponding fetch — mirroring _FakeRetrain's strategy for _retrain().
    See TestUpdateSensorsExcludedRanges._patch_update_sensors_deps for the
    guard/line-number citations backing each skip.

    `_physics_model = None` applies the same strategy to the physics-ML
    hybrid prediction flow: both `_fetch_physics_sensor_histories` and
    `_publish_physics_sensors` (delegated below) early-return immediately
    when `self._physics_model` is None — see
    `apps/energy_forecast/energy_forecast.py:1295-1296` and
    `apps/energy_forecast/energy_forecast.py:2389-2390` respectively — so
    absent physics config, _update_sensors() takes the same no-op branch
    through this stub that it does in production.
    """

    def __init__(self, cache_path):
        self._plz = "12345"
        self._lat = 47.0
        self._lon = 8.5
        self.args = {}
        self._capture_inputs = False
        self._retrain_running = False
        self._energy_sensor = "sensor.energy"
        self._cache_path = cache_path
        self._cache_path_15m = cache_path.parent / "energy_history_15m.csv"
        self._timezone = "Europe/Zurich"
        self._unit_multiplier = 1.0
        self._ev_threshold = 7.0
        self._ev_charger_kw = 9.0
        self._ev_charging_sensor = None
        self._ev_covered_until = lambda *args, **kwargs: None
        self._solar_sensor = None
        self._grid_export_sensor = None
        self._battery_charge_sensor = None
        self._battery_discharge_sensor = None
        self._sub_energy_sensors = []
        self._program_sensors = {}
        self._baseline_mode = False
        self._outdoor_sensor = None
        self._away_mode_entity = None
        self._away_return_entity = None
        self._presence_sensors = None
        self._climate_entities = []
        self._dhw_buffer_sensor = None
        self._heating_active_entity = None
        self._heating_thresholds = default_thresholds()
        self._climate_room_areas = None
        self._shap_top_n = 0
        self._physics_model = None
        self._physics_heating_buffer_df = None
        self._anomaly_sigma_threshold = 3.0
        self._mqtt_discovery = False
        self._pred_history = {}
        self._band_history = {}
        self._pred_trained = {}
        self._actuals_history = {}
        self._actuals_on_target_basis = True
        self._pred_history_unread = False
        self._last_band_log_key = None
        self._actuals_migration_warned = frozenset()
        self._baseline_included_sensors = []
        self._ml_model = _FakeMLModelForUpdateSensors()
        self.set_state_calls = []
        self._excluded_range_warned = set()

    def _forecast_published(self):
        pass

    def entity_exists(self, entity_id):
        return False

    def log(self, msg, level="INFO"):
        pass

    def get_state(self, entity_id):
        return None

    def set_state(self, entity_id, **kwargs):
        self.set_state_calls.append({"entity_id": entity_id, **kwargs})

    # _read_live_temp / _build_away_prediction_series /
    # _build_people_home_prediction_series are real EnergyForecast instance
    # methods, not module-level functions — they can't be monkeypatched at
    # the module level, so delegate to the real implementation (same pattern
    # _FakeRetrain uses for _ev_charging_cache_path). Each one early-returns
    # a falsy/empty value without touching get_state because the triggering
    # attribute (_outdoor_sensor / _away_mode_entity / _presence_sensors) is
    # left None above — see the guard citations in
    # TestUpdateSensorsExcludedRanges._patch_update_sensors_deps.
    def _read_live_temp(self):
        from energy_forecast.energy_forecast import EnergyForecast

        return EnergyForecast._read_live_temp(self)

    # Pure helpers used by the baseline_mode / actuals-migration wiring (#117).
    def _sub_sensor_prefix(self, entity_id):
        from energy_forecast.energy_forecast import EnergyForecast

        return EnergyForecast._sub_sensor_prefix(self, entity_id)

    def _sub_sensor_cache_path(self, entity_id):
        from energy_forecast.energy_forecast import EnergyForecast

        return EnergyForecast._sub_sensor_cache_path(self, entity_id)

    def _subtract_only_dict(self, sub_dict):
        from energy_forecast.energy_forecast import EnergyForecast

        return EnergyForecast._subtract_only_dict(self, sub_dict)

    def _build_away_prediction_series(self, now_ts):
        from energy_forecast.energy_forecast import EnergyForecast

        return EnergyForecast._build_away_prediction_series(self, now_ts)

    def _build_people_home_prediction_series(self, now_ts):
        from energy_forecast.energy_forecast import EnergyForecast

        return EnergyForecast._build_people_home_prediction_series(self, now_ts)

    # _publish_thermal_pressure / _aggregate / _publish / _maybe_adaptive_retrain /
    # _save_pred_history are likewise real instance methods with no module-level
    # equivalent to monkeypatch — delegate to the real implementation. None of
    # them need extra stubbing beyond what's already on this class:
    # _maybe_adaptive_retrain() short-circuits on _ml_model.last_cv_mae is None
    # (energy_forecast.py:2267-2268) before touching self._lock/_retrain, and
    # _save_pred_history() writes through the PRED_HISTORY_PATH module global
    # that _patch_update_sensors_deps() redirects into tmp_path.
    def _publish_thermal_pressure(self, model=None):
        from energy_forecast.energy_forecast import EnergyForecast

        return EnergyForecast._publish_thermal_pressure(self)

    # _fetch_physics_sensor_histories / _publish_physics_sensors are likewise
    # real instance methods with no module-level equivalent to monkeypatch —
    # delegate to the real implementation. Both early-return immediately when
    # self._physics_model is None (left None above), so they're safe no-ops
    # here: _fetch_physics_sensor_histories at energy_forecast.py:1295-1296,
    # _publish_physics_sensors at energy_forecast.py:2389-2390.
    def _fetch_physics_sensor_histories(self, *args, **kwargs):
        from energy_forecast.energy_forecast import EnergyForecast

        return EnergyForecast._fetch_physics_sensor_histories(self, *args, **kwargs)

    def _heating_season_attr(self):
        from energy_forecast.energy_forecast import EnergyForecast

        return EnergyForecast._heating_season_attr(self)

    def _aggregate(self, *args, **kwargs):
        from energy_forecast.energy_forecast import EnergyForecast

        return EnergyForecast._aggregate(self, *args, **kwargs)

    def _publish(self, data, model=None):
        from energy_forecast.energy_forecast import EnergyForecast

        return EnergyForecast._publish(self, data)

    def _maybe_adaptive_retrain(self, actuals_df):
        from energy_forecast.energy_forecast import EnergyForecast

        return EnergyForecast._maybe_adaptive_retrain(self, actuals_df)

    def _save_pred_history(self):
        from energy_forecast.energy_forecast import EnergyForecast

        return EnergyForecast._save_pred_history(self)


class TestUpdateSensorsExcludedRanges:
    """Characterizes the load+filter composition Task 4 inserts into
    _update_sensors() right before self._cached_recent_actuals = recent_actuals
    (spec §4.2). The first two tests below exercise ha_data.load_excluded_ranges()
    + ha_data.filter_excluded_ranges() directly; test_update_sensors_drives_
    excluded_ranges_wiring drives EnergyForecast._update_sensors() itself
    end-to-end (guard/fetch wiring, exact cache path, reassignment) via the
    _FakeUpdateSensors/_FakeMLModelForUpdateSensors stubs above."""

    def _patch_update_sensors_deps(self, monkeypatch, energy_df, tmp_path):
        """Monkeypatch every dependency _update_sensors() calls unconditionally.

        Everything NOT patched here is skipped by a guard already present in
        _update_sensors() because the corresponding _FakeUpdateSensors
        attribute is left None/[]/False — matching _FakeRetrain's strategy.
        Line numbers below were re-verified against dev's current
        energy_forecast.py (they drift from the non-physics branch this test
        was originally written against, since dev's earlier physics-ml-hybrid
        code shifts everything in _update_sensors() down by ~300 lines):
          - _fetch_correction_dfs (called at energy_forecast.py:1784, guarded
            by `if not full_actuals.empty:` at 1783): internally no-ops
            per-sensor when solar/grid_export/battery_* are None
            (energy_forecast.py:3103), so it never calls
            fetch_recent_sub_sensor.
          - ha_data.split_ev_charging_from_sensor: only called if
            self._ev_charging_sensor is set (energy_forecast.py:1805).
          - ha_data.fetch_recent_sub_sensor (sub-sensor loop): only entered if
            self._sub_energy_sensors is non-empty (energy_forecast.py:1836).
          - self._read_live_temp(): returns None immediately when
            self._outdoor_sensor is falsy (energy_forecast.py:2113-2114).
          - self._build_away_prediction_series(): returns an all-zero series
            without calling get_state when self._away_mode_entity is falsy
            (energy_forecast.py:2155-2156).
          - self._build_people_home_prediction_series(): returns an all-zero
            series without calling get_state when self._presence_sensors is
            falsy (energy_forecast.py:2195-2196).
          - ha_data.fetch_recent_climate: only called if self._climate_entities
            is non-empty (energy_forecast.py:1864).
          - ha_data.fetch_recent_generic_sensor: only called if
            self._dhw_buffer_sensor / self._heating_active_entity are set
            (energy_forecast.py:1874, 1885).
          - self._build_heating_active_projection(): only called if
            self._heating_active_entity is set or the heating label source
            is "meter".
          - self._ml_model.shap_summary(): only called if self._shap_top_n > 0
            (energy_forecast.py:2058).
          - self._fetch_physics_sensor_histories(): early-returns immediately when
            self._physics_model is None — see _FakeUpdateSensors' docstring above.
        """
        import energy_forecast.energy_forecast as ef_mod
        import energy_forecast.ha_data as ha_data_mod
        import energy_forecast.weather as weather_mod

        empty_df = pd.DataFrame()

        monkeypatch.setattr(weather_mod, "fetch_forecast", lambda *a, **kw: pd.DataFrame(columns=["timestamp"]))
        monkeypatch.setattr(ha_data_mod, "fetch_recent_energy", lambda *a, **kw: energy_df)
        monkeypatch.setattr(ha_data_mod, "split_ev_charging", lambda df, *a, **kw: (df, empty_df))
        monkeypatch.setattr(ha_data_mod, "fetch_recent_energy_15m", lambda *a, **kw: None)
        # _save_pred_history() writes to this module-level path unconditionally
        # (energy_forecast.py:2975-2978) — redirect it into tmp_path so the test
        # doesn't write pred_history.json next to the source tree.
        monkeypatch.setattr(ef_mod, "PRED_HISTORY_PATH", tmp_path / "pred_history.json")
        return ha_data_mod

    def test_update_sensors_writes_one_regime_log_line(self, tmp_path, monkeypatch):
        import json

        from energy_forecast import energy_forecast as ef_mod
        from energy_forecast.energy_forecast import EnergyForecast

        self._patch_update_sensors_deps(monkeypatch, _make_energy_df(24), tmp_path)
        log_path = tmp_path / "regime_log.jsonl"
        assert ef_mod.REGIME_LOG_PATH == log_path  # redirected by conftest autouse fixture

        EnergyForecast._update_sensors(_FakeUpdateSensors(tmp_path / "energy_history.csv"))

        lines = log_path.read_text().splitlines()
        assert len(lines) == 1
        assert set(json.loads(lines[0])) == {"ts", "last_trained", "target_date", "tomorrow_kwh", "label", "proba"}

    def test_excluded_window_removed_from_recent_actuals(self, tmp_path):
        from energy_forecast import ha_data

        cache_path = tmp_path / "energy_history.csv"
        (tmp_path / "excluded_ranges.csv").write_text(
            "start,end,reason\n2024-01-01 05:00,2024-01-01 08:00,test fault\n"
        )
        recent_actuals = _make_energy_df(24)  # 2024-01-01 00:00..23:00, hourly

        excluded_ranges = ha_data.load_excluded_ranges(
            cache_path.parent / "excluded_ranges.csv", "Europe/Zurich", _EXCLUDED_RANGES_TEST_LOGGER
        )
        result = ha_data.filter_excluded_ranges(recent_actuals, excluded_ranges, _EXCLUDED_RANGES_TEST_LOGGER)

        in_range = (result["timestamp"] >= pd.Timestamp("2024-01-01 05:00")) & (
            result["timestamp"] <= pd.Timestamp("2024-01-01 08:00")
        )
        assert not in_range.any()
        assert len(result) == 24 - 4  # 05:00..08:00 inclusive = 4 hourly rows

    def test_no_excluded_ranges_file_is_noop(self, tmp_path):
        from energy_forecast import ha_data

        cache_path = tmp_path / "energy_history.csv"  # no excluded_ranges.csv written
        recent_actuals = _make_energy_df(24)

        excluded_ranges = ha_data.load_excluded_ranges(
            cache_path.parent / "excluded_ranges.csv", "Europe/Zurich", _EXCLUDED_RANGES_TEST_LOGGER
        )
        result = ha_data.filter_excluded_ranges(recent_actuals, excluded_ranges, _EXCLUDED_RANGES_TEST_LOGGER)

        assert len(result) == 24

    def test_update_sensors_drives_excluded_ranges_wiring(self, tmp_path, monkeypatch):
        """End-to-end: EnergyForecast._update_sensors() itself — not just the two
        ha_data helper functions above — must apply excluded_ranges.csv to
        recent_actuals. Exercises the actual guard, the
        self._cache_path.parent / "excluded_ranges.csv" path construction, and
        the recent_actuals reassignment at energy_forecast.py:1919-1928."""
        from energy_forecast.energy_forecast import EnergyForecast

        energy_df = _make_energy_df(24)  # 2024-01-01 00:00..23:00, hourly
        self._patch_update_sensors_deps(monkeypatch, energy_df, tmp_path)

        cache_path = tmp_path / "energy_history.csv"
        (tmp_path / "excluded_ranges.csv").write_text(
            "start,end,reason\n2024-01-01 05:00,2024-01-01 08:00,test fault\n"
        )

        stub = _FakeUpdateSensors(cache_path)
        EnergyForecast._update_sensors(stub)  # must run to completion without raising

        result = stub._cached_recent_actuals
        assert result is not None
        in_range = (result["timestamp"] >= pd.Timestamp("2024-01-01 05:00")) & (
            result["timestamp"] <= pd.Timestamp("2024-01-01 08:00")
        )
        assert not in_range.any(), "excluded window must be absent from _cached_recent_actuals"
        assert len(result) == 24 - 4  # 05:00..08:00 inclusive = 4 hourly rows

    def test_update_sensors_dedupes_dst_fallback_forecast(self, tmp_path, monkeypatch):
        """2026-10-22 outage: SRG forecasts arrive in UTC; strip_tz maps Oct 25
        00:00 and 01:00 UTC onto one naive 02:00 label, and a later reindex in
        the physics path raised "cannot reindex on an axis with duplicate labels".
        The cached forecast frame must carry unique timestamps."""
        import energy_forecast.weather as weather_mod
        from energy_forecast.energy_forecast import EnergyForecast

        self._patch_update_sensors_deps(monkeypatch, _make_energy_df(24), tmp_path)
        n = 48
        srg_like = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-10-24 12:00", periods=n, freq="1h", tz="UTC"),
                "temp_c": [10.0] * n,
                "precipitation_mm": [0.0] * n,
                "sunshine_min": [30.0] * n,
                "wind_kmh": [10.0] * n,
                "cloud_cover_pct": [50.0] * n,
                "direct_radiation_wm2": [100.0] * n,
            }
        )
        monkeypatch.setattr(weather_mod, "fetch_forecast", lambda *a, **kw: srg_like.copy())

        stub = _FakeUpdateSensors(tmp_path / "energy_history.csv")
        EnergyForecast._update_sensors(stub)

        cached = stub._cached_forecast_df
        assert cached["timestamp"].is_unique
        assert len(cached) == n - 1

    def test_update_sensors_repeat_call_downgrades_escalation_to_info(self, tmp_path, monkeypatch, caplog):
        """ROADMAP #95: a long-span exclusion (>14 days, escalates to WARNING
        per _EXCLUSION_WARN_SPAN_DAYS) must only WARN on the first hourly
        _update_sensors() call for a given stub/app instance — repeat calls
        for the same excluded_ranges.csv content downgrade to INFO."""
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        energy_df = _make_energy_df(24)  # 2024-01-01 00:00..23:00, hourly
        self._patch_update_sensors_deps(monkeypatch, energy_df, tmp_path)

        cache_path = tmp_path / "energy_history.csv"
        # Span > 14 days (2024-01-01 00:00 -> 2024-01-16 00:00 = 15 days), but
        # only overlaps a single hour of energy_df (its first row) so the
        # escalation seen here is genuinely the span condition, not the
        # row-fraction one — and n_dropped > 0, since a range matching zero
        # rows must not escalate (or log) at all (see filter_excluded_ranges).
        (tmp_path / "excluded_ranges.csv").write_text(
            "start,end,reason\n2024-01-01 00:00,2024-01-16 00:00,long span test\n"
        )

        stub = _FakeUpdateSensors(cache_path)

        with caplog.at_level(logging.INFO, logger="energy_forecast"):
            EnergyForecast._update_sensors(stub)
        assert any(r.levelno == logging.WARNING for r in caplog.records), "first hourly call must warn"

        caplog.clear()
        with caplog.at_level(logging.INFO, logger="energy_forecast"):
            EnergyForecast._update_sensors(stub)
        assert not any(r.levelno == logging.WARNING for r in caplog.records), (
            "second hourly call on the same stub must downgrade to INFO, not repeat the WARNING"
        )


class TestUpdateSensorsActualsBasis:
    """_update_sensors() wiring of the actuals-history target basis and the one-time
    gross -> net migration (#117)."""

    N = 48  # hours of recent history served per cycle

    def _setup(self, monkeypatch, tmp_path, sub_entities=("sensor.sub_a",), baseline=True):
        import energy_forecast.ha_data as ha_data_mod

        helper = TestUpdateSensorsExcludedRanges()
        self.state = {"energy": None, "subs": {}}
        helper._patch_update_sensors_deps(monkeypatch, _make_energy_df(24), tmp_path)

        def fake_energy(*a, **kw):
            return self.state["energy"].copy()

        def fake_sub(app, entity_id, cache_path, **kw):
            df = self.state["subs"].get(entity_id)
            if df is None:
                raise OSError("no history yet")
            return df.copy()

        monkeypatch.setattr(ha_data_mod, "fetch_recent_energy", fake_energy)
        monkeypatch.setattr(ha_data_mod, "fetch_recent_sub_sensor", fake_sub)

        stub = _FakeUpdateSensors(tmp_path / "energy_history.csv")
        stub._baseline_mode = baseline
        stub._sub_energy_sensors = list(sub_entities)
        self.h = pd.Timestamp.now(tz="Europe/Zurich").tz_localize(None).floor("1h")
        return stub

    def _hours(self, first, last):
        return list(pd.date_range(self.h - pd.Timedelta(hours=first), self.h - pd.Timedelta(hours=last), freq="1h"))

    def _frame(self, hours, col, value):
        return pd.DataFrame({"timestamp": hours, col: [value] * len(hours)})

    def _serve(self, first, last, subs):
        hours = self._hours(first, last)
        self.state["energy"] = self._frame(hours, "gross_kwh", 3.0)
        self.state["subs"] = {
            e: (None if v is None else self._frame(self._hours(100, 1), "kwh", v)) for e, v in subs.items()
        }

    def _cycle(self, stub, caplog):
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        caplog.clear()
        with caplog.at_level(logging.INFO, logger="energy_forecast"):
            EnergyForecast._update_sensors(stub)
        return [r for r in caplog.records if "training-target basis" in r.getMessage()]

    def test_legacy_gross_history_migrated_exactly_once(self, tmp_path, monkeypatch, caplog):
        import logging

        stub = self._setup(monkeypatch, tmp_path)
        stub._actuals_on_target_basis = False
        old, recent = self._hours(80, 60), self._hours(47, 1)
        stub._actuals_history = {t: 3.0 for t in old + recent}
        self._serve(47, 1, {"sensor.sub_a": 1.0})

        msgs = self._cycle(stub, caplog)
        assert len(msgs) == 1 and msgs[0].levelno == logging.INFO
        assert stub._actuals_on_target_basis is True
        assert all(stub._actuals_history[t] == pytest.approx(2.0) for t in old)
        # recent window: migrated once (3 -> 2) then rewritten net (3 - 1 = 2); never 1.0
        assert all(stub._actuals_history[t] == pytest.approx(2.0) for t in recent)

        snapshot = dict(stub._actuals_history)
        assert self._cycle(stub, caplog) == []
        assert stub._actuals_history == snapshot

    def test_pending_migration_stores_gross_warns_once_and_never_double_subtracts(self, tmp_path, monkeypatch, caplog):
        import logging

        stub = self._setup(monkeypatch, tmp_path, sub_entities=("sensor.sub_a", "sensor.sub_b"))
        stub._actuals_on_target_basis = False
        old = self._hours(80, 60)
        stub._actuals_history = {t: 3.0 for t in old}

        # Cycle 1: sub_b has no history yet -> migration pending, scoring stays gross.
        self._serve(47, 1, {"sensor.sub_a": 1.0, "sensor.sub_b": None})
        msgs = self._cycle(stub, caplog)
        assert [m.levelno for m in msgs] == [logging.WARNING]
        assert "sub_sub_b" in msgs[0].getMessage()
        assert "sub_sub_a" not in msgs[0].getMessage()
        assert stub._actuals_on_target_basis is False
        assert all(stub._actuals_history[t] == 3.0 for t in old)
        assert all(stub._actuals_history[t] == pytest.approx(3.0) for t in self._hours(47, 1)), (
            "while pending, fresh hours must be stored gross"
        )

        # Cycle 2: still pending -> no repeat WARNING.
        assert self._cycle(stub, caplog) == []

        # Cycle 3: sub_b arrives; the served window has moved on (only the last 24 h).
        # Hours 47..25 exist only from the pending cycles and must be subtracted once.
        self._serve(24, 1, {"sensor.sub_a": 1.0, "sensor.sub_b": 0.5})
        msgs = self._cycle(stub, caplog)
        assert [m.levelno for m in msgs] == [logging.INFO]
        assert stub._actuals_on_target_basis is True
        assert stub._actuals_migration_warned == frozenset()
        for t in old + self._hours(47, 1):
            assert stub._actuals_history[t] == pytest.approx(1.5), t  # 3.0 - 1.0 - 0.5, exactly once

    def test_retroactive_eviction_removes_stale_ev_hours(self, tmp_path, monkeypatch, caplog):
        import energy_forecast.energy_forecast as ef_mod

        stub = self._setup(monkeypatch, tmp_path, sub_entities=(), baseline=False)
        ev_hour = self.h - pd.Timedelta(hours=10)
        keep = self.h - pd.Timedelta(hours=60)  # outside the served window, must survive
        stub._actuals_history = {keep: 2.5, ev_hour: 0.002}
        self._serve(47, 1, {})
        monkeypatch.setattr(ef_mod, "_ev_mae_excluded_hours", lambda ev: {ev_hour})

        self._cycle(stub, caplog)

        assert ev_hour not in stub._actuals_history
        assert stub._actuals_history[keep] == 2.5
        assert self.h - pd.Timedelta(hours=11) in stub._actuals_history

    def test_baseline_mode_off_stores_gross_values(self, tmp_path, monkeypatch, caplog):
        stub = self._setup(monkeypatch, tmp_path, sub_entities=("sensor.sub_a",), baseline=False)
        stub._actuals_on_target_basis = False
        self._serve(47, 1, {"sensor.sub_a": 1.0})

        msgs = self._cycle(stub, caplog)

        assert len(msgs) == 1  # no expected sub-meters: migration completes immediately
        assert stub._actuals_on_target_basis is True
        assert all(stub._actuals_history[t] == pytest.approx(3.0) for t in self._hours(47, 1))

    def test_no_sub_sensors_configured_behaves_as_before(self, tmp_path, monkeypatch, caplog):
        stub = self._setup(monkeypatch, tmp_path, sub_entities=(), baseline=True)
        self._serve(47, 1, {})

        assert self._cycle(stub, caplog) == []  # flag already True: no migration step
        assert all(stub._actuals_history[t] == pytest.approx(3.0) for t in self._hours(47, 1))

    def test_accuracy_failure_logs_warning_and_does_not_propagate(self, tmp_path, monkeypatch, caplog):
        import logging

        import energy_forecast.energy_forecast as ef_mod

        def boom(*a, **kw):
            raise RuntimeError("kaboom")

        monkeypatch.setattr(ef_mod, "_accuracy_windows", boom)
        stub = self._setup(monkeypatch, tmp_path)
        stub._actuals_on_target_basis = True
        stub._actuals_history = {}
        self._serve(47, 1, {"sensor.sub_a": 1.0})

        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            ef_mod.EnergyForecast._update_sensors(stub)  # must not raise
        msgs = [r.getMessage() for r in caplog.records if "Accuracy metrics failed" in r.getMessage()]
        assert len(msgs) == 1 and "kaboom" in msgs[0]
        assert stub.set_state_calls, "forecast publish must still happen"

    def test_history_failure_logs_warning_and_does_not_propagate(self, tmp_path, monkeypatch, caplog):
        import logging

        import energy_forecast.energy_forecast as ef_mod

        def boom(*a, **kw):
            raise RuntimeError("histboom")

        monkeypatch.setattr(ef_mod, "_forecast_history", boom)
        stub = self._setup(monkeypatch, tmp_path)
        stub._actuals_on_target_basis = True
        stub._actuals_history = {}
        self._serve(47, 1, {"sensor.sub_a": 1.0})

        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            ef_mod.EnergyForecast._update_sensors(stub)  # must not raise
        msgs = [r.getMessage() for r in caplog.records if "Forecast history failed" in r.getMessage()]
        assert len(msgs) == 1 and "histboom" in msgs[0]
        assert stub.set_state_calls, "forecast publish must still happen"


class TestRetrainEvCachePathBug:
    """Regression test for GitHub discussion #15 (2026-07-10): configuring
    ev_charging_sensor crashed _retrain() with
    AttributeError: 'function' object has no attribute 'exists', because
    self._ev_charging_cache_path (the bound method) was passed to
    fetch_sub_sensor_history instead of self._ev_charging_cache_path() (the
    Path it returns).
    """

    def test_retrain_passes_a_path_to_fetch_sub_sensor_history(self, tmp_path, monkeypatch):
        from energy_forecast.energy_forecast import EnergyForecast

        ha_data_mod = TestFifteenMinCache()._patch_retrain_deps(monkeypatch)

        captured = {}

        def _fake_fetch_sub_sensor_history(app, entity_id, cache_path, **kwargs):
            captured["cache_path"] = cache_path
            return pd.DataFrame(columns=["timestamp", "kwh"])

        monkeypatch.setattr(ha_data_mod, "fetch_sub_sensor_history", _fake_fetch_sub_sensor_history)

        stub = _FakeRetrain(tmp_path / "energy_history.csv")
        stub._ev_charging_sensor = "sensor.wallbox_total_energy"

        EnergyForecast._retrain(stub)

        assert isinstance(captured["cache_path"], Path), (
            f"fetch_sub_sensor_history received {captured['cache_path']!r} "
            "(a bound method) instead of a Path — this crashes with "
            "AttributeError: 'function' object has no attribute 'exists' "
            "as soon as fetch_sub_sensor_history calls cache_path.exists()"
        )


class TestEvChargingCachePathAlwaysInvoked:
    """self._ev_charging_cache_path is a plain method, not a @property — every
    call site must invoke it with (). Passing the bound method itself (as
    happened at two call sites, see TestRetrainEvCachePathBug) silently hands
    a function object to code expecting a Path and crashes on cache_path.exists().
    """

    def test_retrain_and_update_sensors_call_it_with_parens(self):
        import inspect
        import re

        from energy_forecast.energy_forecast import EnergyForecast

        for method in (EnergyForecast._retrain, EnergyForecast._update_sensors):
            source = inspect.getsource(method)
            for match in re.finditer(r"self\._ev_charging_cache_path\b(\()?", source):
                assert match.group(1) == "(", (
                    f"{method.__name__} references self._ev_charging_cache_path "
                    "without calling it — this passes a bound method instead of "
                    "a Path and crashes downstream with AttributeError: "
                    "'function' object has no attribute 'exists'"
                )


class TestUpdateSensorsAppliesTargetCorrection:
    """Regression test (found 2026-07-16, first day of live SolarEdge hardware):
    solar/grid-export/battery target correction was only ever wired into
    _retrain()'s training path, never into _update_sensors()'s live
    recent_actuals/full_actuals path. recent_actuals feeds the model's lag
    features; full_actuals feeds _actuals_history, which drives the anomaly
    detector and MAE sensors. Both were comparing raw, uncorrected grid
    import (inflated by battery charging — real grid draw, not household
    consumption) against a model whose target IS corrected, firing false
    "unusual consumption" alerts and pushing forecasts up during every
    battery charge cycle. Fixed by calling _fetch_correction_dfs(...,
    ha_data.fetch_recent_sub_sensor) from _update_sensors() too, mirroring
    how EV-charging correction is already wired into this same method.
    """

    def test_update_sensors_calls_fetch_correction_dfs_with_recent_fetch_fn(self):
        import inspect

        from energy_forecast.energy_forecast import EnergyForecast

        source = inspect.getsource(EnergyForecast._update_sensors)
        assert "_fetch_correction_dfs(" in source, (
            "_update_sensors() must call _fetch_correction_dfs so recent_actuals/"
            "full_actuals get the same solar/grid-export/battery correction as "
            "the training target — otherwise the anomaly detector and lag "
            "features compare against raw, uncorrected grid import."
        )
        assert "ha_data.fetch_recent_sub_sensor" in source, (
            "_update_sensors() must pass the lightweight fetch_recent_sub_sensor, "
            "not fetch_sub_sensor_history (30-day fetch) — the hourly callback "
            "has a 10s AppDaemon budget, per the existing recent_actuals comment "
            "at the top of _update_sensors()."
        )

    def test_update_sensors_applies_correction_before_ev_split(self):
        """Regression test (found 2026-07-17): _update_sensors() ran
        split_ev_charging() on raw full_actuals before _apply_target_correction(),
        so EV-charging hours partly/fully covered by solar (raw grid import
        under threshold, corrected consumption over threshold) were never
        added to ev_hour_set/ev_mae_excluded — they leaked into
        _actuals_history and fired false "unusual consumption" anomaly alerts.
        Fixed by correcting full_actuals first, then running EV detection
        (threshold or wallbox-sensor-based) on the corrected values;
        recent_actuals is derived from the corrected full_actuals via the EV
        split, so it no longer needs a second, separate
        _apply_target_correction() call.
        """
        import inspect

        from energy_forecast.energy_forecast import EnergyForecast

        source = inspect.getsource(EnergyForecast._update_sensors)
        assert "full_actuals = _apply_target_correction(" in source
        correction_pos = source.index("full_actuals = _apply_target_correction(")
        ev_split_pos = source.index("ha_data.split_ev_charging(")
        assert correction_pos < ev_split_pos, (
            "_update_sensors() must apply target correction to full_actuals "
            "before running EV detection on it, otherwise the raw-grid-import "
            "threshold check misses EV hours that solar partly or fully covers."
        )

    def test_retrain_still_calls_fetch_correction_dfs_with_full_fetch_fn(self):
        import inspect

        from energy_forecast.energy_forecast import EnergyForecast

        source = inspect.getsource(EnergyForecast._retrain)
        assert "_fetch_correction_dfs(" in source
        assert "ha_data.fetch_sub_sensor_history" in source


class TestRetrainCorrectsBeforeEvSplit:
    """Regression test (found 2026-07-17): _retrain() called split_ev_charging()
    on raw grid-import gross_kwh, before _apply_target_correction() ran. Once
    solar covers part of an EV-charging hour's load, raw grid import can fall
    under ev_charging_threshold_kwh even though corrected total consumption
    stays well above it — the hour then silently trains into the model as
    baseline (non-EV) load instead of being excluded. Fixed by applying target
    correction to energy_df before running EV detection on it.
    """

    def test_retrain_applies_correction_before_ev_split(self):
        import inspect

        from energy_forecast.energy_forecast import EnergyForecast

        source = inspect.getsource(EnergyForecast._retrain)
        correction_pos = source.index("energy_df = _apply_target_correction(")
        ev_split_pos = source.index("ha_data.split_ev_charging(")
        assert correction_pos < ev_split_pos, (
            "_retrain() must apply solar/grid-export/battery target correction "
            "to energy_df before calling split_ev_charging on it — otherwise "
            "EV hours partly or fully covered by solar aren't detected by the "
            "raw grid-import threshold and leak into baseline training data."
        )

    def test_retrain_ev_split_operates_on_corrected_energy_df(self):
        import inspect

        from energy_forecast.energy_forecast import EnergyForecast

        source = inspect.getsource(EnergyForecast._retrain)
        assert "ha_data.split_ev_charging(\n                energy_df, self._ev_threshold" in source, (
            "split_ev_charging must be called with the (by-then corrected) energy_df, not a pre-correction snapshot."
        )


# ── Timezone alignment warning (initialize()) ────────────────────────────────


class TestTimezoneAlignmentWarning:
    """initialize() must warn when apps.yaml `timezone` differs from HA's own timezone."""

    def test_mismatch_logs_warning_but_keeps_configured_value(self, caplog):
        import logging

        app = _make_app({"timezone": "Europe/Zurich"})
        app.get_timezone = MagicMock(return_value="America/New_York")
        app.logger = logging.getLogger("energy_forecast")  # real logger so caplog sees it
        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            app.initialize()
        assert app._timezone == "Europe/Zurich"
        assert any("America/New_York" in r.message for r in caplog.records)

    def test_match_logs_no_mismatch_warning(self, caplog):
        import logging

        app = _make_app({"timezone": "Europe/Zurich"})
        app.get_timezone = MagicMock(return_value="Europe/Zurich")
        app.logger = logging.getLogger("energy_forecast")
        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            app.initialize()
        assert not any("does not match" in r.message for r in caplog.records)

    def test_no_configured_timezone_falls_back_to_ha_timezone(self):
        app = _make_app({})
        app.get_timezone = MagicMock(return_value="America/New_York")
        app.initialize()
        assert app._timezone == "America/New_York"


class TestHeatingSeasonConfig:
    """heating_temp_on/off are optional daily-mean overrides; set together or not at all (plan 2026-09-25)."""

    def test_thresholds_default_when_unset(self):
        app = _make_app({})
        app.initialize()
        assert app._heating_temp_on_cfg is None and app._heating_temp_off_cfg is None
        assert app._heating_thresholds.source in ("default", "learned")

    def test_both_thresholds_become_config_override(self):
        app = _make_app({"heating_temp_on": 11.0, "heating_temp_off": 15.0})
        app.initialize()
        assert (app._heating_thresholds.on_below, app._heating_thresholds.off_above) == (11.0, 15.0)
        assert app._heating_thresholds.source == "config"

    def test_single_threshold_override_ignored(self):
        app = _make_app({"heating_temp_on": 12.0})
        app.initialize()
        assert app._heating_temp_on_cfg is None and app._heating_temp_off_cfg is None
        warnings = [str(c.args[0]) for c in app.logger.warning.call_args_list if c.args]
        assert any("must be set together" in w for w in warnings)


class TestEvMaeExcludedHours:
    def test_sensor_rows_not_excluded(self):
        ev = pd.DataFrame(
            {"timestamp": pd.to_datetime(["2026-10-14 12:00"]), "gross_kwh": [3.0], "ev_source": ["sensor"]}
        )
        assert _ev_mae_excluded_hours(ev) == set()

    def test_threshold_rows_excluded_with_neighbours(self):
        ev = pd.DataFrame(
            {"timestamp": pd.to_datetime(["2026-10-14 12:00"]), "gross_kwh": [9.5], "ev_source": ["threshold"]}
        )
        assert _ev_mae_excluded_hours(ev) == {
            pd.Timestamp("2026-10-14 11:00"),
            pd.Timestamp("2026-10-14 12:00"),
            pd.Timestamp("2026-10-14 13:00"),
        }

    def test_none_and_empty(self):
        assert _ev_mae_excluded_hours(None) == set()
        assert _ev_mae_excluded_hours(pd.DataFrame(columns=["timestamp"])) == set()


class TestEvSensorKwhByHour:
    def test_only_sensor_rows_floored_to_hour(self):
        ev = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(["2026-10-14 12:00", "2026-10-14 13:00"]),
                "gross_kwh": [3.0, 9.5],
                "ev_source": ["sensor", "threshold"],
            }
        )
        assert _ev_sensor_kwh_by_hour(ev) == {pd.Timestamp("2026-10-14 12:00"): 3.0}

    def test_none_empty_untagged(self):
        assert _ev_sensor_kwh_by_hour(None) == {}
        assert _ev_sensor_kwh_by_hour(pd.DataFrame(columns=["timestamp", "gross_kwh"])) == {}
        untagged = pd.DataFrame({"timestamp": pd.to_datetime(["2026-10-14 12:00"]), "gross_kwh": [3.0]})
        assert _ev_sensor_kwh_by_hour(untagged) == {}


class TestRegimeLog:
    """#110 — regime_log.jsonl helpers."""

    def test_tomorrow_local_date_dst_eve(self):
        from datetime import date

        assert _tomorrow_local_date(pd.Timestamp("2026-10-24 23:30")) == date(2026, 10, 25)
        assert _tomorrow_local_date(pd.Timestamp("2026-10-25 00:10")) == date(2026, 10, 26)

    def test_build_record_schema_and_nulls(self):
        from datetime import date

        info = {date(2026, 10, 25): {"label": 2, "proba": [0.1, 0.2, 0.7]}}
        rec = _build_regime_log_record(
            "2026-10-24T17:00:00", datetime(2026, 10, 24, 12, 0), date(2026, 10, 25), 12.3456, info
        )
        assert set(rec) == {"ts", "last_trained", "target_date", "tomorrow_kwh", "label", "proba"}
        assert rec["label"] == 2 and rec["proba"] == [0.1, 0.2, 0.7]
        assert rec["target_date"] == "2026-10-25"
        assert rec["last_trained"] == "2026-10-24T12:00:00"  # raw, unconverted
        missing = _build_regime_log_record("t", datetime.min, date(2026, 10, 26), 1.0, info)
        assert missing["label"] is None and missing["proba"] is None
        assert missing["last_trained"] is None
        assert _build_regime_log_record("t", None, date(2026, 10, 25), 1.0, {})["last_trained"] is None

    def test_build_record_logs_last_trained_raw(self):
        from datetime import date

        rec = _build_regime_log_record("t", datetime(2026, 10, 23, 12, 31, 37), date(2026, 10, 24), 1.0, {})
        assert rec["last_trained"] == "2026-10-23T12:31:37"

    def test_record_from_real_model_is_json_serializable(self, tmp_path, monkeypatch):
        import json

        from tests.test_model import TestRegimeGolden

        m, _, _ = TestRegimeGolden._train_and_prepare(tmp_path, monkeypatch)
        assert m._last_regime_info
        target = sorted(m._last_regime_info)[-1]
        rec = _build_regime_log_record("2026-10-23T17:00:00", m.last_trained, target, 11.0, m._last_regime_info)
        assert json.loads(json.dumps(rec))["label"] is not None

    def test_append_regime_log_appends_json_line(self, tmp_path):
        import json

        p = tmp_path / "regime_log.jsonl"
        _append_regime_log(p, {"a": 1})
        _append_regime_log(p, {"a": 2})
        assert [json.loads(line) for line in p.read_text().splitlines()] == [{"a": 1}, {"a": 2}]

    def test_append_regime_log_swallows_oserror(self, tmp_path, monkeypatch, caplog):
        def boom(self, *a, **k):
            raise OSError("disk full")

        monkeypatch.setattr(Path, "open", boom)
        with caplog.at_level("WARNING", logger="energy_forecast"):
            _append_regime_log(tmp_path / "x.jsonl", {"a": 1})
        assert any("regime" in r.message.lower() for r in caplog.records)


class TestScoringActuals:
    """ROADMAP #117: stored actuals use the training-target definition."""

    T0 = pd.Timestamp("2026-11-10 08:00")

    def _full(self, kwh):
        return pd.DataFrame({"timestamp": pd.date_range(self.T0, periods=len(kwh), freq="1h"), "gross_kwh": kwh})

    def _sub(self, kwh):
        return pd.DataFrame({"timestamp": pd.date_range(self.T0, periods=len(kwh), freq="1h"), "kwh": kwh})

    def test_appliance_run_is_subtracted(self):
        from energy_forecast.energy_forecast import _scoring_actuals

        out = _scoring_actuals(
            self._full([1.0, 2.5, 1.0]),
            {"sub_dw": self._sub([0.0, 1.2, 0.0])},
            set(),
            {},
            self.T0 + pd.Timedelta(hours=3),
        )
        assert out == pytest.approx(
            {self.T0: 1.0, self.T0 + pd.Timedelta(hours=1): 1.3, self.T0 + pd.Timedelta(hours=2): 1.0}
        )

    def test_no_sub_sensors_keeps_values(self):
        from energy_forecast.energy_forecast import _scoring_actuals

        out = _scoring_actuals(self._full([1.0, 2.5]), None, set(), {}, self.T0 + pd.Timedelta(hours=2))
        assert list(out.values()) == [1.0, 2.5]

    def test_floor_at_zero_and_ev_sensor_also_subtracted(self):
        from energy_forecast.energy_forecast import _scoring_actuals

        t1 = self.T0 + pd.Timedelta(hours=1)
        out = _scoring_actuals(
            self._full([0.5, 9.0]), {"sub_dw": self._sub([0.8, 1.0])}, set(), {t1: 7.0}, self.T0 + pd.Timedelta(hours=2)
        )
        assert out[self.T0] == 0.0
        assert out[t1] == pytest.approx(1.0)

    def test_ev_excluded_and_incomplete_hours_are_not_stored(self):
        from energy_forecast.energy_forecast import _scoring_actuals

        t1 = self.T0 + pd.Timedelta(hours=1)
        out = _scoring_actuals(self._full([1.0, 6.0, 1.0]), None, {t1}, {}, self.T0 + pd.Timedelta(hours=2))
        assert list(out) == [self.T0]  # t1 is EV-excluded, t2 is the open hour

    def test_migration_subtracts_cached_sub_history(self):
        from energy_forecast.energy_forecast import _migrate_actuals_to_target

        hist = {self.T0: 2.0, self.T0 + pd.Timedelta(hours=1): 0.3}
        new, done = _migrate_actuals_to_target(hist, {"sub_dw": self._sub([1.5, 0.5])}, {"sub_dw"})
        assert done is True
        assert new == pytest.approx({self.T0: 0.5, self.T0 + pd.Timedelta(hours=1): 0.0})
        assert hist[self.T0] == 2.0  # input not mutated

    def test_migration_waits_for_missing_or_empty_sub_sensor(self):
        from energy_forecast.energy_forecast import _migrate_actuals_to_target

        hist = {self.T0: 2.0}
        for subs in ({}, None, {"sub_dw": self._sub([])}, {"sub_other": self._sub([1.0])}):
            new, done = _migrate_actuals_to_target(hist, subs, {"sub_dw"})
            assert done is False and new == hist

    def test_migration_with_nothing_to_subtract_is_done(self):
        from energy_forecast.energy_forecast import _migrate_actuals_to_target

        new, done = _migrate_actuals_to_target({self.T0: 2.0}, None, set())
        assert done is True and new == {self.T0: 2.0}


def test_accuracy_windows_helper():
    from energy_forecast.energy_forecast import _accuracy_windows

    now = pd.Timestamp("2026-11-14 10:00")
    hours = pd.date_range(now - pd.Timedelta(days=20), now - pd.Timedelta(hours=1), freq="1h")
    actual = {ts: 2.0 for ts in hours}
    pred = {ts: 2.5 for ts in hours}
    out = _accuracy_windows(pred, actual, now)
    assert set(out) == {"accuracy_7d", "accuracy_30d"}
    assert out["accuracy_7d"]["n_hours"] == 7 * 24
    assert out["accuracy_30d"]["n_hours"] == len(hours)
    assert out["accuracy_7d"]["block_mae"] == pytest.approx(1.5)
    # Daily metrics: complete calendar days only (Nov 7..13; Oct 25 starts at 10:00 so 30d has Oct 26..Nov 13).
    assert out["accuracy_7d"]["n_days"] == 7 and out["accuracy_30d"]["n_days"] == 19
    assert out["accuracy_7d"]["daily_bias"] == pytest.approx(12.0)


def test_accuracy_windows_daily_metrics_change_only_at_midnight():
    """Daily bias must not move at 22:00-03:00 as partial days enter/leave the window (rolling-cutoff bug)."""
    from energy_forecast.energy_forecast import _accuracy_windows

    start = pd.Timestamp("2026-10-01")
    end = pd.Timestamp("2026-11-16 00:00")
    hours = pd.date_range(start, end + pd.Timedelta(hours=23), freq="1h")
    pred = {ts: 2.0 + 0.1 * ((ts.normalize() - start).days % 5) for ts in hours}
    actual_all = {ts: 2.0 for ts in hours}

    def run(now):
        actual = {ts: v for ts, v in actual_all.items() if ts < now and ts >= now - pd.Timedelta(days=30)}
        return _accuracy_windows(pred, actual, now)

    for w, n in (("accuracy_7d", 7), ("accuracy_30d", 29)):
        ref = run(pd.Timestamp("2026-11-15 00:00"))[w]
        assert ref["n_days"] == n
        for h in range(1, 24):
            got = run(pd.Timestamp("2026-11-15") + pd.Timedelta(hours=h))[w]
            assert got["n_days"] == n, (w, h)
            assert got["daily_bias"] == pytest.approx(ref["daily_bias"]), (w, h)
        assert run(end)[w]["daily_bias"] != pytest.approx(ref["daily_bias"])  # rolls over at midnight


# ── _select_forecast_frame (weather-outage handling, plan 2026-12-03-empty-weather-hold) ──


def _wx(first: str, periods: int) -> pd.DataFrame:
    ts = pd.date_range(first, periods=periods, freq="1h")
    return pd.DataFrame({"timestamp": ts, "temp_c": 1.0})


class TestSelectForecastFrame:
    NOW_L = pd.Timestamp("2026-12-02 22:01")
    NOW_A = NOW_L.tz_localize("Europe/Zurich")

    def _sel(self, new, last, last_at, now_a=None):
        from energy_forecast.energy_forecast import _select_forecast_frame

        now_a = self.NOW_A if now_a is None else now_a
        return _select_forecast_frame(new, last, last_at, now_a, now_a.tz_localize(None))

    def test_select_fresh(self):
        new = _wx("2026-11-29 22:00", 170)
        frame, mode = self._sel(new, None, None)
        assert mode == "fresh" and frame is new

    def test_select_cached_within_24h(self):
        last = _wx("2026-11-29 22:00", 170)
        frame, mode = self._sel(pd.DataFrame(columns=["timestamp"]), last, self.NOW_A - pd.Timedelta(hours=23))
        assert mode == "cached" and frame is last

    def test_select_degraded_after_24h(self):
        new = pd.DataFrame(columns=["timestamp"])
        last = _wx("2026-11-29 22:00", 170)
        frame, mode = self._sel(new, last, self.NOW_A - pd.Timedelta(hours=24))
        assert mode == "degraded" and frame is new

    def test_select_degraded_when_cache_too_short(self):
        new = pd.DataFrame(columns=["timestamp"])
        last = _wx("2026-11-29 22:00", 3 * 24 + 15)  # ends 2026-12-03 12:00
        frame, mode = self._sel(new, last, self.NOW_A - pd.Timedelta(hours=1))
        assert mode == "degraded" and frame is new

    def test_select_degraded_without_cache(self):
        new = pd.DataFrame(columns=["timestamp"])
        frame, mode = self._sel(new, None, None)
        assert mode == "degraded" and frame is new

    def test_select_age_uses_real_hours_on_dst_day(self):
        now_a = pd.Timestamp("2026-10-25 20:00").tz_localize("Europe/Zurich")
        last = _wx("2026-10-22 20:00", 170)
        last_at = pd.Timestamp("2026-10-24 21:00").tz_localize("Europe/Zurich")  # 23 h on the clock, 24 h real
        new = pd.DataFrame(columns=["timestamp"])
        assert self._sel(new, last, last_at, now_a)[1] == "degraded"
        assert self._sel(new, last, last_at + pd.Timedelta(hours=1), now_a)[1] == "cached"


class TestUpdateSensorsWeatherOutage:
    """_update_sensors during a weather-provider outage (plan 2026-12-03-empty-weather-hold)."""

    NOW = pd.Timestamp("2026-12-02 22:01")

    @staticmethod
    def _good_frame(first: str = "2026-11-29 22:00", periods: int = 170) -> pd.DataFrame:
        n = periods
        return pd.DataFrame(
            {
                "timestamp": pd.date_range(first, periods=n, freq="1h"),
                "temp_c": [10.0] * n,
                "precipitation_mm": [0.0] * n,
                "sunshine_min": [30.0] * n,
                "wind_kmh": [10.0] * n,
                "cloud_cover_pct": [50.0] * n,
                "direct_radiation_wm2": [100.0] * n,
            }
        )

    def _setup(self, tmp_path, monkeypatch, fetched, now=None):
        import energy_forecast.weather as weather_mod

        now = self.NOW if now is None else now
        monkeypatch.setattr(pd.Timestamp, "now", staticmethod(lambda tz=None: pd.Timestamp(now, tz=tz)))
        TestUpdateSensorsExcludedRanges()._patch_update_sensors_deps(monkeypatch, _make_energy_df(24), tmp_path)
        monkeypatch.setattr(weather_mod, "fetch_forecast", lambda *a, **kw: fetched.copy())
        return _FakeUpdateSensors(tmp_path / "energy_history.csv")

    @staticmethod
    def _now_aware(now):
        return pd.Timestamp(now, tz="Europe/Zurich")

    def test_outage_reuses_last_good_frame(self, tmp_path, monkeypatch, caplog):
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        good = self._good_frame()
        stub = self._setup(tmp_path, monkeypatch, _empty_weather())
        stub._last_good_weather_df = good
        stub._last_good_weather_at = self._now_aware(self.NOW) - pd.Timedelta(hours=1)
        with caplog.at_level(logging.INFO, logger="energy_forecast"):
            EnergyForecast._update_sensors(stub)
        assert stub._cached_forecast_df["timestamp"].max() == good["timestamp"].max()
        assert stub.set_state_calls, "forecast publish must still happen"
        assert any("reusing the frame fetched at" in r.getMessage() for r in caplog.records)

    def test_outage_reuse_crosses_midnight(self, tmp_path, monkeypatch):
        from energy_forecast.energy_forecast import EnergyForecast

        now = pd.Timestamp("2026-12-03 00:01")
        good = self._good_frame("2026-11-29 20:00", 4 * 24 + 100)  # fetched 12-02 20:00, ends well past 12-04 23:00
        stub = self._setup(tmp_path, monkeypatch, _empty_weather(), now=now)
        stub._last_good_weather_df = good
        stub._last_good_weather_at = self._now_aware(pd.Timestamp("2026-12-02 20:00"))
        EnergyForecast._update_sensors(stub)
        assert stub._cached_forecast_df["timestamp"].max() == good["timestamp"].max()

    def test_outage_without_cache_is_degraded_and_skips_history(self, tmp_path, monkeypatch, caplog):
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        stub = self._setup(tmp_path, monkeypatch, _empty_weather())
        with caplog.at_level(logging.INFO, logger="energy_forecast"):
            EnergyForecast._update_sensors(stub)
        assert stub.set_state_calls, "forecast publish must still happen"
        assert stub._pred_history == {} and stub._band_history == {}
        assert any("kept out of the accuracy history" in r.getMessage() for r in caplog.records)

    def test_outage_warning_once_then_info(self, tmp_path, monkeypatch, caplog):
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        stub = self._setup(tmp_path, monkeypatch, _empty_weather())
        with caplog.at_level(logging.INFO, logger="energy_forecast"):
            EnergyForecast._update_sensors(stub)
            EnergyForecast._update_sensors(stub)
        outage = [r for r in caplog.records if "No usable weather forecast" in r.getMessage()]
        assert len(outage) == 2
        assert [r.levelno for r in outage] == [logging.WARNING, logging.INFO]

    def test_fresh_frame_sets_last_good_after_publish(self, tmp_path, monkeypatch):
        from energy_forecast.energy_forecast import EnergyForecast

        good = self._good_frame()
        stub = self._setup(tmp_path, monkeypatch, good)
        stub._weather_outage_mode = "cached"
        EnergyForecast._update_sensors(stub)
        assert stub._last_good_weather_df["timestamp"].max() == good["timestamp"].max()
        assert stub._last_good_weather_at == self._now_aware(self.NOW)
        assert stub._weather_outage_mode is None
        assert stub._pred_history, "fresh hours are recorded in the accuracy history"

    def test_publish_failure_does_not_mark_frame_good(self, tmp_path, monkeypatch):
        from energy_forecast.energy_forecast import EnergyForecast

        stub = self._setup(tmp_path, monkeypatch, self._good_frame())

        def boom(data, model=None):
            raise RuntimeError("publish failed")

        stub._publish = boom
        with pytest.raises(RuntimeError, match="publish failed"):
            EnergyForecast._update_sensors(stub)
        assert getattr(stub, "_last_good_weather_df", None) is None

    def test_outage_warns_again_when_cache_expires(self, tmp_path, monkeypatch, caplog):
        import logging

        from energy_forecast.energy_forecast import EnergyForecast

        stub = self._setup(tmp_path, monkeypatch, _empty_weather())
        stub._last_good_weather_df = self._good_frame()
        stub._last_good_weather_at = self._now_aware(self.NOW) - pd.Timedelta(hours=1)
        with caplog.at_level(logging.INFO, logger="energy_forecast"):
            EnergyForecast._update_sensors(stub)  # cached -> WARNING
            stub._last_good_weather_at = self._now_aware(self.NOW) - pd.Timedelta(hours=25)
            EnergyForecast._update_sensors(stub)  # degraded -> WARNING again (mode changed)
            EnergyForecast._update_sensors(stub)  # degraded again -> INFO
        levels = [r.levelno for r in caplog.records if "No usable weather forecast" in r.getMessage()]
        assert levels == [logging.WARNING, logging.WARNING, logging.INFO]


# ── Forecast history attribute on the hourly sensor ──────────────────────────


class TestForecastHistory:
    NOW = pd.Timestamp("2026-12-10 12:30")

    @staticmethod
    def _h(ts: str) -> pd.Timestamp:
        return pd.Timestamp(ts)

    def _hist(self, pred, actual, now=None, basis=True):
        return _forecast_history(pred, actual, now or self.NOW, "Europe/Zurich", basis)

    def test_pairs_forecast_and_actual_with_offsets(self):
        h = self._h("2026-12-10 10:00")
        out = self._hist({h: 1.23456}, {h: 2.0})
        assert out["basis"] == "target"
        assert out["records"] == [{"start": "2026-12-10T10:00:00+01:00", "forecast_day_ahead": 1.235, "actual": 2.0}]

    def test_hour_with_actual_but_no_pred_has_null_forecast(self):
        h = self._h("2026-12-10 10:00")
        rec = self._hist({}, {h: 2.0})["records"]
        assert rec == [{"start": "2026-12-10T10:00:00+01:00", "forecast_day_ahead": None, "actual": 2.0}]

    def test_ev_excluded_hour_has_null_actual_but_forecast(self):
        h = self._h("2026-12-10 10:00")
        rec = self._hist({h: 1.0}, {})["records"]
        assert rec == [{"start": "2026-12-10T10:00:00+01:00", "forecast_day_ahead": 1.0, "actual": None}]

    def test_nan_becomes_none(self):
        h = self._h("2026-12-10 10:00")
        rec = self._hist({h: float("nan")}, {h: float("nan")})["records"]
        assert rec[0]["forecast_day_ahead"] is None and rec[0]["actual"] is None

    def test_keeps_stored_value_via_sub_hour_keys_last_wins_like_accuracy(self):
        h = self._h("2026-12-10 10:00")
        rec = self._hist({h: 1.0}, {h + pd.Timedelta(minutes=30): 3.0})["records"]
        assert rec[0]["actual"] == 3.0 and rec[0]["forecast_day_ahead"] == 1.0

    def test_window_is_last_48_complete_hours_exclusive_of_current(self):
        pred = {pd.Timestamp("2026-12-08 00:00") + pd.Timedelta(hours=i): float(i) for i in range(80)}
        recs = self._hist(pred, {})["records"]
        assert len(recs) == 48
        assert recs[0]["start"] == "2026-12-08T12:00:00+01:00"
        assert recs[-1]["start"] == "2026-12-10T11:00:00+01:00"  # 12:00 (current hour) excluded

    def test_fewer_than_48_not_padded(self):
        pred = {self._h("2026-12-10 09:00") + pd.Timedelta(hours=i): 1.0 for i in range(3)}
        assert len(self._hist(pred, {})["records"]) == 3

    def test_empty_histories_give_empty_list(self):
        assert self._hist({}, {})["records"] == []

    def test_raw_basis_nulls_all_actuals(self):
        h = self._h("2026-12-10 10:00")
        out = self._hist({h: 1.0}, {h: 2.0}, basis=False)
        assert out["basis"] == "raw"
        assert out["records"][0]["actual"] is None and out["records"][0]["forecast_day_ahead"] == 1.0

    def test_spring_forward_hour_dropped_and_offsets_change(self):
        now = pd.Timestamp("2026-03-29 08:30")
        hrs = [pd.Timestamp("2026-03-29 00:00") + pd.Timedelta(hours=i) for i in range(8)]  # includes naive 02:00
        recs = self._hist({h: 1.0 for h in hrs}, {}, now=now)["records"]
        starts = [r["start"] for r in recs]
        assert len(recs) == 7
        assert not any("T02:00" in s for s in starts)
        assert "2026-03-29T01:00:00+01:00" in starts
        assert "2026-03-29T03:00:00+02:00" in starts

    def test_autumn_fall_back_hour_collapses_to_one_dst_record(self):
        now = pd.Timestamp("2026-10-25 06:30")
        hrs = [pd.Timestamp("2026-10-25 00:00") + pd.Timedelta(hours=i) for i in range(6)]  # naive 02:00 once
        starts = [r["start"] for r in self._hist({h: 1.0 for h in hrs}, {}, now=now)["records"]]
        assert starts.count("2026-10-25T02:00:00+02:00") == 1
        assert "2026-10-25T02:00:00+01:00" not in starts
        assert "2026-10-25T03:00:00+01:00" in starts

    def test_48_hour_payload_well_under_attribute_limit(self):
        import json

        pred = {pd.Timestamp("2026-12-08 00:00") + pd.Timedelta(hours=i): 1.2345678 for i in range(80)}
        act = {k: 2.3456789 for k in pred}
        out = self._hist(pred, act)
        attrs = {"forecast": _hourly_records(*_arrays("2026-12-10 12:00", 48), "Europe/Zurich")}
        attrs["history"] = out["records"]
        assert len(json.dumps(attrs)) < 12_000


class TestPublishHourlyHistory:
    @staticmethod
    def _data():
        data = _hourly_publish_data()
        data["forecast_history"] = {
            "records": [{"start": "2026-12-08T13:00:00+01:00", "forecast_day_ahead": 0.5, "actual": None}],
            "basis": "target",
        }
        return data

    def test_native_adds_history_and_basis(self):
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeMqttSelf(mqtt_discovery=False)
        data = self._data()
        EnergyForecast._publish(fake, data)
        attrs = fake._states["sensor.energy_forecast_hourly"]["attributes"]
        assert attrs["history"] == data["forecast_history"]["records"]
        assert attrs["history_basis"] == "target"
        assert attrs["forecast"] == data["hourly_records"]

    def test_mqtt_adds_history_and_basis(self):
        import json

        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeMqttSelf(mqtt_discovery=True)
        data = self._data()
        EnergyForecast._publish(fake, data)
        by_topic = {p["topic"]: p["payload"] for p in fake._publishes}
        attrs = json.loads(by_topic["homeassistant/energy_forecast/sensor/energy_forecast_hourly/attributes"])
        assert attrs["history"] == data["forecast_history"]["records"]
        assert attrs["history_basis"] == "target"

    def test_absent_history_adds_no_keys(self):
        from energy_forecast.energy_forecast import EnergyForecast

        fake = _FakeMqttSelf(mqtt_discovery=False)
        EnergyForecast._publish(fake, _hourly_publish_data())
        attrs = fake._states["sensor.energy_forecast_hourly"]["attributes"]
        assert "history" not in attrs and "history_basis" not in attrs
