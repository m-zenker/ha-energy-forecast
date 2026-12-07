import numpy as np
import pandas as pd
import pytest
from energy_forecast.const import INTERVAL_CAL_Q_WARN
from energy_forecast.interval_calibration import (
    calibrated_band,
    fit_block_calibration,
    rss_band,
)


def _hist(days, y, p50, lo, hi, start="2026-11-01"):
    """Hourly dicts for `days` days; y/p50/lo/hi are constants or callables(ts)."""

    def val(v, ts):
        return v(ts) if callable(v) else v

    pred, bands, act = {}, {}, {}
    for ts in pd.date_range(start, periods=days * 24, freq="h"):
        pred[ts] = val(p50, ts)
        bands[ts] = (val(lo, ts), val(hi, ts))
        act[ts] = val(y, ts)
    return pred, bands, act


def _now(start="2026-11-01", days=12):
    return pd.Timestamp(start) + pd.Timedelta(days=days)


def test_returns_none_below_min_days():
    pred, bands, act = _hist(9, 1.0, 1.0, 0.5, 1.5)
    assert fit_block_calibration(pred, bands, act, _now(days=10)) is None


def test_pool_quantile_matches_numpy():
    day = lambda ts: (ts.normalize() - pd.Timestamp("2026-11-01")).days  # noqa: E731
    pred, bands, act = _hist(12, lambda ts: 1.0 if day(ts) % 2 == 0 else 2.0, 1.5, 1.0, 2.0)
    cal = fit_block_calibration(pred, bands, act, _now())
    expected = np.array([-1.0 if d % 2 == 0 else 1.0 for d in range(12) for _ in range(8)])
    assert cal.q_up_pool == pytest.approx(np.quantile(expected, 0.9))
    assert cal.n_days == 12
    assert cal.n_blocks == 96


def test_slot_shrink():
    # hourly p50 1.0, hi 2.0 -> block p50 3, up 3 (floor never binds); slot 18: y = p50 + 2*up
    y = lambda ts: 1.0 + 2.0 * 1.0 if ts.hour // 3 * 3 == 18 else 1.0  # noqa: E731
    pred, bands, act = _hist(12, y, 1.0, 0.0, 2.0)
    cal = fit_block_calibration(pred, bands, act, _now())
    assert cal.q_up[18] == pytest.approx(0.5 * 2.0 + 0.5 * cal.q_up_pool)
    assert cal.q_up[0] == pytest.approx(0.5 * 0.0 + 0.5 * cal.q_up_pool)
    assert sorted(cal.q_up) == list(range(0, 24, 3))
    assert sorted(cal.q_dn) == list(range(0, 24, 3))


def test_sparse_slot_falls_back_to_pool():
    pred, bands, act = _hist(12, lambda ts: 1.0 + 0.1 * (ts.hour % 5), 1.0, 0.5, 1.5)
    cal = fit_block_calibration(pred, bands, act, _now(), min_slot_samples=1000)
    assert all(v == cal.q_up_pool for v in cal.q_up.values())
    assert all(v == cal.q_dn_pool for v in cal.q_dn.values())


def test_incomplete_block_skipped():
    pred, bands, act = _hist(12, 1.0, 1.0, 0.5, 1.5)
    full = fit_block_calibration(pred, bands, act, _now())
    del act[pd.Timestamp("2026-11-05 10:00")]
    cal = fit_block_calibration(pred, bands, act, _now())
    assert cal.n_blocks == full.n_blocks - 1


def test_window_excludes_old_and_unfinished_blocks():
    now = pd.Timestamp("2026-12-10 10:30")
    pred, bands, act = _hist(60, 1.0, 1.0, 0.5, 1.5, start="2026-11-01")
    cal = fit_block_calibration(pred, bands, act, now)
    # window (now_h - 28d, now_h] = (2026-11-12 10:00, 2026-12-10 10:00]
    # blocks end at 13,16,...: first block ending > 11-12 10:00 is [09:00,12:00) on 11-12 -> ends 12:00
    # last block ending <= 12-10 10:00 is [06:00,09:00) -> ends 09:00
    # full days 11-13..12-09 = 27 days * 8 = 216, plus 11-12 blocks starting 09:00.. (09,12,15,18,21 = 5)
    # plus 12-10 blocks starting 00,03,06 = 3
    assert cal.n_blocks == 216 + 5 + 3


def test_zero_half_width_no_inf():
    pred, bands, act = _hist(12, 1.0, 1.0, 1.0, 1.0)
    cal = fit_block_calibration(pred, bands, act, _now())
    vals = [cal.q_up_pool, cal.q_dn_pool, *cal.q_up.values(), *cal.q_dn.values()]
    assert all(np.isfinite(v) for v in vals)


def test_degenerate_history_does_not_explode():
    n = {"i": 0}
    flags = {}

    def is_bad(ts):
        key = (ts.normalize(), ts.hour // 3)
        if key not in flags:
            flags[key] = n["i"] % 7 == 0
            n["i"] += 1
        return flags[key]

    # hourly p50 2.0 (block 6.0, floor 0.3); normal blocks: up = 3.0, y = p50 +/- 0.5*up
    hi = lambda ts: 2.0 if is_bad(ts) else 3.0  # noqa: E731
    y = lambda ts: 2.0 + 1.0 / 3 if is_bad(ts) else 2.0 + (0.5 if ts.hour % 2 else -0.5)  # noqa: E731
    pred, bands, act = _hist(12, y, 2.0, 1.0, hi)
    cal = fit_block_calibration(pred, bands, act, _now())
    assert cal.q_up_pool < INTERVAL_CAL_Q_WARN
    assert all(v < INTERVAL_CAL_Q_WARN for v in cal.q_up.values())


@pytest.mark.parametrize(
    "p50,lo,hi,q_up,q_dn",
    [(2, 1, 3, 0.5, 0.5), (2, 3, 1, 0.5, 0.5), (2, 2, 2, 1, 1), (0.1, 0, 1, -0.5, 5)],
)
def test_calibrated_band_contains_p50(p50, lo, hi, q_up, q_dn):
    lo_c, hi_c = calibrated_band(p50, lo, hi, q_up, q_dn)
    assert 0 <= lo_c <= p50 <= hi_c


def test_calibrated_band_values():
    assert calibrated_band(4.5, 3.0, 6.0, 0.5, 0.8) == (pytest.approx(3.3), pytest.approx(5.25))


def test_calibrated_band_floor():
    lo, hi = calibrated_band(4.0, 3.0, 4.0, 2.0, 0.0)
    assert hi == pytest.approx(4.0 + 2.0 * 0.2)
    assert lo == 4.0


def test_rss_band():
    lo, hi = rss_band([(2, 1, 4), (3, 1, 5)])
    assert lo == pytest.approx(5 - np.sqrt(5))
    assert hi == pytest.approx(5 + np.sqrt(8))
    assert rss_band([]) == (0.0, 0.0)
