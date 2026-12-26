"""Empirical calibration of P10/P90 bands at 3-hour block level (#121).

Pure numpy/pandas. Scores each finished clock-aligned 3 h block by how far the
actual landed outside the shipped band, in units of the band half-width, and
turns the 90th percentile of those scores into per-slot scale factors.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

try:
    import numpy as np
    import pandas as pd
except ImportError:  # the app reports it in the setup status
    np = pd = None

from .const import (
    INTERVAL_CAL_LEVEL,
    INTERVAL_CAL_MIN_DAYS,
    INTERVAL_CAL_MIN_HALF_WIDTH,
    INTERVAL_CAL_MIN_HALF_WIDTH_FRAC,
    INTERVAL_CAL_MIN_SLOT_SAMPLES,
    INTERVAL_CAL_SHRINK,
    INTERVAL_CAL_WINDOW_DAYS,
)

_BLOCK_H = 3
_BLOCK_STARTS = tuple(range(0, 24, _BLOCK_H))


@dataclass(frozen=True)
class BlockCalibration:
    q_up: dict[int, float]
    q_dn: dict[int, float]
    q_up_pool: float
    q_dn_pool: float
    n_days: int
    n_blocks: int


def _half_widths(p50: float, lo: float, hi: float) -> tuple[float, float]:
    floor = max(INTERVAL_CAL_MIN_HALF_WIDTH, INTERVAL_CAL_MIN_HALF_WIDTH_FRAC * p50)
    return max(hi - p50, floor), max(p50 - lo, floor)


def fit_block_calibration(
    pred: Mapping[pd.Timestamp, float],
    bands: Mapping[pd.Timestamp, tuple[float, float]],
    actuals: Mapping[pd.Timestamp, float],
    now: pd.Timestamp,
    *,
    window_days: int = INTERVAL_CAL_WINDOW_DAYS,
    min_days: int = INTERVAL_CAL_MIN_DAYS,
    level: float = INTERVAL_CAL_LEVEL,
    shrink: float = INTERVAL_CAL_SHRINK,
    min_slot_samples: int = INTERVAL_CAL_MIN_SLOT_SAMPLES,
) -> BlockCalibration | None:
    """Fit per-slot upper/lower scale factors from finished 3 h blocks, or None if too little history."""
    now_h = now.floor("h")
    first = (now_h - pd.Timedelta(days=window_days)).ceil("h")
    step = pd.Timedelta(hours=1)
    hours = [pd.Timedelta(hours=i) for i in range(_BLOCK_H)]

    slots: list[int] = []
    days: set[pd.Timestamp] = set()
    s_up: list[float] = []
    s_dn: list[float] = []
    # Block starts are multiples of 3 h; start at the first aligned start whose end is in the window.
    s = (first - pd.Timedelta(hours=_BLOCK_H)).floor("D")
    while s + _BLOCK_H * step <= now_h:
        end = s + _BLOCK_H * step
        if s.hour % _BLOCK_H == 0 and end > now_h - pd.Timedelta(days=window_days):
            keys = [s + h for h in hours]
            if all(k in pred and k in bands and k in actuals for k in keys):
                y = sum(float(actuals[k]) for k in keys)
                p50 = sum(float(pred[k]) for k in keys)
                lo = sum(float(bands[k][0]) for k in keys)
                hi = sum(float(bands[k][1]) for k in keys)
                up, dn = _half_widths(p50, lo, hi)
                s_up.append((y - p50) / up)
                s_dn.append((p50 - y) / dn)
                slots.append(s.hour)
                days.add(s.normalize())
        s += step

    if len(days) < min_days:
        return None

    a_up = np.asarray(s_up)
    a_dn = np.asarray(s_dn)
    slot_arr = np.asarray(slots)
    pool_up = float(np.quantile(a_up, level))
    pool_dn = float(np.quantile(a_dn, level))

    q_up: dict[int, float] = {}
    q_dn: dict[int, float] = {}
    for k in _BLOCK_STARTS:
        m = slot_arr == k
        if int(m.sum()) >= min_slot_samples:
            q_up[k] = shrink * float(np.quantile(a_up[m], level)) + (1 - shrink) * pool_up
            q_dn[k] = shrink * float(np.quantile(a_dn[m], level)) + (1 - shrink) * pool_dn
        else:
            q_up[k] = pool_up
            q_dn[k] = pool_dn
    return BlockCalibration(q_up, q_dn, pool_up, pool_dn, len(days), len(slots))


def calibrated_band(p50: float, lo: float, hi: float, q_up: float, q_dn: float) -> tuple[float, float]:
    """Scale the shipped band half-widths by the calibration factors; the band always contains p50."""
    up, dn = _half_widths(p50, lo, hi)
    return max(0.0, min(p50, p50 - q_dn * dn)), max(p50, p50 + q_up * up)


def rss_band(parts: Sequence[tuple[float, float, float]]) -> tuple[float, float]:
    """Combine (p50, lo, hi) pieces into one band, adding half-widths in quadrature."""
    if not parts:
        return 0.0, 0.0
    total = sum(p for p, _, _ in parts)
    dn = math.sqrt(sum((p - lo) ** 2 for p, lo, _ in parts))
    up = math.sqrt(sum((hi - p) ** 2 for p, _, hi in parts))
    return max(0.0, total - dn), total + up
