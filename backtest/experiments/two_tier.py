"""Two-tier programme dev runs (spec docs/superpowers/specs/2026-12-14-two-tier-daily-anchor-sim-design.md).

Lean kit over Dev (target days 2026-01-08 → 2026-11-15) in 10-day folds; holdout A (from 2026-11-16) is never
touched here. Arms: ``base`` and ``B0`` (base without lag_1h/2h/6h/12h). The C arms are post-processing on the
base rows: ``python -m backtest.two_tier_score``.

    /home/jovyan/my_envs/ha-energy-forecast/bin/python -m backtest two_tier --no-fetch --seeds 1 2 \\
        --out data/backtest/two_tier_dev.pkl
"""

from unittest import mock

import pandas as pd

from backtest.arms import Arm
from backtest.data import Fold

SHORT_LAGS = ("lag_1h", "lag_2h", "lag_6h", "lag_12h")
LONG_LAGS = [24, 48, 72, 168, 336]
DEV_START, DEV_END = pd.Timestamp("2026-01-08"), pd.Timestamp("2026-11-15")


def b0_lag_patch():
    """Both halves are needed: the short lags are static _FEATURES_BASE names that train() re-adds from LAG_HOURS."""
    import energy_forecast.model as mm

    return mock.patch.object(mm, "LAG_HOURS", LONG_LAGS)


def _dev_folds(days: int = 10) -> tuple[Fold, ...]:
    out, start, i = [], DEV_START, 0
    while start <= DEV_END:
        end = min(start + pd.Timedelta(days=days - 1), DEV_END)
        out.append(Fold(f"d{i:02d}", start, end))
        start, i = end + pd.Timedelta(days=1), i + 1
    return tuple(out)


FOLDS = _dev_folds()
ARMS = [
    Arm("base"),
    Arm("B0", drop=SHORT_LAGS, patch=lambda fold, weather: b0_lag_patch()),
]
