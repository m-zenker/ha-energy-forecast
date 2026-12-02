"""#126 simulation: learned per-kind DHW cycle energy vs the physics override-hour leg.

    PYTHONPATH=apps:. <live-env python> -m backtest.experiments.cycle_energy data \
        --captures data/captures/predict --out data/backtest/cycle_energy_126.csv

Plan: docs/superpowers/plans/2026-12-02-126-learned-cycle-energy-simulation.md. Offline only; no app code changes.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

HIGH_TANK_C = 54.5
EV_KWH = 0.05
MIN_NEIGHBOURS = 5

_APPLIANCES = (
    "sub_spulmaschine_energy_consumption.csv",
    "sub_tumbler_energy_consumption.csv",
    "sub_waschmaschine_energy_consumption.csv",
)
_EV = "ev_se_one_ev_charger_192_168_1_128_total_energy.csv"
_TANK = "dhw_em_kermi_bridge_kermi_hot_water_temperature.csv"


def _hourly_csv(path: Path) -> pd.Series:
    df = pd.read_csv(path)
    s = pd.Series(
        pd.to_numeric(df.iloc[:, 1], errors="coerce").to_numpy(),
        index=pd.DatetimeIndex(pd.to_datetime(df.iloc[:, 0], format="mixed")),
    )
    return s[~s.index.duplicated(keep="last")].sort_index()


def load_target(data_dir: Path) -> tuple[pd.Series, pd.Series]:
    """Hourly appliance/EV-free consumption (hef's training target) and the EV-hour mask.

    consumption = import − export + solar + battery_discharge − battery_charge; `gross_kwh` alone is grid import.
    """
    data_dir = Path(data_dir)
    grid = _hourly_csv(data_dir / "energy_history.csv")
    idx = grid.index

    def flow(name: str) -> pd.Series:
        p = data_dir / name
        return _hourly_csv(p).reindex(idx).fillna(0.0) if p.exists() else pd.Series(0.0, index=idx)

    cons = (
        grid
        - flow("grid_export.csv")
        + flow("solar_production.csv")
        - flow("battery_charge.csv")
        + flow("battery_discharge.csv")
    )
    apps = sum((flow(n) for n in _APPLIANCES), pd.Series(0.0, index=idx))
    ev = flow(_EV)
    target = (cons - apps - ev).clip(lower=0.0)
    return target, ev > EV_KWH


def load_tank(data_dir: Path) -> pd.DataFrame:
    s = _hourly_csv(Path(data_dir) / _TANK)
    return pd.DataFrame({"timestamp": s.index, "buffer_temp": s.to_numpy()})


def high_days(tank: pd.DataFrame, extra: Iterable[pd.Timestamp] = ()) -> set[pd.Timestamp]:
    """Dates with a tank reading ≥ 54.5 °C (natural high reheats and overrides) plus `extra` dates."""
    ts = pd.to_datetime(tank["timestamp"])
    days = set(ts[tank["buffer_temp"].to_numpy() >= HIGH_TANK_C].dt.normalize())
    days.update(pd.Timestamp(t).normalize() for t in extra)
    return days


def excess(
    target: pd.Series,
    hours: pd.DatetimeIndex,
    excluded: set,
    ev: pd.Series,
    *,
    causal: bool,
    days: int = 10,
) -> pd.Series:
    """target[h] minus the median of the same hour on neighbouring days (±1..days, causal: −1..−days only).

    Neighbours on `excluded` dates, EV hours or missing target are skipped; NaN when fewer than 5 remain or
    target[h] itself is missing/an EV hour.
    """
    ks = range(-days, 0) if causal else [k for k in range(-days, days + 1) if k != 0]
    out = []
    for h in hours:
        y = target.get(h, np.nan)
        if pd.isna(y) or bool(ev.get(h, False)):
            out.append(np.nan)
            continue
        vals = []
        for k in ks:
            c = h + pd.Timedelta(days=k)
            if c.normalize() in excluded or bool(ev.get(c, False)):
                continue
            v = target.get(c, np.nan)
            if not pd.isna(v):
                vals.append(v)
        out.append(y - float(np.median(vals)) if len(vals) >= MIN_NEIGHBOURS else np.nan)
    return pd.Series(out, index=hours, dtype=float)
