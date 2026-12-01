#!/usr/bin/env python3
"""Weather-adjusted consumption comparison (energy signature) on data/ pulled by pull_ha_data.py.

Stage 0 of docs/superpowers/specs/2026-12-01-energy-insights-vision.md: fits daily kWh = a + b·HDD on a
reference window and compares the current window's actual consumption with what that signature expects at
the current window's weather — week over week, month over month and year over year, for the total and for
the metered components (heating, DHW, appliances, rest).

Usage:
  python scripts/analyze_energy_signature.py [--data-dir DIR] [--end YYYY-MM-DD] [--walk] [--fetch-tail]
"""

from __future__ import annotations

import numpy as np
import pandas as pd

COMPONENTS = ("heating", "dhw", "appliances")
KWH_COLS = ("total_kwh", "heating_kwh", "dhw_kwh", "appliances_kwh", "rest_kwh")


# ── Daily frame ───────────────────────────────────────────────────────────────


def build_daily(
    energy: pd.DataFrame,
    weather: pd.DataFrame,
    components: dict[str, pd.DataFrame | None],
    hdd_base: float = 15.0,
    min_hours: int = 20,
) -> pd.DataFrame:
    """Per-day kWh (total + components), heating degree-days and mean temperature.

    *energy* is the live baseline target (EV and appliances removed); appliances are added back into
    ``total_kwh``. Component hours are restricted to the target's hours so both scale alike. A component is
    NaN on days before its first timestamp. Days with fewer than *min_hours* target hours are dropped; the
    rest are scaled to 24 h.
    """
    e = energy[["timestamp", "gross_kwh"]].copy()
    e["timestamp"] = pd.to_datetime(e["timestamp"])
    e["date"] = e["timestamp"].dt.normalize()
    out = e.groupby("date").agg(hours=("gross_kwh", "size"), gross=("gross_kwh", "sum"))

    for name in COMPONENTS:
        col = f"{name}_kwh"
        df = components.get(name)
        if df is None or df.empty:
            out[col] = np.nan
            continue
        c = df[["timestamp", "kwh"]].copy()
        c["timestamp"] = pd.to_datetime(c["timestamp"])
        first = c["timestamp"].min().normalize()
        c = c[c["timestamp"].isin(e["timestamp"])]
        daily = c.groupby(c["timestamp"].dt.normalize())["kwh"].sum().reindex(out.index).fillna(0.0)
        daily[out.index < first] = np.nan
        out[col] = daily

    out["total_kwh"] = out["gross"] + out["appliances_kwh"].fillna(0.0)
    out["rest_kwh"] = out["total_kwh"] - out["heating_kwh"] - out["dhw_kwh"] - out["appliances_kwh"]

    w = weather[["timestamp", "temp_c"]].copy()
    w["timestamp"] = pd.to_datetime(w["timestamp"])
    w["hdd"] = np.maximum(0.0, hdd_base - w["temp_c"])
    wd = w.groupby(w["timestamp"].dt.normalize()).agg(hdd=("hdd", "mean"), temp_mean=("temp_c", "mean"))
    out = out.join(wd, how="inner")

    out = out[out["hours"] >= min_hours].copy()
    scale = 24.0 / out["hours"]
    for col in KWH_COLS:
        out[col] = out[col] * scale
    out.index.name = "date"
    return out[[*KWH_COLS, "hdd", "temp_mean", "hours"]]
