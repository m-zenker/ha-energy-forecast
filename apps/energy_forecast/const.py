"""Constants for the Energy Forecast app."""

import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

# Data Validation
MAX_HOURLY_KWH = 50.0  # Filters out meter resets or spikes
# A drop to below this fraction of the previous reading is a counter restart
# (SolarEdge b1 battery meters reset twice daily); smaller dips are jitter.
COUNTER_RESET_FRACTION = 0.9

# EV Charging Detection
# Hours above this threshold are classified as EV charging and excluded from
# baseline model training.  Normal household max is ~6.5 kWh/h; EV sessions
# start at ~7.3 kWh/h — giving no clean gap.  7 kWh/h is a good midpoint.
# Override per-instance in apps.yaml: ev_charging_threshold_kwh: 7
EV_CHARGING_THRESHOLD_KWH = 7
# A wallbox draws a little energy while idle. Only an hour above this counts as charging;
# energy at or below it is still subtracted from the household.
EV_MIN_CHARGE_KWH = 0.1

# Model Training
MIN_TRAINING_ROWS = 100  # Minimum clean rows to proceed with training
HOLDOUT_FRACTION = 0.9  # Training fraction (first 90% of rows); name kept for backward compat
MIN_CV_ROWS = 500  # Minimum rows for TimeSeriesSplit cross-validation

# Data Storage
CACHE_PATH = Path(__file__).parent / "energy_history.csv"
CACHE_PATH_15M = Path(__file__).parent / "energy_history_15m.csv"
MAX_15MIN_KWH = MAX_HOURLY_KWH / 4  # 12.5 kWh — per-slot cap for 15-min resolution
PRED_HISTORY_PATH = Path(__file__).parent / "pred_history.json"
REGIME_LOG_PATH = PRED_HISTORY_PATH.parent / "regime_log.jsonl"  # append-only, one line per sensor update
CAPTURE_DIR = PRED_HISTORY_PATH.parent / "captures"  # live model-input captures (see capture.py)
GITHUB_RELEASES_URL = "https://api.github.com/repos/m-zenker/ha-energy-forecast/releases/latest"

# Occupancy Detection
PRESENCE_STATE_HOME = "home"

# Appliance Signature Learning
APPLIANCE_MAX_WINDOW_HOURS = 12  # Hard cap for adaptive cycle detection
APPLIANCE_HI_PERCENTILE = 75  # Cycles at/above this total-kWh percentile form the upper-quartile profile

# Sensor Blending Logic
# How many hours to trust the local outdoor sensor before
# transitioning fully to the weather forecast.
SENSOR_FULL_TRUST_HOURS = 2
SENSOR_BLEND_HOURS = 6

# Thermal Projection (indoor temperature RC-ODE forward simulation)
DEFAULT_TAU = 12.0  # hours — used when τ has not been calibrated yet
# Thermostat recovery of a transient hour-0 deficit in the indoor projection (2026-10-19): the floor
# deficit decays from d0 to the room's steady same-setpoint deficit with this e-folding time.
DEFICIT_RECOVERY_TAU_H = 2.0  # hours — value from plan 2026-10-19-deficit-fade Task 1
DEFICIT_STEADY_WINDOW_H = 24  # hours of climate history used for the steady deficit
DEFICIT_STEADY_MIN_ROWS = 3  # fewer same-setpoint rows → steady deficit 0 (setpoint just changed)
# Heating-buffer smoothing (2026-10-20): train and predict `heating_buffer_temp` as a causal trailing mean over
# this many hours instead of a heat-pump-cycle snapshot. ON (24 h, option S24); 0 = off (raw same-hour reading,
# latest broadcast). Models trained before the retrain keep the raw path (window persisted in meta.pkl).
HEATING_BUFFER_SMOOTH_H = 24
DEFAULT_ROOM_AREA_M2 = 15.0  # m² — default per-room area when not configured

# Supported energy sensor units and their kWh conversion factors.
UNIT_TO_KWH: dict[str, float] = {"kWh": 1.0, "MWh": 1000.0, "Wh": 0.001}


def strip_tz(df: Any, timezone: str = "Europe/Zurich") -> Any:
    """Convert the 'timestamp' column of a DataFrame to naive local time.

    tz-aware timestamps are converted to *timezone* first, then the tzinfo is
    dropped. Naive timestamps pass through unchanged.
    """
    import pandas as pd

    if "timestamp" in df.columns:
        try:
            ts = pd.to_datetime(df["timestamp"])
        except ValueError:  # mixed UTC offsets (+01:00 / +02:00) across a clock change
            ts = pd.to_datetime(df["timestamp"], utc=True)
        if ts.dt.tz is not None:
            ts = ts.dt.tz_convert(timezone).dt.tz_localize(None)
        df = df.copy()
        df["timestamp"] = ts
    return df


def drop_dst_duplicates(df: Any) -> Any:
    """Drop rows whose naive 'timestamp' repeats an earlier row (DST fall-back).

    strip_tz maps 02:00 CEST and 02:00 CET on the last Sunday of October onto
    the same naive 02:00 label; any later Series.reindex on such an index raises
    "cannot reindex on an axis with duplicate labels". The first (CEST) row is
    kept, matching the drop_duplicates(keep="first") on the energy-history paths.
    """
    if df.empty or "timestamp" not in df.columns:
        return df
    dup = df["timestamp"].duplicated(keep="first")
    n_dup = int(dup.sum())
    if not n_dup:
        return df
    logging.getLogger("energy_forecast").info("DST fall-back: dropped %d duplicate naive timestamp row(s)", n_dup)
    return df.loc[~dup].reset_index(drop=True)


def resolve_timezone(configured: str | None, ha_timezone: Any, logger: logging.Logger) -> str:
    """Resolve the effective timezone for an app instance.

    Precedence: an explicit *configured* value (the `timezone:` key in
    apps.yaml) always wins. If *ha_timezone* (from AppDaemon's
    ``get_timezone()``) is known and differs from *configured*, logs a
    WARNING — a mismatch here silently shifts every historical timestamp by
    the UTC-offset difference between the two zones, so daytime consumption
    can appear to occur at night. Falls back to *ha_timezone*, then
    "Europe/Zurich", when *configured* is not set.

    ha_timezone is coerced to str before use: AppDaemon's get_timezone() is
    type-hinted -> str, but the installed AppDaemonConfig.time_zone field is
    actually validated through pytz.timezone(...), so it returns a pytz
    tzinfo object at runtime, not a str. Passing that object on to
    urllib.parse.quote() in weather.py raises
    "TypeError: quote_from_bytes() expected bytes" (GitHub Discussion #15).
    str() on both pytz tzinfo and zoneinfo.ZoneInfo objects recovers the
    IANA zone key, e.g. str(pytz.timezone("Europe/Zurich")) == "Europe/Zurich".
    """
    if ha_timezone is not None:
        ha_timezone = str(ha_timezone)
    if configured:
        if ha_timezone and ha_timezone != configured:
            logger.warning(
                "Configured timezone %r does not match Home Assistant's timezone %r. "
                "If this is unintentional, historical data will be shifted by the offset "
                "between the two zones (e.g. daytime consumption may appear to occur at "
                "night). Set timezone: %s in apps.yaml, or remove the override to use "
                "HA's timezone automatically.",
                configured,
                ha_timezone,
                ha_timezone,
            )
        return configured
    return ha_timezone or "Europe/Zurich"


# Named groups of model features that `drop_feature_groups` can leave out of training (ROADMAP #120).
FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "thermal_pressure": (
        "thermal_pressure",
        "thermal_pressure_max",
        "thermal_pressure_std",
        "thermal_pressure_cop",
        "thermal_pressure_net",
        "infiltration_pressure",
    ),
    "heating_buffer": ("heating_buffer_temp",),
}


def resolve_feature_groups(groups: Iterable[str]) -> tuple[str, ...]:
    """Feature names for the given group names, in group order, without duplicates.

    Raises ValueError for an unknown group so a config typo stops startup instead of silently
    training the full model.
    """
    groups = list(groups)
    bad = [g for g in groups if g not in FEATURE_GROUPS]
    if bad:
        raise ValueError(f"unknown feature group(s) {bad}; known: {sorted(FEATURE_GROUPS)}")
    names: list[str] = []
    for g in groups:
        for name in FEATURE_GROUPS[g]:
            if name not in names:
                names.append(name)
    return tuple(names)


# Calibrated P10/P90 block/day bands (#121). Published values stay unchanged while LIVE is False.
INTERVAL_CALIBRATION_LIVE = False
INTERVAL_CAL_WINDOW_DAYS = 28
INTERVAL_CAL_MIN_DAYS = 10
INTERVAL_CAL_LEVEL = 0.9
INTERVAL_CAL_SHRINK = 0.5
INTERVAL_CAL_MIN_SLOT_SAMPLES = 8
INTERVAL_CAL_MIN_HALF_WIDTH = 1e-3
INTERVAL_CAL_MIN_HALF_WIDTH_FRAC = 0.05
INTERVAL_CAL_Q_WARN = 5.0

# Keep training rows whose only NaN are lag/rolling features (#123 item 1; LightGBM only — the sklearn GBR fallback
# rejects NaN). Off until the out-of-sample confirmation C-2026-12-02-HEF-3 passes; flipping it changes forecasts.
KEEP_NAN_LAG_ROWS = False

# Fill consumption inputs that are unknown at the forecast origin only from values known there (#123 item 3):
# rolling_std_24h is held at its origin value, and lag_1h/2h/6h/12h follow the model's own point forecast hour by hour.
# Serve-time only, no retrain. It changes every forecast; False is the rollback (same-hour means, std decaying to 0).
ORIGIN_KNOWN_FILLS = True

# Weather-provider outage (SRG and Open-Meteo both fail): reuse the last good forecast frame for at most this
# many hours, as long as it still covers tomorrow; otherwise weather is imputed from training medians.
WEATHER_CACHE_MAX_H = 24

# Forecast entities become unavailable when no update has succeeded for this long (two missed hourly updates).
FORECAST_MAX_AGE_H = 3
