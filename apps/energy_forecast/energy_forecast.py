"""
HA Energy Forecast — AppDaemon app.

EV charging handling:
  Hours where gross grid import exceeds ev_charging_threshold_kwh (default
  7 kWh/h) are classified as EV charging.  The fixed charger load (9 kWh/h)
  is subtracted, leaving the concurrent household baseline intact.  The model
  trains on this cleaned signal, so EV sessions don't distort forecasts.

  Two sensors are published from measured actuals:
    sensor.energy_forecast_ev_today      — EV kWh detected today
    sensor.energy_forecast_ev_yesterday  — EV kWh detected yesterday

  The threshold and charger power are configurable in apps.yaml:
    ev_charging_threshold_kwh: 7     # default
    ev_charger_kw: 9.0               # default
"""

from __future__ import annotations

import copy
import functools
import json
import logging
import math
import re
import threading
from datetime import UTC, date, datetime, time, timedelta
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

import hassapi as hass

if TYPE_CHECKING:
    from collections.abc import Callable

    import pandas as pd

from . import (
    __version__,
    accuracy,
    capture,
    clustering,
    ha_data,
    heating_season,
    history_units,
    model,
    physics,
    settings,
    storage,
    units,
    weather,
)
from .const import (
    CACHE_PATH,
    CAPTURE_DIR,
    EV_CHARGING_THRESHOLD_KWH,
    EV_MIN_CHARGE_KWH,
    FORECAST_MAX_AGE_H,
    GITHUB_RELEASES_URL,
    INTERVAL_CAL_Q_WARN,
    INTERVAL_CALIBRATION_LIVE,
    MAX_15MIN_KWH,
    MAX_HOURLY_KWH,
    PRED_HISTORY_PATH,
    PRESENCE_STATE_HOME,
    REGIME_LOG_PATH,
    WEATHER_CACHE_MAX_H,
    drop_dst_duplicates,
    resolve_feature_groups,
    resolve_timezone,
)
from .const import strip_tz as _strip_tz_util
from .interval_calibration import BlockCalibration, calibrated_band, fit_block_calibration, rss_band
from .model import EnergyForecastModel, RoomNow, current_thermal_pressure
from .physics import _VALID_OVERRIDE_KINDS, ThermalPhysicsModel

# Placeholder replaced in initialize() with AppDaemon's per-app logger.
# Using logging.getLogger() here would produce an "AppDaemon" category in HA logs
# because AppDaemon only routes its own app-hierarchy loggers (self.logger) correctly.
_LOGGER = logging.getLogger("energy_forecast")

# ── Operational constants l ─────────────────────────────────────────────────────
RETRAIN_INTERVAL_S = 168 * 3600  # weekly
STARTUP_RETRAIN_MIN_GAP_HOURS = 6  # skip the unconditional startup retrain if one already
# happened this recently (e.g. a crash-loop restart)
RETRAIN_RETRY_S = 6 * 3600  # after a failed retrain while the last model still serves
RETRAIN_RETRY_NO_MODEL_S = 3600
RETRAIN_BUSY_RETRY_S = 600  # another retrain or a rollback was running at the time of the retry
RETRAIN_PROBLEM_AFTER_S = 24 * 3600  # with a model, HA is told only after this long without a success
ROLLBACK_HOLD_H = 24  # after a rollback, no early or startup retrain brings the rejected model back
ANOMALY_MAX_AGE_H = 3  # start of the newest hour with an actual; the sensor is off after that
LIVE_TEMP_RANGE = (-60.0, 60.0)  # °C; a sensor outside of it is broken
RETRAIN_PROBLEM_NOTIFICATION_ID = "hef_retrain_problem"
MIN_WEATHER_SHARE = 0.9  # of the training hours that need a temperature; the archive was down otherwise
MODEL_HEALTH_NOTIFICATION_ID = "hef_model_health"
DAMAGED_FILES_NOTIFICATION_ID = "hef_damaged_files"
UNITS_NOTIFICATION_ID = "hef_units_converted"
MIN_HISTORY_HOURS = 48
BLOCK_SLOTS = [f"{h:02d}_{h + 3:02d}" for h in range(0, 24, 3)]

# Unique ids of the entities that show the forecast. They become unavailable when it is too old; all other
# entities (accuracy, status, charging) stay available as long as the app runs.
BAND_ENTITIES = tuple(
    [f"energy_forecast_{key}_{side}" for key in ("next_3h", "today", "tomorrow") for side in ("low", "high")]
    + [
        f"energy_forecast_{day}_{slot}_{side}"
        for day in ("today", "tomorrow")
        for slot in BLOCK_SLOTS
        for side in ("10th_pct", "90th_pct")
    ]
)
FORECAST_ENTITIES = (
    *(f"energy_forecast_{key}" for key in ("next_1h", "next_3h", "today", "tomorrow", "hourly")),
    *(f"energy_forecast_{day}_{slot}" for day in ("today", "tomorrow") for slot in BLOCK_SLOTS),
    *BAND_ENTITIES,
    "energy_forecast_thermal_pressure_net",
    *(f"energy_forecast_scenario_{key}" for key in ("today", "tomorrow", "delta_today")),
    *(f"energy_forecast_scenario_today_{slot}" for slot in BLOCK_SLOTS),
)


def _entity_ids() -> dict[str, str]:
    """Entity id that a new entity gets with MQTT, by unique id. ha-energy-manager reads these ids."""
    names = ["setup_status", "next_1h", "next_3h", "today", "tomorrow", "ev_today", "ev_yesterday", "model_mae"]
    names += [f"{name}_{w}" for name in ("mae", "relative_mae", "block_mae", "daily_bias") for w in ("7d", "30d")]
    names += ["scenario_today", "scenario_tomorrow", "scenario_delta_today"]
    names += [f"scenario_today_{slot}" for slot in BLOCK_SLOTS]
    suffixes = {name: name for name in names}
    for key in ("next_3h", "today", "tomorrow"):
        suffixes |= {f"{key}_low": f"{key}_low_10th_pct", f"{key}_high": f"{key}_high_90th_pct"}
    for day in ("today", "tomorrow"):
        for slot in BLOCK_SLOTS:
            start, end = slot.split("_")
            clock = f"{day}_{start}_00_{end}_00"
            suffixes |= {f"{day}_{slot}": clock, f"{day}_{slot}_10th_pct": f"{clock}_p10"}
            suffixes[f"{day}_{slot}_90th_pct"] = f"{clock}_p90"
    ids = {f"energy_forecast_{n}": f"sensor.ha_energy_forecast_energy_forecast_{s}" for n, s in suffixes.items()}
    for name in ("hourly", "thermal_pressure_net"):
        ids[f"energy_forecast_{name}"] = f"sensor.ha_energy_forecast_{name}"
    ids["energy_forecast_unusual_consumption"] = "binary_sensor.ha_energy_forecast_unusual_consumption"
    return ids


ENTITY_IDS = _entity_ids()


def _default_id(unique_id: str) -> dict[str, str]:
    """Discovery keys for the entity id of a new entity; one that is registered keeps its own.

    Home Assistant reads default_entity_id from 2025.10 on, and only that from 2026.4 on; older versions object_id.
    """
    entity_id = ENTITY_IDS.get(unique_id)
    return {} if entity_id is None else {"default_entity_id": entity_id, "object_id": entity_id.split(".")[1]}


_FORECAST_MAX_AGE_S = FORECAST_MAX_AGE_H * 3600
# For a killed AppDaemon. A little later than the timer of the app, which acts first while it runs.
_FORECAST_EXPIRE_AFTER_S = _FORECAST_MAX_AGE_S + 300

ATTRIBUTION = "HA Energy Forecast — LightGBM + MeteoSwiss/Open-Meteo"

# SHAP feature labels for narrative generation (#53)
_SHAP_FEATURE_LABELS: dict[str, str] = {
    # Calendar (raw)
    "hour": "hour of day",
    "day_of_week": "day of week",
    "month": "month",
    "season": "season",
    "hour_of_week": "hour of week",
    # Cyclical encodings
    "hour_sin": "time-of-day (sine)",
    "hour_cos": "time-of-day (cosine)",
    "month_sin": "month (sine)",
    "month_cos": "month (cosine)",
    "dow_sin": "day-of-week (sine)",
    "dow_cos": "day-of-week (cosine)",
    "how_sin": "hour-of-week (sine)",
    "how_cos": "hour-of-week (cosine)",
    "doy_sin": "day-of-year (sine)",
    "doy_cos": "day-of-year (cosine)",
    # Horizon
    "hours_ahead": "forecast horizon",
    # Weather
    "temp_c": "current outdoor temperature",
    "precipitation_mm": "rainfall",
    "sunshine_min": "sunshine duration",
    "wind_kmh": "wind speed",
    "humidity": "relative humidity",
    "cloud_cover_pct": "cloud cover",
    "direct_radiation_wm2": "solar irradiance",
    "heating_degree": "heating degree-hours",
    "cooling_degree": "cooling degree-hours",
    "hp_heating_degree": "HP-calibrated heating cutoff",
    "temp_in_neutral_zone": "temperature in neutral zone",
    "heating_active": "seasonal heating on/off",
    "temp_rolling_3d": "3-day average temperature",
    # Thermal modelling
    "temp_ewma_24h": "short-term thermal inertia",
    "temp_ewma_72h": "multi-day thermal inertia",
    "heating_deg_sum_24h": "accumulated heating demand (24h)",
    "heating_deg_sum_168h": "accumulated heating demand (7d)",
    "temp_delta_1h": "temperature rate of change",
    "temp_delta_24h": "24h temperature trend",
    "temp_lag_24h": "yesterday's temperature",
    "temp_lag_168h": "last week's temperature",
    # Autoregressive lags
    "lag_1h": "1h ago consumption",
    "lag_2h": "2h ago consumption",
    "lag_6h": "6h ago consumption",
    "lag_12h": "12h ago consumption",
    "lag_24h_tgated": "yesterday's same-hour consumption",
    "lag_48h": "2 days ago same-hour consumption",
    "lag_72h": "3 days ago same-hour consumption",
    "lag_168h_tgated": "last week's same-hour consumption",
    "lag_336h_tgated": "2 weeks ago same-hour consumption",
    # Rolling stats
    "rolling_mean_24h": "24h rolling average consumption",
    "rolling_mean_7d": "7-day rolling average consumption",
    "rolling_std_24h": "24h consumption variability",
    # Calendar extras
    "is_public_holiday": "public holiday",
    "days_to_next_holiday": "days until next holiday",
    "days_since_last_holiday": "days since last holiday",
    # EV
    "likely_ev_hour": "EV charging likely",
    # Occupancy / away
    "is_away": "vacation / away mode",
    "people_home": "number of people home",
    "regime_kwh": "typical daily pattern (regime)",
    # Heat pump / solar intent features
    "thermal_pressure": "heat debt (area-weighted)",
    "thermal_pressure_max": "coldest room heat deficit",
    "thermal_pressure_std": "room temperature imbalance",
    "thermal_pressure_cop": "heat debt electrical cost",
    "thermal_pressure_net": "solar-compensated heat debt",
    "infiltration_pressure": "wind-driven heat loss",
    "defrost_risk": "heat pump defrost risk",
    "weighted_solar_gain": "passive solar heat gain",
    "dhw_buffer_temp": "hot water buffer temperature",
    "dhw_pressure": "DHW heat demand",
    # Legacy: only present in models trained before the physics heating removal
    "physics_kwh": "physics-model baseline forecast",
    "heating_buffer_temp": "heating buffer tank temperature (sensor)",
    # Optional sensor features
    "outdoor_temp_live": "live outdoor temperature (sensor)",
    "temp_bias": "temperature sensor bias",
}


# Per-sub-sensor feature columns are generated per entity (model.py), so they cannot be listed statically.
_SUB_SENSOR_SUFFIX_LABELS: dict[str, str] = {
    "lag_24h": "yesterday's {name} consumption",
    "lag_168h": "last week's {name} consumption",
    "active_24h": "{name} active in past 24h",
    "runs_7d": "{name} starts in past 7d",
}
_SUB_SENSOR_RE = re.compile(r"^sub_(?P<slug>.+)_(?P<suffix>" + "|".join(_SUB_SENSOR_SUFFIX_LABELS) + r")$")


def _select_forecast_frame(
    new_df: pd.DataFrame,
    last_df: pd.DataFrame | None,
    last_at: pd.Timestamp | None,
    now_aware: pd.Timestamp,
    now_local: pd.Timestamp,
) -> tuple[pd.DataFrame, str]:
    """Pick the weather frame for this update: ``fresh``, ``cached`` (last good frame) or ``degraded``.

    A frame must cover the current hour through the last hour of tomorrow. During a provider outage the
    last good frame is reused while it is younger than WEATHER_CACHE_MAX_H (real hours: *now_aware* and
    *last_at* are tz-aware) and still covers; otherwise the new (empty) frame goes on to median imputation.
    """
    import pandas as pd

    start = now_local.floor("h")
    end = now_local.normalize() + pd.Timedelta(days=1, hours=23)
    if weather.forecast_covers(new_df, start, end):
        return new_df, "fresh"
    if (
        last_df is not None
        and last_at is not None
        and now_aware - last_at < pd.Timedelta(hours=WEATHER_CACHE_MAX_H)
        and weather.forecast_covers(last_df, start, end)
    ):
        return last_df, "cached"
    return new_df, "degraded"


def _radiation_of_hour(forecast_df: Any, now_ts: Any) -> float | None:
    """Direct radiation of the current hour as the weather service gave it; None if it is missing."""
    import pandas as pd

    if forecast_df is None or not {"timestamp", "direct_radiation_wm2"} <= set(forecast_df.columns):
        return None
    rows = forecast_df.loc[pd.to_datetime(forecast_df["timestamp"]) == now_ts.floor("1h"), "direct_radiation_wm2"]
    value = float(rows.iloc[0]) if len(rows) and rows.iloc[0] is not None else math.nan
    return value if math.isfinite(value) else None


def _humanize_sub_slug(slug: str) -> str:
    """Entity slug -> readable name: drop the EM-publisher prefixes (em_, kermi_bridge_), underscores to spaces."""
    name = slug
    for prefix in ("em_", "kermi_bridge_"):
        if name.startswith(prefix) and len(name) > len(prefix):
            name = name[len(prefix) :]
    return name.replace("_", " ")


def _shap_label(feat: str) -> str:
    """Narrative label for a feature column: static dict, then sub-sensor pattern, else the raw name."""
    static = _SHAP_FEATURE_LABELS.get(feat)
    if static is not None:
        return static
    m = _SUB_SENSOR_RE.match(feat) if isinstance(feat, str) else None
    if m:
        return _SUB_SENSOR_SUFFIX_LABELS[m["suffix"]].format(name=_humanize_sub_slug(m["slug"]))
    return feat


def _build_shap_narrative(shap_features: dict[str, float]) -> str:
    """Build a human-readable narrative from the shares of the top features (#53)."""
    if not shap_features:
        return ""
    parts = []
    for feat, val in shap_features.items():
        label = _shap_label(feat)
        percent = max(1, round(100 * val)) if val >= 0.005 else "<1"
        parts.append(f"{label} ({percent} %)")
    return "Mainly driven by: " + "; ".join(parts) + "."


_ENERGY_SENSOR_STATE_CLASSES = {"total_increasing", "total"}
_POWER_UNITS = {"kw", "w"}


def _describe_energy_mismatch(unit: str | None, state_class: str | None) -> str | None:
    """Return a human-readable mismatch reason, or None if this looks like a valid energy meter."""
    unit_l = (unit or "").strip().lower()
    state_class_l = (state_class or "").strip().lower()
    if unit_l in _POWER_UNITS:
        return (
            f"reports POWER (unit_of_measurement={unit!r}), not cumulative ENERGY — diffing "
            "instantaneous power readings produces noise; point this at a kWh/Wh/MWh sensor "
            "with state_class: total_increasing (integrate power via a Riemann sum helper first "
            "if your integration only exposes power)"
        )
    problems = []
    try:
        units.energy_factor(unit)
    except units.UnsupportedUnit:
        problems.append(f"unit_of_measurement={unit!r} (expected {'/'.join(units.ENERGY_TO_KWH)})")
    if state_class_l and state_class_l not in _ENERGY_SENSOR_STATE_CLASSES:
        problems.append(f"state_class={state_class!r} (expected total_increasing/total)")
    return "; ".join(problems) if problems else None


def _describe_temperature_mismatch(unit: str | None, state_class: str | None = None) -> str | None:
    """Return a human-readable mismatch reason, or None if this looks like a valid temperature sensor."""
    if units.clean(unit) in ("", *units.TEMPERATURE_UNITS):
        return None
    return f"unit_of_measurement={unit!r} (expected {'/'.join(units.TEMPERATURE_UNITS)})"


def _tracks_retrain(fn):
    """Maintain self._retrain_running for the duration of a retrain (reset even on error)."""

    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        self._retrain_running = True
        try:
            return fn(self, *args, **kwargs)
        finally:
            self._retrain_running = False

    return wrapper


def _capture_retrain_inputs(app, train_kwargs: dict) -> str | None:
    """Snapshot the exact train() inputs (flag-gated; never raises)."""
    if not app._capture_inputs:
        return None
    try:
        import pandas as pd

        physics = train_kwargs.get("physics_model")
        payload = {
            "train_kwargs": {**train_kwargs, "physics_model": None},
            "physics_model": copy.deepcopy(physics) if physics is not None else None,
            "now_local": pd.Timestamp.now(tz=app._timezone).tz_localize(None),
            "model_init": {"model_archive_count": app._model_archive_count, "timezone": app._timezone},
            "args": {
                k: v
                for k, v in dict(app.args).items()
                if not any(w in str(k).lower() for w in ("secret", "token", "password"))
            },
        }
        meta = {
            "last_trained_before": str(app._ml_model.last_trained) if app._ml_model.last_trained else None,
            "physics": physics is not None,
        }
        capture_id = capture.write_capture(CAPTURE_DIR, "retrain", payload, meta, pd.Timestamp.now(tz="UTC"))
        if capture_id is not None:
            # train() has not run yet, so this is the exact state the retrain starts from (replay seed).
            capture.attach_pre_state(CAPTURE_DIR, capture_id, app._ml_model._model_dir)
        return capture_id
    except Exception as exc:
        _LOGGER.warning("capture: retrain snapshot failed: %s", exc)
        return None


def _snapshot_predict_inputs(app, predict_kwargs: dict, now_local, model=None) -> dict | None:
    """Deep-copy the raw predict inputs before the model touches them (flag-gated; never raises)."""
    if not app._capture_inputs:
        return None
    try:
        physics = app._physics_model
        return {
            "predict_kwargs": copy.deepcopy(predict_kwargs),
            "physics_model": copy.deepcopy(physics) if physics is not None else None,
            "now_local": now_local,
            # Bookkeeping only: stripped in _write_predict_capture, never part of the pickled payload.
            "_served_last_trained": str((app._ml_model if model is None else model).last_trained),
            "_retrain_running_at_snapshot": bool(app._retrain_running),
        }
    except Exception as exc:
        _LOGGER.warning("capture: predict snapshot failed: %s", exc)
        return None


def _write_predict_capture(
    app,
    snapshot: dict | None,
    model_predictions,
    published_predictions,
    aggregated: dict,
    *,
    weather_source: str | None,
    after_retrain: bool,
) -> None:
    """Persist the predict snapshot plus the model output and published vector (never raises)."""
    if snapshot is None:
        return
    try:
        import pandas as pd

        snapshot = dict(snapshot)
        served_last_trained = snapshot.pop("_served_last_trained", None)
        running_at_snapshot = bool(snapshot.pop("_retrain_running_at_snapshot", False))
        current_last_trained = str(app._ml_model.last_trained)
        if served_last_trained is None:
            served_last_trained = current_last_trained
        payload = {
            **snapshot,
            "model_predictions": model_predictions,
            "published_predictions": published_predictions.copy(),
            "tomorrow_kwh": aggregated["tomorrow"],
            "bands": aggregated.get("bands"),
        }
        meta = {
            # The model that served model_predictions (a retrain may have completed since the snapshot).
            "last_trained": served_last_trained,
            "retrained_during_update": current_last_trained != served_last_trained,
            "weather_source": weather_source,
            "retrain_in_progress": (running_at_snapshot or bool(app._retrain_running)) and not after_retrain,
            "after_retrain": after_retrain,
            "physics": snapshot["physics_model"] is not None,
        }
        capture.write_capture(CAPTURE_DIR, "predict", payload, meta, pd.Timestamp.now(tz="UTC"))
    except Exception as exc:
        _LOGGER.warning("capture: predict snapshot failed: %s", exc)


def _finish_retrain_capture(app, capture_id: str) -> None:
    """Attach the freshly written model files and final train timestamp (never raises)."""
    try:
        capture.attach_reference(CAPTURE_DIR, capture_id, app._ml_model._model_dir)
        capture.update_sidecar(CAPTURE_DIR, "retrain", capture_id, last_trained_after=str(app._ml_model.last_trained))
    except Exception as exc:
        _LOGGER.warning("capture: retrain reference failed: %s", exc)


def _coordinate(args: dict, name: str) -> float:
    """Return args[name] as a number; the error does not repeat the value, it ends up in the log."""
    try:
        return float(args[name])
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number with a decimal point") from None


def _room_area_m2(item: dict, default: float = 20.0) -> float:
    """Return the area of a room_thermostats entry; the default if it is blank or not a usable number."""
    raw = item.get("area_m2")
    if raw is None or raw == "":
        return default
    try:
        area = float(raw)
    except (TypeError, ValueError):
        area = math.nan
    if math.isfinite(area) and area > 0:
        return area
    _LOGGER.warning(
        "room_thermostats: area_m2 %r of %s is not a positive number — using %.0f m²",
        raw,
        item["climate_entity"],
        default,
    )
    return default


class RetrainResult(Enum):
    """How a retrain ended; the text is shown in Home Assistant."""

    OK = "done"
    NO_WEATHER = "past weather data is missing"
    NO_HISTORY = "there is not enough energy history yet"
    UNSUPPORTED_UNIT = "a meter reports a unit that cannot be converted to kWh"
    FAILED = "the training failed"


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _saved_time(saved: dict, key: str) -> datetime | None:
    try:
        return datetime.fromisoformat(saved[key]).astimezone(UTC)
    except (KeyError, TypeError, ValueError):
        return None


def _notification_outcome(result: Any) -> str:
    """Return "sent", "failed" or "unknown" for the result of a notification service call.

    Current AppDaemon versions return a dict with "success", and None while Home Assistant
    is disconnected. Older versions always return None, so the caller sends such a message
    a second time and then treats it as sent.
    """
    if result is None:
        return "unknown"
    if isinstance(result, dict) and result.get("success") is False:
        return "failed"
    return "sent"


_REQUIRED_PACKAGES = (
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("sklearn", "scikit-learn"),
    ("requests", "requests"),
    ("holidays", "holidays"),
)


def _missing_packages() -> list[str]:
    """The pip names of the required packages that cannot be imported."""
    missing: list[str] = []
    for module, pip_name in _REQUIRED_PACKAGES:
        try:
            __import__(module)
        except ImportError as exc:
            _LOGGER.debug("Import of %s failed: %s", module, exc)
            missing.append(pip_name)
    return missing


def _listen_mqtt(app: Any) -> None:
    """Send the messages again when Home Assistant or the broker connection comes back (_mqtt_event_cb)."""
    app.listen_event(
        app._mqtt_event_cb,
        "MQTT_MESSAGE",
        topic=f"{app._mqtt_discovery_prefix}/status",
        namespace=app._mqtt_namespace,
    )
    # The plugin reports its connection as the same event, with the topic None.
    app.listen_event(app._mqtt_event_cb, "MQTT_MESSAGE", topic=None, namespace=app._mqtt_namespace)
    app._mqtt_subscribe_status()


def _start_without_pandas(app: Any) -> None:
    """Show that pandas or numpy is missing and take the forecast away; no timer or service is started."""
    app._set_forecast_available(False)  # before the app goes online, so that no old forecast is shown in between
    if app._mqtt_discovery:
        app._mqtt_publish_all_discovery()
        app._mqtt_publish_availability("online")
        _listen_mqtt(app)
    app._check_setup()
    app._publish_unavailable()
    _LOGGER.error("No forecast without pandas and numpy. Install them and restart AppDaemon.")


class EnergyForecast(hass.Hass):
    """AppDaemon app that forecasts household energy consumption."""

    def initialize(self) -> None:
        # Wire AppDaemon's per-app logger into all sub-modules so every log entry
        # appears under "energy_forecast" in HA logs, not the generic "AppDaemon" category.
        global _LOGGER
        _LOGGER = self.logger
        for module in (
            capture,
            clustering,
            ha_data,
            heating_season,
            history_units,
            model,
            physics,
            settings,
            storage,
            weather,
        ):
            module._LOGGER = self.logger

        _LOGGER.info("HA Energy Forecast initialising…")

        # MQTT Discovery (opt-in)
        self._mqtt_discovery: bool = bool(self.args.get("mqtt_discovery", False))
        self._mqtt_namespace: str = str(self.args.get("mqtt_namespace", "mqtt"))
        self._mqtt_discovery_prefix: str = str(self.args.get("mqtt_discovery_prefix", "homeassistant"))
        self._mqtt_intervals_discovered: bool = False
        self._mqtt_last: dict[str, tuple[str, bool]] = {}  # topic -> last payload and retain flag
        self._mqtt_resent_at: datetime | None = None
        self._mqtt_resend_timer: Any = None
        self._unsupported_units: dict[str, str] = {}  # entity -> unit, as last shown in the setup status
        self._missing_packages: list[str] = _missing_packages()
        if {"pandas", "numpy"} & set(self._missing_packages):
            _start_without_pandas(self)
            return

        self._energy_sensor: str = self.args["energy_sensor"]
        self._outdoor_sensor: str | None = self.args.get("outdoor_temp_sensor")
        self._plz: str = str(self.args.get("plz", ""))
        self._lat: float = _coordinate(self.args, "latitude")
        self._lon: float = _coordinate(self.args, "longitude")
        self._weight_halflife: float = float(self.args.get("weight_halflife_days", 90))
        self._ev_threshold: float = float(self.args.get("ev_charging_threshold_kwh", EV_CHARGING_THRESHOLD_KWH))
        # Fixed charger power in kW — subtracted from charging hours so the
        # concurrent household baseline is preserved in training data.
        self._ev_charger_kw: float = float(self.args.get("ev_charger_kw", 9.0))
        self._ev_charging_sensor: str | None = self.args.get("ev_charging_sensor") or None
        self._baseline_mode: bool = bool(self.args.get("baseline_mode", False))
        # Feature groups left out of training (#120). An unknown group name raises, stopping startup.
        self._drop_feature_groups: list[str] = settings.as_list(self.args.get("drop_feature_groups"))
        self._drop_features: tuple[str, ...] = resolve_feature_groups(self._drop_feature_groups)
        self._regime_temp_gate: bool = settings.as_bool(self.args, "regime_temp_gate", default=True)
        self._cache_path: Path = Path(self.args.get("cache_path", str(CACHE_PATH)))
        self._cache_path_15m: Path = self._cache_path.parent / "energy_history_15m.csv"
        # Only a given setting counts: it is used for the main meter, whatever Home Assistant says about its unit.
        self._energy_unit: str | None = units.clean(self.args.get("energy_unit")) or None
        try:
            units.energy_factor(self._energy_unit)
        except units.UnsupportedUnit as exc:
            raise units.UnsupportedUnit(f"energy_unit: {exc}") from None
        self._timezone: str = resolve_timezone(self.args.get("timezone") or None, self.get_timezone(), _LOGGER)
        self._holiday_canton: str | None = self.args.get("holiday_canton") or None
        self._holiday_country: str = str(self.args.get("holiday_country", "CH")).upper()
        self._adaptive_retrain_threshold: float = float(self.args.get("adaptive_retrain_threshold", 2.0))
        # Optional sub-sensors: cumulative kWh meters (heat pump, dishwasher, etc.)
        # whose consumption is tracked as lag features to improve forecast accuracy.
        # Each item may be a plain entity_id string or a dict with "entity_id" and
        # optionally "program_sensor" for per-program energy profile learning.
        _raw_sub = settings.as_list(self.args.get("sub_energy_sensors"))
        self._sub_energy_sensors: list[str] = []
        self._program_sensors: dict[str, str] = {}  # energy_entity → program_entity
        for _item in _raw_sub:
            if isinstance(_item, str):
                self._sub_energy_sensors.append(_item)
            elif isinstance(_item, dict) and "entity_id" in _item:
                _eid = str(_item["entity_id"])
                self._sub_energy_sensors.append(_eid)
                if "program_sensor" in _item:
                    self._program_sensors[_eid] = str(_item["program_sensor"])
            else:
                _LOGGER.warning("sub_energy_sensors: unrecognized item %r — skipping", _item)
        self._baseline_included_sensors: list[str] = settings.entity_ids(self.args, "baseline_included_sensors")
        _sub_prefixes = {self._sub_sensor_prefix(e) for e in self._sub_energy_sensors}
        for _eid in self._baseline_included_sensors:
            if self._sub_sensor_prefix(_eid) not in _sub_prefixes:
                _LOGGER.warning("baseline_included_sensors: %s is not in sub_energy_sensors, so it has no effect", _eid)
        # Optional away / vacation mode entities:
        # away_mode_entity    — input_boolean whose "on" state marks a vacation period
        # away_return_entity  — input_datetime holding the expected return (for prediction only)
        self._away_mode_entity: str | None = self.args.get("away_mode_entity") or None
        self._away_return_entity: str | None = self.args.get("away_return_entity") or None
        # Optional presence sensors for occupancy feature:
        # presence_sensors    — list of HA person entities (e.g. person.alice, person.bob)
        #                       to count how many are home at each hour
        self._presence_sensors: list[str] = settings.entity_ids(self.args, "presence_sensors")
        # Optional solar PV + battery target correction sensors.
        # When configured, gross_kwh (grid import) is corrected to true household
        # consumption before training:
        #   total_consumption = grid_import − grid_export + solar_production
        #                       − battery_charge + battery_discharge
        self._solar_sensor: str | None = self.args.get("solar_production_sensor") or None
        self._grid_export_sensor: str | None = self.args.get("grid_export_sensor") or None
        self._battery_charge_sensor: str | None = self.args.get("battery_charge_sensor") or None
        self._battery_discharge_sensor: str | None = self.args.get("battery_discharge_sensor") or None
        # Anomaly detection: fire binary sensor when residual > sigma_threshold × std(residuals)
        self._anomaly_sigma_threshold: float = float(self.args.get("anomaly_sigma_threshold", 3.0))
        # SHAP feature importance: top-N features exposed as sensor attribute (0 = off)
        self._shap_top_n: int = int(self.args.get("shap_top_n", 5))
        # Model versioning: number of archived model snapshots to retain
        self._model_archive_count: int = int(self.args.get("model_archive_count", 3))
        # Daily GitHub-release update check (main-track users only; see _check_for_update_cb)
        self._update_check_enabled: bool = bool(self.args.get("update_check_enabled", True))

        # Live input capture: record exact model inputs for offline replay (off by default)
        self._capture_inputs: bool = bool(self.args.get("capture_inputs", False))
        self._retrain_running: bool = False

        # Daily Regime Clustering (Stage 4)
        self._enable_regimes: bool = bool(self.args.get("enable_regimes", False))
        self._regime_count: int = int(self.args.get("regime_count", 5))

        # Stage 2: Intent-Driven Thermal & DHW Modeling
        # climate_entities: list of HA climate entities (e.g. climate.living_room)
        # dhw_buffer_sensor: entity ID for DHW temperature sensor
        # heating_system_active_entity: binary sensor to verify "heating off" periods for Tau
        # climate_room_areas: optional {entity_id: m²} map for area-weighted thermal pressure
        self._climate_entities: list[str] = settings.entity_ids(self.args, "climate_entities")
        self._dhw_buffer_sensor: str | None = self.args.get("dhw_buffer_sensor") or None
        self._heating_active_entity: str | None = self.args.get("heating_system_active_entity") or None
        self._climate_room_areas: dict[str, float] = self._parse_room_areas(self.args.get("climate_room_areas") or {})
        # Optional manual override of the learned DAILY-MEAN thresholds (heating_season.py).
        # Both must be set; one alone is ignored so a stale single key can't pin half the rule.
        _temp_on = self.args.get("heating_temp_on")
        _temp_off = self.args.get("heating_temp_off")
        if (_temp_on is None) != (_temp_off is None):
            _LOGGER.warning(
                "heating_temp_on/heating_temp_off must be set together (daily-mean °C) — ignoring %s, "
                "thresholds will be learned from history",
                "heating_temp_on" if _temp_on is not None else "heating_temp_off",
            )
            _temp_on = _temp_off = None
        self._heating_temp_on_cfg: float | None = float(_temp_on) if _temp_on is not None else None
        self._heating_temp_off_cfg: float | None = float(_temp_off) if _temp_off is not None else None
        if _temp_on is not None and self._heating_temp_on_cfg > self._heating_temp_off_cfg:
            raise ValueError(
                f"heating_temp_on ({self._heating_temp_on_cfg}) must not be above "
                f"heating_temp_off ({self._heating_temp_off_cfg})"
            )
        self._heating_thresholds_path = Path(__file__).parent / "models" / "heating_thresholds.json"
        _saved = heating_season.load_thresholds(self._heating_thresholds_path)
        if _saved is not None and _saved.source == "config":
            # Saved while an override was set; the override counts only while it is in apps.yaml.
            _saved = heating_season.default_thresholds(_saved.label_source)
        self._heating_thresholds = heating_season.resolve_thresholds(
            self._heating_temp_on_cfg,
            self._heating_temp_off_cfg,
            _saved or heating_season.default_thresholds(),
        )
        self._heating_setpoint_on: float = float(self.args.get("heating_setpoint_on", 20.0))
        self._heating_setpoint_off: float = float(self.args.get("heating_setpoint_off", 12.0))

        # ── Physics model config (physics-ml-hybrid) ──────────────────────────
        physics_enabled = settings.physics_enabled(self.args)
        physics_raw = self.args.get("physics")
        if not isinstance(physics_raw, dict):
            physics_raw = {}

        default_physics_config = {
            "dhw_tank_temp_sensor": None,
            "heating_buffer_temp_sensor": None,
            "heating_sub_meter_sensor": None,  # entity_id of the space-heating-only kWh sub-meter (#92)
            "cop_formula": {"a": 2.5, "b": 0.07},
            "dhw_tank_volume_l": 200,
            "dhw_power_w": 4000,
            "heating_curve_points": [[-20, 55.5], [-5, 46.0], [5, 39.5], [20, 25.0]],
            "room_thermostats": [],
        }
        # A key left blank in YAML arrives as None and keeps its default.
        self._physics_config: dict = {
            **default_physics_config,
            **{k: v for k, v in physics_raw.items() if v is not None},
        }
        if isinstance(self._physics_config["cop_formula"], dict):
            self._physics_config["cop_formula"] = {
                **default_physics_config["cop_formula"],
                **{k: v for k, v in self._physics_config["cop_formula"].items() if v is not None},
            }

        room_therm_raw = settings.as_list(self._physics_config.get("room_thermostats"))
        self._room_thermostats: list[dict] = []
        for item in room_therm_raw:
            if not isinstance(item, dict) or "climate_entity" not in item or "temp_sensor" not in item:
                _LOGGER.warning(
                    f"room_thermostats: skipping invalid entry {item!r} — needs climate_entity and temp_sensor"
                )
                continue
            self._room_thermostats.append(
                {
                    "climate_entity": str(item["climate_entity"]),
                    "temp_sensor": str(item["temp_sensor"]),
                    "area_m2": _room_area_m2(item),
                }
            )
        self._physics_config["room_thermostats"] = self._room_thermostats

        self._physics_model: ThermalPhysicsModel | None = None
        if physics_enabled:
            physics_model_dir = Path(__file__).parent / "models"
            self._physics_model = ThermalPhysicsModel(physics_model_dir, self._physics_config)

        # Populated by _fetch_physics_sensor_histories() (once per training cycle). Initialized
        # here too so _update_sensors() can safely read them if it
        # ever fires before the first _retrain() completes.
        self._physics_heating_buffer_df: Any = None
        self._physics_dhw_tank_df: Any = None

        # Prediction history for adaptive retrain: {target_timestamp: predicted_kwh}.
        # Keep-first semantics so we track h≈24+ ahead predictions, not h=1.
        self._pred_history: dict[Any, float] = {}
        # Training time of the model behind each stored forecast: an early retrain judges only the current one.
        self._pred_trained: dict[Any, str] = {}
        # Served P10/P90 per target hour, kept alongside _pred_history (keep-first, 30d): {ts: (low, high)}
        self._band_history: dict[Any, tuple[float, float]] = {}
        self._actuals_history: dict[Any, float] = {}  # key: pd.Timestamp (floored 1h), rolling 30d actuals
        self._pred_history_unread: bool = False  # the saved file could not be read yet
        self._actuals_on_target_basis: bool = True  # False until legacy gross actuals are migrated (#117)
        self._last_band_log_key: tuple | None = None  # dedupe: (status, n_days) last logged at INFO
        self._actuals_migration_warned: frozenset = frozenset()  # dedupe: missing-prefix set already warned about
        self._last_adaptive_retrain: datetime = datetime.min

        # Dedup key set for excluded_ranges.csv WARNING escalation (ROADMAP #95) —
        # resets only on AppDaemon restart, so a still-active problem re-warns at
        # the next "system startup" instead of every hourly _update_sensors() call.
        self._excluded_range_warned: set = set()

        # Stage 4: cached inputs for scenario/what-if API
        self._cached_forecast_df: Any = None
        # Weather-provider outage handling: last good forecast frame and when it was published (tz-aware)
        self._last_good_weather_df: Any = None
        self._last_good_weather_at: Any = None
        self._weather_outage_mode: str | None = None  # outage mode last logged; WARNING on each change
        self._cached_live_temp: Any = None
        self._cached_recent_actuals: Any = None
        self._cached_sub_sensors: Any = None
        self._cached_away_series: Any = None
        self._cached_people_home: Any = None
        self._cached_heating_active_series: Any = None
        self._cached_heating_setpoints: tuple[float | None, float | None] = (None, None)
        self._cached_climate_recent: Any = None
        self._cached_dhw_recent: Any = None

        # Physics recalibrate_physics service: the fully-processed energy/weather data from the
        # most recent training cycle, cached so an operator-triggered recalibration doesn't need
        # to refetch history. None until the first _retrain() completes.
        self._cached_energy_df: Any = None
        self._cached_weather_df: Any = None
        self._cached_heating_active_df: Any = None  # (#92) cached alongside energy/weather for recalibrate_physics
        self._cached_ev_df: Any = None
        self._cached_away_df: Any = None
        self._cached_heating_sub_meter_df: Any = None

        self._scenario_mqtt_discovered: bool = False

        self._histories_pending = False  # some wait for the unit of their sensor
        self._retrain_first = False  # a history was converted: the model learned the old values
        self._validate_config()
        self._validate_sensor_types()

        model_dir = Path(__file__).parent / "models"
        self._ml_model = EnergyForecastModel(
            model_dir, model_archive_count=self._model_archive_count, timezone=self._timezone
        )
        self._forecast_available: bool | None = None  # what HA was last told
        self._forecast_timer: Any = None  # ends the forecast FORECAST_MAX_AGE_H after the last successful update
        self._last_publish: datetime | None = None
        self._retrain_failed_since: datetime | None = None  # first failure since the last success
        self._rolled_back_at: datetime | None = None
        # Before discovery and before the app goes online, so that no old forecast is shown in between.
        self._settle_histories()
        self._restore_forecast_state()
        if self._mqtt_discovery:
            self._cleanup_legacy_states()  # remove ghost set_state entities
            self._mqtt_publish_all_discovery()
            self._retire_physics_sensors()
            self._mqtt_publish_availability("online")
        self._seed_adaptive_cooldown()
        self._lock = threading.Lock()
        self._ev_last_known_hour: Any = None  # last hour with a numeric wallbox state (_ev_covered_until)
        self._unconfirmed_health: tuple[str, ...] | None = None  # sent once without a result from AppDaemon
        self._reported_health: tuple[str, ...] | None = None  # problems HA was last told about; None = never
        self._damaged_files: list[str] = []  # since the start of the app
        self._damage_sends_left: int = 0
        self._retrain_timer: Any = None  # the next try after a failed retrain
        self._retrain_problem: tuple[RetrainResult, str] | None = None
        self._retrain_problem_sent: list[RetrainResult] = []  # HA was told; at most one update
        self._retrain_success_seen = False  # since the start of the app

        if self._mqtt_discovery:
            _listen_mqtt(self)
        self.listen_event(self._retrain_cb, "RELOAD_ENERGY_MODEL")
        self.listen_event(self._rollback_model_cb, "energy_forecast_rollback_model")
        self.register_service("energy_forecast/get_scenario", self._get_scenario_cb)
        if self._physics_model is not None:
            self.register_service("energy_forecast/recalibrate_physics", self._recalibrate_physics_cb)
            self.register_service("energy_forecast/set_dhw_schedule", self._set_dhw_schedule_cb)

        self._check_setup()
        self._check_units()
        if not self._forecast_available:
            self._publish_unavailable()
        self.run_in(self._maybe_startup_retrain, 10)
        self.run_every(self._retrain_cb, f"now+{RETRAIN_INTERVAL_S + 10}", RETRAIN_INTERVAL_S)
        self.run_in(self._update_cb, 130)
        self.run_hourly(self._update_cb, time(0, 1, 0))
        if self._update_check_enabled:
            self.run_daily(self._check_for_update_cb, time(9, 0, 0))

        _LOGGER.info(
            "HA Energy Forecast ready. EV threshold: %s kWh/h, charger: %s kW",
            self._ev_threshold,
            self._ev_charger_kw,
        )

        self._load_pred_history()

    # ── Config validation ─────────────────────────────────────────────────────

    def _validate_config(self) -> None:
        """Validate configuration values at startup; raises ValueError on bad input."""
        if not (-90 <= self._lat <= 90):
            raise ValueError("latitude must be between -90 and 90")
        if not (-180 <= self._lon <= 180):
            raise ValueError("longitude must be between -180 and 180")
        if not self._weight_halflife >= 0:  # 0 turns the weighting off
            raise ValueError(f"weight_halflife_days must be 0 or more, got {self._weight_halflife}")
        if self._ev_threshold <= 0:
            raise ValueError(f"ev_charging_threshold_kwh must be positive, got {self._ev_threshold}")
        if self._ev_charger_kw <= 0:
            raise ValueError(f"ev_charger_kw must be positive, got {self._ev_charger_kw}")
        if self._adaptive_retrain_threshold < 0:
            raise ValueError(f"adaptive_retrain_threshold must be ≥ 0, got {self._adaptive_retrain_threshold}")
        if self._anomaly_sigma_threshold <= 0:
            raise ValueError(f"anomaly_sigma_threshold must be > 0, got {self._anomaly_sigma_threshold}")
        if self._shap_top_n < 0:
            raise ValueError(f"shap_top_n must be >= 0, got {self._shap_top_n}")
        if self._model_archive_count < 0:
            raise ValueError(f"model_archive_count must be >= 0, got {self._model_archive_count}")
        if self._ev_threshold >= self._ev_charger_kw:
            _LOGGER.warning(
                "ev_charging_threshold_kwh (%s) is ≥ ev_charger_kw (%s). "
                "EV sessions may not be detected correctly — "
                "lower the threshold or raise ev_charger_kw.",
                self._ev_threshold,
                self._ev_charger_kw,
            )
        if self._solar_sensor and not self._grid_export_sensor:
            _LOGGER.warning(
                "solar_production_sensor is set but grid_export_sensor is not — "
                "surplus solar exported to the grid will inflate the training target. "
                "Add grid_export_sensor for accurate consumption correction."
            )
        if self._mqtt_discovery:
            if not self._mqtt_namespace:
                raise ValueError("mqtt_namespace must be a non-empty string when mqtt_discovery is True")
            if not self._mqtt_discovery_prefix:
                raise ValueError("mqtt_discovery_prefix must be a non-empty string when mqtt_discovery is True")
        _LOGGER.info(
            "Config validated — timezone=%s, "
            "holiday_country=%s, weight_halflife=%sd, baseline_mode=%s, "
            "drop_feature_groups=%s, regime_temp_gate=%s, "
            "ev_threshold=%s kWh/h, ev_charger=%s kW, sub_energy_sensors=%s, "
            "anomaly_sigma_threshold=%s, shap_top_n=%s, mqtt_discovery=%s",
            self._timezone,
            self._holiday_country,
            self._weight_halflife,
            self._baseline_mode,
            self._drop_feature_groups,
            self._regime_temp_gate,
            self._ev_threshold,
            self._ev_charger_kw,
            len(self._sub_energy_sensors),
            self._anomaly_sigma_threshold,
            self._shap_top_n,
            self._mqtt_discovery,
        )

    def _sensor_roles(self) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
        """(entity, setting) of every energy meter and of every temperature sensor the app reads."""
        energy_roles: list[tuple[str, str]] = [(self._energy_sensor, "energy_sensor")]
        if self._ev_charging_sensor:
            energy_roles.append((self._ev_charging_sensor, "ev_charging_sensor"))
        for sensor in self._sub_energy_sensors:
            energy_roles.append((sensor, "sub_energy_sensors"))
        if self._solar_sensor:
            energy_roles.append((self._solar_sensor, "solar_production_sensor"))
        if self._grid_export_sensor:
            energy_roles.append((self._grid_export_sensor, "grid_export_sensor"))
        if self._battery_charge_sensor:
            energy_roles.append((self._battery_charge_sensor, "battery_charge_sensor"))
        if self._battery_discharge_sensor:
            energy_roles.append((self._battery_discharge_sensor, "battery_discharge_sensor"))

        temperature_roles: list[tuple[str, str]] = []
        if self._outdoor_sensor:
            temperature_roles.append((self._outdoor_sensor, "outdoor_temp_sensor"))
        if self._dhw_buffer_sensor:
            temperature_roles.append((self._dhw_buffer_sensor, "dhw_buffer_sensor"))
        if self._physics_config.get("dhw_tank_temp_sensor"):
            temperature_roles.append((self._physics_config["dhw_tank_temp_sensor"], "physics.dhw_tank_temp_sensor"))
        if self._physics_config.get("heating_buffer_temp_sensor"):
            temperature_roles.append(
                (self._physics_config["heating_buffer_temp_sensor"], "physics.heating_buffer_temp_sensor")
            )
        return energy_roles, temperature_roles

    def _check_units(self) -> bool:
        """Look for units that cannot be converted, and show them in the setup status.

        False if the energy meter, solar, grid export or battery is affected: consumption is calculated from
        them, so there is no training and no forecast. Any other such sensor is left out by its reader.
        """
        energy_roles, temperature_roles = self._sensor_roles()
        checks = [(entity_id, units.energy_factor) for entity_id, _ in energy_roles]
        checks += [(entity_id, lambda unit: units.to_celsius(0.0, unit)) for entity_id, _ in temperature_roles]
        found: dict[str, str] = {}
        for entity_id, check in checks:
            if entity_id == self._energy_sensor and self._energy_unit:
                continue  # the setting is used instead
            try:
                unit = self.get_state(entity_id, attribute="unit_of_measurement")
            except Exception as exc:  # noqa: BLE001 — not a statement about the unit
                _LOGGER.debug("Unit of %s not checked: %s", entity_id, exc)
                continue
            try:
                check(unit)
            except units.UnsupportedUnit:
                found[entity_id] = units.clean(unit)
        if found != self._unsupported_units:
            self._unsupported_units = found
            if found:
                _LOGGER.warning("Units that cannot be converted: %s", self._unsupported_text())
            self._publish_setup_status()
        main = {
            self._energy_sensor,
            self._solar_sensor,
            self._grid_export_sensor,
            self._battery_charge_sensor,
            self._battery_discharge_sensor,
        }
        if not main & found.keys():
            return True
        if self._forecast_available is not False:
            self._set_forecast_available(False)
        return False

    def _units_path(self) -> Path:
        return self._cache_path.parent / "units.json"

    def _histories(self) -> list[history_units.History]:
        """Every stored history with a unit, and the sensor it comes from."""
        folder, energy = self._cache_path.parent, []
        if not self._energy_unit:  # with the setting, older versions converted the main meter too
            energy += [
                (self._energy_sensor, self._cache_path, "gross_kwh", MAX_HOURLY_KWH),
                (self._energy_sensor, self._cache_path_15m, "gross_kwh", MAX_15MIN_KWH),
            ]
        for sensor, name in (
            (self._solar_sensor, "solar_production.csv"),
            (self._grid_export_sensor, "grid_export.csv"),
            (self._battery_charge_sensor, "battery_charge.csv"),
            (self._battery_discharge_sensor, "battery_discharge.csv"),
        ):
            energy.append((sensor, folder / name, "kwh", MAX_HOURLY_KWH))
        if self._ev_charging_sensor:
            energy.append((self._ev_charging_sensor, self._ev_charging_cache_path(), "kwh", MAX_HOURLY_KWH))
        energy += [(s, self._sub_sensor_cache_path(s), "kwh", MAX_HOURLY_KWH) for s in self._sub_energy_sensors]
        found = [
            history_units.History(
                path, sensor, "energy", (column,), limit, text_cols=("program",) if column == "kwh" else ()
            )
            for sensor, path, column, limit in energy
            if sensor
        ]
        for sensor, prefix, column in (
            (self._dhw_buffer_sensor, "dhw", "buffer_temp"),
            (self._physics_config.get("dhw_tank_temp_sensor"), "physics_dhw_tank", "buffer_temp"),
            (self._physics_config.get("heating_buffer_temp_sensor"), "physics_heating_buffer", "heating_buffer_temp"),
        ):
            if sensor:
                path = self._generic_sensor_cache_path(sensor, prefix=prefix)
                found.append(history_units.History(path, sensor, "temperature", (column,)))
        for entity_id in self._climate_entities:
            path, columns = self._climate_cache_path(entity_id), ("current_temp", "setpoint")
            extra = ("heating_power_request",)
            found.append(history_units.History(path, entity_id, "temperature", columns, optional_cols=extra))
        return found

    def _unit_of_history(self, history: history_units.History) -> str | None:
        """The unit its sensor reports, "" if it has none, None if Home Assistant does not say (yet)."""
        if history.entity_id in self._climate_entities:
            return ha_data.climate_unit(self) or None
        try:
            full = self.get_state(history.entity_id, attribute="all")
        except Exception:  # noqa: BLE001
            return None
        if not isinstance(full, dict):
            return None
        unit = units.clean((full.get("attributes") or {}).get("unit_of_measurement"))
        return unit or (None if full.get("state") in (None, "unavailable", "unknown") else "")

    def _settle_histories(self, *, plan_retrain: bool = False) -> None:
        """Convert histories that an older version stored in another unit; a new model must follow. Never raises."""
        path = self._units_path()
        try:
            changed, self._histories_pending = history_units.settle(
                self._histories(), path, self._unit_of_history, self._timezone, datetime.now(UTC)
            )
            self._retrain_first = bool(changed) or history_units.retrain_needed(path)
            if not changed:
                return
            if plan_retrain:
                if self._retrain_timer is not None:
                    self.cancel_timer(self._retrain_timer)
                self._retrain_timer = self.run_in(self._retry_retrain_cb, 1)
            self.call_service(
                "persistent_notification/create",
                title="HA Energy Forecast: histories converted",
                message="Older versions did not convert the units of all sensors. Changed now:\n"
                + "\n".join(f"- {line}" for line in changed)
                + "\nThe forecast comes back after a new model is trained.",
                notification_id=UNITS_NOTIFICATION_ID,
            )
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("Units of the stored histories not checked: %s", exc, exc_info=True)

    def _unsupported_text(self) -> str:
        return ", ".join(f"{entity_id} ({unit})" for entity_id, unit in self._unsupported_units.items())

    def _validate_sensor_types(self) -> None:
        """Warn at startup if configured sensors look like the wrong HA sensor type.

        Compares each entity's live unit_of_measurement/state_class attributes
        against what its role expects (e.g. energy_sensor must be a cumulative
        kWh meter, not an instantaneous power sensor). Catches the "power sensor
        configured where an energy sensor is required" mistake reported in
        GitHub discussion #15, which silently corrupts training data via diff().
        Warnings only — never blocks startup, since HA attributes may be
        temporarily unavailable at boot.
        """
        energy_roles, temperature_roles = self._sensor_roles()
        for rt in self._room_thermostats:
            temperature_roles.append((rt["temp_sensor"], "room_thermostats[].temp_sensor"))

        for entity_id, role in energy_roles:
            EnergyForecast._warn_on_sensor_mismatch(self, entity_id, role, _describe_energy_mismatch)
        for entity_id, role in temperature_roles:
            EnergyForecast._warn_on_sensor_mismatch(self, entity_id, role, _describe_temperature_mismatch)

    def _warn_on_sensor_mismatch(self, entity_id: str, role: str, describe) -> None:
        try:
            state_obj = self.get_state(entity_id, attribute="all")
        except Exception as exc:  # noqa: BLE001 — must never block startup
            _LOGGER.debug("Sensor type check skipped for %s (%s): %s", entity_id, role, exc)
            return
        if not isinstance(state_obj, dict):
            return
        attrs = state_obj.get("attributes") or {}
        reason = describe(attrs.get("unit_of_measurement"), attrs.get("state_class"))
        if reason:
            _LOGGER.warning(
                "%s (%s) may be misconfigured: %s. Verify the entity_id in apps.yaml.",
                entity_id,
                role,
                reason,
            )

    # ── Setup checker ─────────────────────────────────────────────────────────

    def _check_setup(self) -> None:
        """Publish sensor.energy_forecast_setup_status with import diagnostics.

        State is "ok" when all required packages are importable and all units can be
        converted.  If a package is missing the state is "missing_packages" and the
        attributes list which ones failed, so users can diagnose install issues from
        HA dev tools without reading AppDaemon logs.
        """
        missing = _missing_packages()
        if missing:
            _LOGGER.warning(
                "Setup check: missing packages — %s. Install them via AppDaemon add-on configuration.",
                missing,
            )
        self._missing_packages = missing
        self._publish_setup_status()

    def _setup_status(self) -> tuple[str, dict[str, str]]:
        """State of the setup sensor and the unsupported units; a missing package comes first."""
        if self._missing_packages:
            return "missing_packages", self._unsupported_units
        return ("unsupported_unit" if self._unsupported_units else "ok"), self._unsupported_units

    def _publish_setup_status(self) -> None:
        state, unsupported = self._setup_status()
        details = {"missing_packages": self._missing_packages, "unsupported_units": unsupported}
        try:
            if self._mqtt_discovery:
                self._mqtt_set_sensor_raw("energy_forecast_setup_status", state)
                self._mqtt_publish_sensor_attributes("energy_forecast_setup_status", details)
            else:
                self.set_state(
                    "sensor.energy_forecast_setup_status",
                    state=state,
                    attributes={
                        "friendly_name": "Energy Forecast Setup Status",
                        "unique_id": "energy_forecast_setup_status",
                        **details,
                        "icon": "mdi:check-circle" if state == "ok" else "mdi:alert-circle",
                    },
                    replace=True,
                )
        except (AttributeError, TypeError, RuntimeError) as exc:
            _LOGGER.warning("Could not publish setup status sensor: %s", exc)

    # ── Sub-sensor helpers ────────────────────────────────────────────────────

    def _sub_sensor_prefix(self, entity_id: str) -> str:
        """Return the feature-column prefix for a sub-energy sensor entity_id."""
        sanitized = entity_id.split(".", 1)[-1].replace(".", "_")
        return f"sub_{sanitized}"

    def _sub_sensor_cache_path(self, entity_id: str) -> Path:
        """Return the CSV cache path for a sub-energy sensor."""
        sanitized = entity_id.split(".", 1)[-1].replace(".", "_")
        return self._cache_path.parent / f"sub_{sanitized}.csv"

    def _subtract_only_dict(self, sub_dict: dict) -> dict:
        """Return sub_dict filtered to sensors not in baseline_included_sensors.

        Sensors listed in baseline_included_sensors stay in the training target
        (the main model predicts them via thermal/weather features). Only the
        remaining sensors are subtracted from the baseline.
        """
        if not self._baseline_included_sensors:
            return sub_dict
        included = {self._sub_sensor_prefix(e) for e in self._baseline_included_sensors}
        return {k: v for k, v in sub_dict.items() if k not in included}

    def _climate_cache_path(self, entity_id: str) -> Path:
        """Return the CSV cache path for a climate entity (setpoints/temp)."""
        sanitized = entity_id.split(".", 1)[-1].replace(".", "_")
        return self._cache_path.parent / f"climate_{sanitized}.csv"

    def _generic_sensor_cache_path(self, entity_id: str, prefix: str = "sensor") -> Path:
        """Return the CSV cache path for a generic absolute sensor."""
        sanitized = entity_id.split(".", 1)[-1].replace(".", "_")
        return self._cache_path.parent / f"{prefix}_{sanitized}.csv"

    def _ev_charging_cache_path(self) -> Path:
        sanitized = self._ev_charging_sensor.split(".", 1)[-1].replace(".", "_")
        return self._cache_path.parent / f"ev_{sanitized}.csv"

    # ── MQTT Discovery ────────────────────────────────────────────────────────

    def _mqtt_send(self, topic: str, payload: str, retain: bool = True) -> bool:
        """Publish one message and remember the last one of each topic for _mqtt_resend().

        True if AppDaemon confirms that the broker connection took it; not every version tells.
        """
        if payload:
            self._mqtt_last[topic] = (payload, retain)
        result = self.call_service(
            "mqtt/publish", topic=topic, payload=payload, retain=retain, namespace=self._mqtt_namespace
        )
        try:
            return bool(result[0] == 0)  # the MQTT library's (result code, message number)
        except (TypeError, LookupError):
            return False

    def _mqtt_subscribe_status(self) -> None:
        try:
            self.call_service(
                "mqtt/subscribe", topic=f"{self._mqtt_discovery_prefix}/status", namespace=self._mqtt_namespace
            )
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("MQTT subscription to the Home Assistant status failed: %s", exc)

    def _mqtt_event_cb(self, event_name: Any = None, data: Any = None, *args: Any, **kwargs: Any) -> None:
        """Home Assistant came online, or AppDaemon reconnected to the broker: both may have lost our messages."""
        data = data or {}
        if data.get("state") == "Connected":
            self._mqtt_subscribe_status()  # not kept by the plugin if the broker was down at that time
        elif data.get("topic") != f"{self._mqtt_discovery_prefix}/status" or data.get("payload") != "online":
            return
        if self._mqtt_resend_timer is not None:
            return
        now = _utc_now()
        wait = 0.0 if self._mqtt_resent_at is None else 60 - (now - self._mqtt_resent_at).total_seconds()
        if 0 < wait <= 60:
            self._mqtt_resend_timer = self.run_in(self._mqtt_resend, wait)
        else:
            self._mqtt_resend()

    def _mqtt_resend_soon(self) -> None:
        """Send all again after a discovery: Home Assistant listens to a new entity only a moment later."""
        if self._mqtt_resend_timer is None:
            self._mqtt_resend_timer = self.run_in(self._mqtt_resend, 10)

    def _mqtt_resend(self, kwargs: dict | None = None) -> None:
        """Send discovery, availability, and the last values again; an expired forecast stays away."""
        self._mqtt_resend_timer = None
        self._mqtt_resent_at = _utc_now()
        for topic, (payload, retain) in list(self._mqtt_last.items()):
            if not retain and not self._forecast_available:
                continue  # only forecast values are not retained
            try:
                self._mqtt_send(topic, payload, retain)
            except Exception as exc:  # noqa: BLE001
                _LOGGER.warning("MQTT publish failed for %s: %s", topic, exc)

    def _build_sensor_discovery_payload(
        self,
        unique_id: str,
        friendly_name: str,
        unit: str | None,
        icon: str,
        device_class: str | None,
        state_class: str | None,
        json_attributes_topic: str | None = None,
    ) -> dict:
        """Return the HA MQTT Discovery config dict for a single sensor."""
        payload: dict = {
            "name": friendly_name,
            "unique_id": unique_id,
            **_default_id(unique_id),
            "state_topic": f"{self._mqtt_discovery_prefix}/energy_forecast/sensor/{unique_id}/state",
            "availability_topic": f"{self._mqtt_discovery_prefix}/energy_forecast/availability",
            "unit_of_measurement": unit,
            "icon": icon,
            "device": {
                "identifiers": ["ha_energy_forecast"],
                "name": "HA Energy Forecast",
                "model": "AppDaemon App",
                "sw_version": __version__,
            },
        }
        if unit is None:  # timestamp sensors carry no unit ("" is kept: Setup Status relies on it)
            del payload["unit_of_measurement"]
        if device_class is not None:
            payload["device_class"] = device_class
        if state_class is not None:
            payload["state_class"] = state_class
        if json_attributes_topic is not None:
            payload["json_attributes_topic"] = json_attributes_topic
        if unique_id in FORECAST_ENTITIES:
            payload["availability"] = [
                {"topic": payload.pop("availability_topic")},
                {"topic": f"{self._mqtt_discovery_prefix}/energy_forecast/forecast/availability"},
            ]
            payload["availability_mode"] = "all"
            payload["expire_after"] = _FORECAST_EXPIRE_AFTER_S
        return payload

    def _build_binary_sensor_discovery_payload(
        self,
        unique_id: str,
        friendly_name: str,
        icon: str,
        device_class: str | None,
        json_attributes_topic: str | None = None,
    ) -> dict:
        """Return the HA MQTT Discovery config dict for a single binary sensor."""
        payload: dict = {
            "name": friendly_name,
            "unique_id": unique_id,
            **_default_id(unique_id),
            "state_topic": f"{self._mqtt_discovery_prefix}/energy_forecast/binary_sensor/{unique_id}/state",
            "availability_topic": f"{self._mqtt_discovery_prefix}/energy_forecast/availability",
            "payload_on": "ON",
            "payload_off": "OFF",
            "icon": icon,
            "device": {
                "identifiers": ["ha_energy_forecast"],
                "name": "HA Energy Forecast",
                "model": "AppDaemon App",
                "sw_version": __version__,
            },
        }
        if device_class is not None:
            payload["device_class"] = device_class
        if json_attributes_topic is not None:
            payload["json_attributes_topic"] = json_attributes_topic
        return payload

    def _mqtt_publish_binary_sensor_discovery(
        self,
        unique_id: str,
        friendly_name: str,
        icon: str,
        device_class: str | None,
        json_attributes_topic: str | None = None,
    ) -> None:
        """Publish a retained MQTT Discovery config payload for one binary sensor."""
        try:
            payload = self._build_binary_sensor_discovery_payload(
                unique_id,
                friendly_name,
                icon,
                device_class,
                json_attributes_topic=json_attributes_topic,
            )
            topic = f"{self._mqtt_discovery_prefix}/binary_sensor/{unique_id}/config"
            self._mqtt_send(topic, json.dumps(payload))
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("MQTT binary sensor discovery publish failed for %s: %s", unique_id, exc)

    def _mqtt_publish_discovery(
        self,
        unique_id: str,
        friendly_name: str,
        unit: str | None,
        icon: str,
        device_class: str | None,
        state_class: str | None,
        json_attributes_topic: str | None = None,
    ) -> None:
        """Publish a retained MQTT Discovery config payload for one sensor."""
        try:
            payload = self._build_sensor_discovery_payload(
                unique_id,
                friendly_name,
                unit,
                icon,
                device_class,
                state_class,
                json_attributes_topic=json_attributes_topic,
            )
            topic = f"{self._mqtt_discovery_prefix}/sensor/{unique_id}/config"
            self._mqtt_send(topic, json.dumps(payload))
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("MQTT discovery publish failed for %s: %s", unique_id, exc)

    def _retire_physics_sensors(self) -> None:
        """Clear retained discovery configs of the retired physics diagnostic sensors.

        An empty retained payload on a discovery config topic makes HA remove the entity.
        Failures are logged, never raised.
        """
        for unique_id in ("energy_forecast_physics_base_today", "energy_forecast_ml_adjustment_today"):
            try:
                self._mqtt_send(f"{self._mqtt_discovery_prefix}/sensor/{unique_id}/config", "")
            except Exception as exc:  # noqa: BLE001
                _LOGGER.warning("MQTT retire publish failed for %s: %s", unique_id, exc)

    def _mqtt_set_sensor(self, unique_id: str, value: Any) -> None:
        """Publish a numeric sensor state to the MQTT state topic; a missing value as "None" (HA: unknown).

        Forecasts are not retained: Home Assistant would restart expire_after with every retained message
        it receives again after a restart, and show an old forecast as current.
        """
        try:
            val = _num_or_none(value)
            topic = f"{self._mqtt_discovery_prefix}/energy_forecast/sensor/{unique_id}/state"
            self._mqtt_send(topic, str(val), retain=unique_id not in FORECAST_ENTITIES)
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("MQTT state publish failed for %s: %s", unique_id, exc)

    def _mqtt_set_sensor_raw(self, unique_id: str, value_str: str) -> None:
        """Publish a verbatim string payload to the MQTT state topic."""
        try:
            topic = f"{self._mqtt_discovery_prefix}/energy_forecast/sensor/{unique_id}/state"
            self._mqtt_send(topic, value_str, retain=unique_id not in FORECAST_ENTITIES)
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("MQTT raw state publish failed for %s: %s", unique_id, exc)

    def _mqtt_publish_sensor_attributes(self, unique_id: str, attrs: dict, category: str = "sensor") -> None:
        """Publish a JSON attributes dict to the sensor's json_attributes_topic (retained)."""
        try:
            topic = f"{self._mqtt_discovery_prefix}/energy_forecast/{category}/{unique_id}/attributes"
            self._mqtt_send(topic, json.dumps(attrs))
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("MQTT attributes publish failed for %s: %s", unique_id, exc)

    def _mqtt_publish_availability(self, payload: str, scope: str = "") -> None:
        """Publish 'online' or 'offline' for the app, or with scope "forecast/" for the forecast entities."""
        try:
            topic = f"{self._mqtt_discovery_prefix}/energy_forecast/{scope}availability"
            self._mqtt_send(topic, payload)
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("MQTT availability publish failed: %s", exc)

    def _mqtt_publish_all_discovery(self) -> None:
        """Publish discovery configs for all non-conditional sensors at init."""
        # Setup status
        self._mqtt_publish_discovery(
            "energy_forecast_setup_status",
            "Setup Status",
            "",
            "mdi:check-circle",
            None,
            None,
            json_attributes_topic=(
                f"{self._mqtt_discovery_prefix}/energy_forecast/sensor/energy_forecast_setup_status/attributes"
            ),
        )
        # Forecast totals
        for key, label in [
            ("next_1h", "Next 1h"),
            ("next_3h", "Next 3h"),
            ("today", "Today"),
            ("tomorrow", "Tomorrow"),
        ]:
            attrs_topic = (
                f"{self._mqtt_discovery_prefix}/energy_forecast/sensor/energy_forecast_today/attributes"
                if key == "today"
                else None
            )
            self._mqtt_publish_discovery(
                f"energy_forecast_{key}",
                label,
                "kWh",
                "mdi:lightning-bolt",
                None,
                "measurement",
                json_attributes_topic=attrs_topic,
            )
        # Hourly forecast: timestamp state, records in attributes.
        self._mqtt_publish_discovery(
            "energy_forecast_hourly",
            "Hourly",
            None,
            "mdi:chart-timeline-variant",
            "timestamp",
            None,
            json_attributes_topic=f"{self._mqtt_discovery_prefix}/energy_forecast/sensor/energy_forecast_hourly/attributes",
        )
        # 3h blocks — today and tomorrow, 8 slots each (P50 only; P10/P90 registered lazily on first interval publish)
        for day in ("today", "tomorrow"):
            for h in range(0, 24, 3):
                slot = f"{h:02d}_{h + 3:02d}"
                h_start, h_end = f"{h:02d}", f"{h + 3:02d}"
                self._mqtt_publish_discovery(
                    f"energy_forecast_{day}_{slot}",
                    f"{day.title()} {h_start}:00–{h_end}:00",
                    "kWh",
                    "mdi:calendar-clock",
                    None,
                    "measurement",
                )
        # EV actuals — today's sum starts again at midnight; yesterday's is not a counter, so it has no state class
        for day, state_class in (("today", "total_increasing"), ("yesterday", None)):
            self._mqtt_publish_discovery(
                f"energy_forecast_ev_{day}",
                f"EV Charging Detected {day.title()}",
                "kWh",
                "mdi:car-electric",
                "energy",
                state_class,
            )
        # Model MAE
        self._mqtt_publish_discovery(
            "energy_forecast_model_mae",
            "Model MAE",
            "kWh",
            "mdi:chart-bell-curve-cumulative",
            None,
            "measurement",
        )
        # Rolling MAE sensors (#41)
        for uid, name in [
            ("energy_forecast_mae_7d", "Energy Forecast MAE 7d"),
            ("energy_forecast_mae_30d", "Energy Forecast MAE 30d"),
        ]:
            self._mqtt_publish_discovery(uid, name, "kWh", "mdi:chart-bell-curve-cumulative", None, "measurement")
        # Relative MAE sensors (#54)
        for uid, name in [
            ("energy_forecast_relative_mae_7d", "Energy Forecast Relative MAE 7d"),
            ("energy_forecast_relative_mae_30d", "Energy Forecast Relative MAE 30d"),
        ]:
            self._mqtt_publish_discovery(uid, name, "%", "mdi:percent", None, "measurement")
        # Block / daily accuracy sensors (#114)
        for _w in ("7d", "30d"):
            for uid, name, icon in [
                (f"energy_forecast_block_mae_{_w}", f"Energy Forecast Block MAE {_w}", "mdi:chart-timeline-variant"),
                (f"energy_forecast_daily_bias_{_w}", f"Energy Forecast Daily Bias {_w}", "mdi:scale-unbalanced"),
            ]:
                self._mqtt_publish_discovery(
                    uid,
                    name,
                    "kWh",
                    icon,
                    None,
                    "measurement",
                    json_attributes_topic=f"{self._mqtt_discovery_prefix}/energy_forecast/sensor/{uid}/attributes",
                )
        # Anomaly detection sensor (#39)
        _anomaly_attrs_topic = (
            f"{self._mqtt_discovery_prefix}/energy_forecast"
            f"/binary_sensor/energy_forecast_unusual_consumption/attributes"
        )
        self._mqtt_publish_binary_sensor_discovery(
            "energy_forecast_unusual_consumption",
            "Unusual Consumption",
            "mdi:alert-circle-outline",
            "problem",
            json_attributes_topic=_anomaly_attrs_topic,
        )
        # Thermal pressure (for HP optimiser)
        _tp_attrs_topic = (
            f"{self._mqtt_discovery_prefix}/energy_forecast/sensor/energy_forecast_thermal_pressure_net/attributes"
        )
        self._mqtt_publish_discovery(
            "energy_forecast_thermal_pressure_net",
            "Thermal Pressure (net)",
            "°C",
            "mdi:thermometer",
            None,
            "measurement",
            json_attributes_topic=_tp_attrs_topic,
        )
        if self._mqtt_intervals_discovered:  # seen in an earlier run
            self._mqtt_publish_band_discovery()

    def _mqtt_publish_band_discovery(self) -> None:
        """Publish discovery configs for the P10/P90 entities."""
        for key, label in [("next_3h", "Next 3h"), ("today", "Today"), ("tomorrow", "Tomorrow")]:
            self._mqtt_publish_discovery(
                f"energy_forecast_{key}_low",
                f"{label} Low (10th pct)",
                "kWh",
                "mdi:arrow-down-bold",
                None,
                "measurement",
            )
            self._mqtt_publish_discovery(
                f"energy_forecast_{key}_high",
                f"{label} High (90th pct)",
                "kWh",
                "mdi:arrow-up-bold",
                None,
                "measurement",
            )
        for day in ("today", "tomorrow"):
            for h in range(0, 24, 3):
                slot = f"{h:02d}_{h + 3:02d}"
                h_start, h_end = f"{h:02d}", f"{h + 3:02d}"
                self._mqtt_publish_discovery(
                    f"energy_forecast_{day}_{slot}_10th_pct",
                    f"{day.title()} {h_start}:00–{h_end}:00 P10",
                    "kWh",
                    "mdi:calendar-clock",
                    None,
                    "measurement",
                )
                self._mqtt_publish_discovery(
                    f"energy_forecast_{day}_{slot}_90th_pct",
                    f"{day.title()} {h_start}:00–{h_end}:00 P90",
                    "kWh",
                    "mdi:calendar-clock",
                    None,
                    "measurement",
                )

    # ── Availability of the forecast ──────────────────────────────────────────

    def _forecast_state_path(self) -> Path:
        return self._cache_path.parent / "forecast_state.json"

    def _update_forecast_state(self, **changes: Any) -> None:
        """Save what the next start needs to know; a failure is logged and costs at most one alert."""
        path = self._forecast_state_path()
        try:
            with storage.file_lock(path):
                storage.write_json({**storage.read_json(path, {}), **changes}, path)
        except (OSError, storage.StorageUnreadable, storage.StorageLocked) as exc:
            _LOGGER.warning("Forecast state not saved: %s", exc)

    def _restore_forecast_state(self) -> None:
        """At a start, keep the forecast of the last run for the rest of its 3 h, or make it unavailable."""
        try:
            saved = storage.read_json(self._forecast_state_path(), {})
        except storage.StorageUnreadable as exc:
            _LOGGER.warning("Forecast state not loaded: %s", exc)
            saved = {}
        self._last_publish = _saved_time(saved, "last_publish")
        self._retrain_failed_since = _saved_time(saved, "retrain_failed_since")
        self._rolled_back_at = _saved_time(saved, "rolled_back_at")
        self._mqtt_intervals_discovered = saved.get("bands") is True
        age = self._forecast_age_s()
        current = (
            self._ml_model.model is not None
            and not self._retrain_first
            and age is not None
            and 0 <= age < _FORECAST_MAX_AGE_S
        )
        self._set_forecast_available(current)
        if self._mqtt_discovery and saved.get("retained_cleared") is not True:
            self._mqtt_clear_retained_forecasts()
        if current:
            self._start_forecast_timer(_FORECAST_MAX_AGE_S - age)

    def _mqtt_clear_retained_forecasts(self) -> None:
        """Remove the states that older versions retained: the broker would send them as if they were new.

        Done once, because an empty message also makes a sensor lose its value until the next update.
        """
        done = True
        for unique_id in FORECAST_ENTITIES:
            try:
                done &= self._mqtt_send(f"{self._mqtt_discovery_prefix}/energy_forecast/sensor/{unique_id}/state", "")
            except Exception as exc:  # noqa: BLE001
                done = False
                _LOGGER.warning("MQTT clear publish failed for %s: %s", unique_id, exc)
        if done:
            self._update_forecast_state(retained_cleared=True)

    def _forecast_age_s(self) -> float | None:
        """Seconds since the last successful update; None if there was none."""
        return None if self._last_publish is None else (_utc_now() - self._last_publish).total_seconds()

    def _forecast_published(self) -> None:
        """After a successful update: the forecast is available, and ends in 3 h if no other one follows."""
        self._last_publish = _utc_now()
        self._set_forecast_available(True)
        self._start_forecast_timer(_FORECAST_MAX_AGE_S)
        self._update_forecast_state(last_publish=self._last_publish.isoformat())

    def _start_forecast_timer(self, delay_s: float) -> None:
        if self._forecast_timer is not None:
            self.cancel_timer(self._forecast_timer)
        self._forecast_timer = self.run_in(self._forecast_expired_cb, delay_s)

    def _forecast_expired_cb(self, kwargs: dict) -> None:
        age = self._forecast_age_s()
        if age is not None and age < _FORECAST_MAX_AGE_S - 60:
            return  # an update succeeded while this call was waiting
        self._forecast_timer = None
        _LOGGER.warning("No successful update for %d h — the forecast entities are unavailable.", FORECAST_MAX_AGE_H)
        self._set_forecast_available(False)

    def _set_forecast_available(self, ok: bool) -> None:
        """Tell HA whether the forecast entities may be used. Without MQTT, an update writes their values itself."""
        self._forecast_available = ok
        if self._mqtt_discovery:
            self._mqtt_publish_availability("online" if ok else "offline", scope="forecast/")
        elif not ok:
            for unique_id in FORECAST_ENTITIES:
                entity = f"sensor.{unique_id}"
                try:
                    if self.entity_exists(entity):
                        self.set_state(entity, state="unavailable")
                except Exception as exc:  # noqa: BLE001
                    _LOGGER.warning("Could not make %s unavailable: %s", entity, exc)
        if not ok:
            self._end_unusual_consumption()

    def _end_unusual_consumption(self) -> None:
        """Without updates nobody would switch the sensor off again."""
        name = "energy_forecast_unusual_consumption"
        try:
            if self._mqtt_discovery:
                self._mqtt_send(f"{self._mqtt_discovery_prefix}/energy_forecast/binary_sensor/{name}/state", "OFF")
            elif self.entity_exists(f"binary_sensor.{name}"):
                self.set_state(f"binary_sensor.{name}", state="off")
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("Could not switch off the unusual-consumption sensor: %s", exc)

    def terminate(self) -> None:
        """AppDaemon lifecycle hook — publish offline availability on shutdown."""
        if getattr(self, "_mqtt_discovery", False):
            self._mqtt_publish_availability("offline")

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _retrain_cb(self, event_name=None, data=None, kwargs=None) -> None:
        # Accepts both timer callbacks (single positional arg) and
        # listen_event callbacks (event_name, data, kwargs).
        if not self._try_retrain():
            _LOGGER.debug("Retrain skipped — another operation is running.")

    def _retry_retrain_cb(self, kwargs=None) -> None:
        """Retrain now; if another operation is running, try again a little later."""
        self._retrain_timer = None
        if not self._try_retrain():
            self._retrain_timer = self.run_in(self._retry_retrain_cb, RETRAIN_BUSY_RETRY_S)

    def _try_retrain(self) -> bool:
        """Retrain and refresh the forecast; False if another operation is running."""
        if not self._lock.acquire(blocking=False):
            return False
        try:
            if self._run_retrain():
                self._update_sensors(after_retrain=True)
        except Exception as exc:  # noqa: BLE001
            import traceback

            _LOGGER.error("Update after the retrain failed: %s\n%s", exc, traceback.format_exc())
        finally:
            self._lock.release()
        self._report_model_health()
        self._report_damaged_files()
        return True

    def _run_retrain(self) -> bool:
        """Retrain while the caller holds the lock, and plan another try if it failed. Returns the success."""
        if self._retrain_timer is not None:
            self.cancel_timer(self._retrain_timer)
            self._retrain_timer = None
        try:
            if self._histories_pending:
                self._settle_histories()
            if self._check_units():
                result, detail = self._retrain()
            else:
                result, detail = RetrainResult.UNSUPPORTED_UNIT, self._unsupported_text()
        except Exception as exc:  # noqa: BLE001
            import traceback

            _LOGGER.error("Retraining failed: %s\n%s", weather.describe_error(exc), traceback.format_exc())
            result, detail = RetrainResult.FAILED, weather.describe_error(exc)
        if result is RetrainResult.OK:
            self._end_retrain_problem()
            if self._retrain_first:
                self._retrain_first = False
                history_units.retrain_done(self._units_path())
        else:
            self._schedule_retry(result, detail)
        return result is RetrainResult.OK

    def _schedule_retry(self, result: RetrainResult, detail: str = "") -> None:
        """After a failed retrain: try again later, and tell HA if that matters by now."""
        no_model = self._ml_model.model is None
        delay = RETRAIN_RETRY_NO_MODEL_S if no_model else RETRAIN_RETRY_S
        self._retrain_timer = self.run_in(self._retry_retrain_cb, delay)
        reason = f"{result.value}: {detail}" if detail else result.value
        _LOGGER.warning("No new model, %s. Trying again in %d h.", reason, delay // 3600)
        if self._retrain_problem is None or self._retrain_problem[0] is not result:
            self._retrain_problem = (result, reason)
        now = _utc_now()
        if self._retrain_failed_since is None:
            self._retrain_failed_since = now
            self._update_forecast_state(retrain_failed_since=now.isoformat())
        if no_model or (now - self._retrain_failed_since).total_seconds() >= RETRAIN_PROBLEM_AFTER_S:
            self._report_retrain_problem(result, reason)

    def _report_retrain_problem(self, result: RetrainResult, reason: str) -> None:
        """Show one HA notification, and update it once if the reason changes. Never raises."""
        try:
            if result in self._retrain_problem_sent or len(self._retrain_problem_sent) >= 2:
                return
            if self._ml_model.model is None:
                if self._ml_model.health_problems():
                    return  # part of the notification of _report_model_health()
                lead = "There is no forecast, because no model could be trained yet"
            else:
                lead = "The model could not be trained again for more than 24 hours. The last model is still used"
            outcome = _notification_outcome(
                self.call_service(
                    "persistent_notification/create",
                    title="HA Energy Forecast: no new model",
                    message=f"{lead}. Reason: {reason}. The app keeps trying and removes this message afterwards.",
                    notification_id=RETRAIN_PROBLEM_NOTIFICATION_ID,
                )
            )
            if outcome != "failed":
                self._retrain_problem_sent.append(result)
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("Retrain problem report failed: %s", exc)

    def _end_retrain_problem(self) -> None:
        """After a successful retrain; the first one after a start also ends a report from before it."""
        self._retrain_problem = None
        if self._retrain_failed_since is not None:
            self._retrain_failed_since = None
            self._update_forecast_state(retrain_failed_since=None)
        if self._retrain_success_seen and not self._retrain_problem_sent:
            return
        try:
            result = self.call_service(
                "persistent_notification/dismiss", notification_id=RETRAIN_PROBLEM_NOTIFICATION_ID
            )
            self._retrain_success_seen = _notification_outcome(result) != "failed"
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("Retrain problem report failed: %s", exc)
        self._retrain_problem_sent = []

    def _rollback_model_cb(self, event_name=None, data=None, kwargs=None) -> None:
        """Restore the previous model snapshot and refresh sensors."""
        if self._retrain_first:
            _LOGGER.warning("Rollback refused — the histories were converted, and older models learned the old values.")
            return
        if not self._lock.acquire(blocking=False):
            _LOGGER.debug("Rollback skipped — another operation is running.")
            return
        try:
            success = self._ml_model.rollback_model()
            if success:
                self._hold_after_rollback()
            if success and self._ml_model.model is not None:
                self._update_sensors()
        except Exception as exc:  # noqa: BLE001
            _LOGGER.error("Model rollback failed: %s", exc)
        finally:
            self._lock.release()
        self._report_model_health()
        self._report_damaged_files()

    def _hold_after_rollback(self) -> None:
        """Keep the restored model: remember the time, and drop a retry planned for the rejected one."""
        self._rolled_back_at = _utc_now()
        self._update_forecast_state(rolled_back_at=self._rolled_back_at.isoformat())
        if self._retrain_timer is not None:
            self.cancel_timer(self._retrain_timer)
            self._retrain_timer = None
        self._end_retrain_problem()

    def _rollback_holds(self) -> bool:
        if self._rolled_back_at is None:
            return False
        return 0 <= (_utc_now() - self._rolled_back_at).total_seconds() < ROLLBACK_HOLD_H * 3600

    def _report_model_health(self) -> None:
        """Keep one HA notification in step with what the forecast is missing. Never raises."""
        try:
            problems = tuple(self._ml_model.health_problems())
            if problems and self._ml_model.model is None and self._retrain_problem is not None:
                problems += (f"last training: {self._retrain_problem[1]}",)
            if problems == self._reported_health and self._unconfirmed_health is None:
                return  # an unconfirmed send may have changed what HA shows, so the old state is sent again
            if problems:
                lead = "There is no forecast" if self._ml_model.model is None else "The forecast is running without"
                result = self.call_service(
                    "persistent_notification/create",
                    title="HA Energy Forecast: model incomplete",
                    message=f"{lead}: {'; '.join(problems)}. The event RELOAD_ENERGY_MODEL starts a retrain.",
                    notification_id=MODEL_HEALTH_NOTIFICATION_ID,
                )
            else:
                result = self.call_service(
                    "persistent_notification/dismiss", notification_id=MODEL_HEALTH_NOTIFICATION_ID
                )
            # Not sent: keep the old state, so the next report sends again (harmless, the id is fixed).
            outcome = _notification_outcome(result)
            if outcome == "failed" or (outcome == "unknown" and self._unconfirmed_health != problems):
                _LOGGER.debug("Model health notification not confirmed: %s", result)
                if outcome == "unknown":
                    self._unconfirmed_health = problems
                return
            self._reported_health = problems
            self._unconfirmed_health = None
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("Model health report failed: %s", exc)

    def _report_damaged_files(self) -> None:
        """Tell HA once which saved files were damaged, and where their copies are. Never raises."""
        try:
            found = storage.take_damage_reports()
            if found:
                self._damaged_files += found
                self._damage_sends_left = 2  # the second only if AppDaemon gives no result
            if not self._damage_sends_left:
                return
            files = "\n".join(f"- {name}" for name in self._damaged_files)
            result = self.call_service(
                "persistent_notification/create",
                title="HA Energy Forecast: damaged files",
                message="These files were damaged. What could be read is still used, and a copy of each file "
                f'was kept next to it:\n{files}\nSee "Damaged files" in the README.',
                notification_id=DAMAGED_FILES_NOTIFICATION_ID,
            )
            outcome = _notification_outcome(result)
            if outcome == "sent":
                self._damage_sends_left = 0
            elif outcome == "unknown":
                self._damage_sends_left -= 1
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("Damaged files report failed: %s", exc)

    def _last_trained_local(self) -> datetime:
        """self._ml_model.last_trained as naive wall-clock time in the app's time zone.

        last_trained is stamped by datetime.now() in model.py's train(), i.e. the container's
        system-local time (local time in the HA add-on, UTC in a plain Docker container). This
        converts it to self._timezone so it is comparable with
        pd.Timestamp.now(self._timezone).tz_localize(None), which every retrain-cadence gate uses.
        The old code assumed the stamp was UTC, which made the age read 1-2h short on HA (#116).
        """
        import pandas as pd

        last_trained = self._ml_model.last_trained
        if last_trained == datetime.min:
            return last_trained
        # astimezone() with no argument attaches the system zone to a naive datetime.
        # Go through a plain datetime: pd.Timestamp.astimezone() requires an argument.
        ts = pd.Timestamp(last_trained)
        aware = ts.to_pydatetime().astimezone() if ts.tzinfo is None else ts
        return pd.Timestamp(aware).tz_convert(self._timezone).tz_localize(None)

    def _seed_adaptive_cooldown(self) -> None:
        """Seed the adaptive-retrain cooldown from the persisted last-trained timestamp.

        Without this, self._last_adaptive_retrain starts at datetime.min on every AppDaemon
        restart, immediately re-arming the 24h adaptive-retrain cooldown. Re-synced at the end of
        every _retrain() too (not just here at startup) — otherwise this seed is a one-shot and
        _last_adaptive_retrain silently drifts apart from last_trained again after the very next
        retrain, which would only mask the bug for a single restart cycle.
        """
        self._last_adaptive_retrain = self._last_trained_local()

    def _maybe_startup_retrain(self, event_name=None, data=None, kwargs=None) -> None:
        """Startup retrain (run_in(..., 10)), skipped if a retrain already completed recently.

        Closes the other half of defect (A): previously *every* restart forced a full retrain
        regardless of how recently one had already happened, so a crash-loop or repeated manual
        restart could touch τ far more often than the intended weekly cadence. A restart shortly
        after a genuine code deploy will run on the previous model until the next
        scheduled/adaptive retrain — an acceptable trade-off given the model changes slowly
        week to week, and RELOAD_ENERGY_MODEL remains available for an explicit forced reload.

        The gap does not apply when a model part could not be loaded, the library versions changed, or the
        last retrain failed.
        """
        import pandas as pd

        reasons = self._ml_model.retrain_reasons()
        if reasons:
            _LOGGER.warning("Startup retrain forced: %s", "; ".join(reasons))
            self._retry_retrain_cb()
            left = "; ".join(self._ml_model.retrain_reasons())
            if left and self._retrain_problem is None:
                _LOGGER.error("The retrain did not help: %s", left)
            return
        if self._retrain_failed_since is not None or self._retrain_first:
            self._retry_retrain_cb()
            return
        if self._rollback_holds():
            _LOGGER.info("Startup retrain skipped — the model was rolled back less than %d h ago.", ROLLBACK_HOLD_H)
            return

        last_local = self._last_trained_local()
        if last_local != datetime.min:
            hours_since = (pd.Timestamp.now(self._timezone).tz_localize(None) - last_local).total_seconds() / 3600
            if hours_since < STARTUP_RETRAIN_MIN_GAP_HOURS:
                _LOGGER.info(
                    "Startup retrain skipped — last retrain was %.1fh ago (< %dh gap); the "
                    "weekly/adaptive schedule will pick up the next real update.",
                    hours_since,
                    STARTUP_RETRAIN_MIN_GAP_HOURS,
                )
                return
        self._retrain_cb(event_name, data, kwargs)

    def _get_scenario_cb(self, namespace: str, domain: str, service: str, kwargs: dict) -> None:
        """AppDaemon service callback: energy_forecast/get_scenario.

        Accepts kwargs:
          schedule (dict): {prefix: "HH:MM" | "off" | None | {"start": "HH:MM", "program": str}}
          dhw_schedule (dict | None): accepted for call-shape compatibility; ignored
              (there is no physics scenario delta any more).
          publish  (bool):           if True, publish scenario sensors to HA

        Fires event "energy_forecast_scenario_result" with the forecast payload.
        """
        try:
            if self._cached_forecast_df is None:
                _LOGGER.warning("get_scenario called before first forecast cycle")
                return
            if self._forecast_available is False:
                _LOGGER.warning("get_scenario: no current forecast, its inputs are too old")
                return

            schedule = kwargs.get("schedule", {})
            if not isinstance(schedule, dict):
                _LOGGER.warning("get_scenario: 'schedule' must be a dict, got %s", type(schedule).__name__)
                return

            # Validate keys and time values; silently drop invalid entries
            valid_prefixes = set(self._ml_model._appliance_signatures.keys()) | {
                self._sub_sensor_prefix(e) for e in self._sub_energy_sensors
            }
            cleaned: dict = {}
            for key, val in schedule.items():
                if valid_prefixes and key not in valid_prefixes:
                    _LOGGER.warning("get_scenario: unknown prefix '%s' in schedule — ignored", key)
                    continue
                if val is not None and val != "off":
                    try:
                        if isinstance(val, dict):
                            # {"start": "HH:MM", "program": str} — program optional
                            datetime.strptime(str(val.get("start")), "%H:%M")
                            if "program" in val and not isinstance(val["program"], str):
                                raise ValueError("program must be a str")
                        else:
                            datetime.strptime(str(val), "%H:%M")
                    except ValueError:
                        _LOGGER.warning("get_scenario: invalid time '%s' for prefix '%s' — ignored", val, key)
                        continue
                cleaned[key] = val
            schedule = cleaned

            dhw_schedule = kwargs.get("dhw_schedule")
            if dhw_schedule is not None:
                _LOGGER.debug("get_scenario: dhw_schedule ignored (no physics scenario delta)")

            result_df = self._ml_model.predict_scenario(
                self._cached_forecast_df,
                self._cached_live_temp,
                schedule,
                recent_actuals=self._cached_recent_actuals,
                sub_sensors_recent=self._cached_sub_sensors,
                away_series=self._cached_away_series,
                people_home_series=self._cached_people_home,
                climate_recent=self._cached_climate_recent,
                dhw_recent=self._cached_dhw_recent,
                room_areas=self._climate_room_areas or None,
                heating_active_series=self._cached_heating_active_series,
                setpoint_on=self._cached_heating_setpoints[0],
                setpoint_off=self._cached_heating_setpoints[1],
                heating_buffer_temp_recent=self._physics_heating_buffer_df,
            )

            if kwargs.get("publish", False):
                self._publish_scenario_forecast(result_df)

            self.fire_event(
                "energy_forecast_scenario_result",
                forecast=result_df.to_dict("records"),
                request_id=kwargs.get("request_id"),
            )
        except Exception as exc:  # noqa: BLE001
            _LOGGER.error("get_scenario failed: %s", exc)

    def _publish_scenario_forecast(self, result_df: pd.DataFrame) -> None:
        """Publish scenario forecast sensors to HA (called when publish=True).

        Writes the following HA sensor entities (all in kWh):
          - sensor.energy_forecast_scenario_today       — total today
          - sensor.energy_forecast_scenario_tomorrow    — total tomorrow
          - sensor.energy_forecast_scenario_delta_today — appliance-induced delta vs baseline (today)
          - sensor.energy_forecast_scenario_today_HH_HH — 8 three-hour block sensors for today
            (00_03, 03_06, 06_09, 09_12, 12_15, 15_18, 18_21, 21_24)

        All sensors carry ``unit_of_measurement: kWh`` and ``attribution`` attributes.
        Values are rounded to 3 decimal places; a missing value is unknown.
        """

        import numpy as np
        import pandas as pd

        now_dt = pd.Timestamp.now(tz=self._timezone).tz_localize(None)
        today_np = np.datetime64(now_dt.normalize())
        tomorrow_np = today_np + np.timedelta64(1, "D")
        after_np = tomorrow_np + np.timedelta64(1, "D")

        p_times = pd.to_datetime(result_df["timestamp"]).values.astype("datetime64[ns]")
        p_vals = result_df["predicted_kwh"].values.astype(float)
        d_vals = result_df["delta_kwh"].values.astype(float)

        def _sum(arr, s, e):
            return round(float(np.sum(arr[(p_times >= s) & (p_times < e)])), 3)

        scenario_today = _sum(p_vals, today_np, tomorrow_np)
        scenario_tomorrow = _sum(p_vals, tomorrow_np, after_np)
        delta_today = _sum(d_vals, today_np, tomorrow_np)

        block_values: dict[str, float] = {}
        for _h in range(0, 24, 3):
            _slot = f"{_h:02d}_{_h + 3:02d}"
            block_values[_slot] = _sum(
                p_vals,
                today_np + np.timedelta64(_h, "h"),
                today_np + np.timedelta64(_h + 3, "h"),
            )

        if self._mqtt_discovery:
            if not self._scenario_mqtt_discovered:
                self._mqtt_publish_discovery(
                    "energy_forecast_scenario_today",
                    "Energy Forecast Scenario Today",
                    "kWh",
                    "mdi:chart-bell-curve-cumulative",
                    None,
                    "measurement",
                )
                self._mqtt_publish_discovery(
                    "energy_forecast_scenario_tomorrow",
                    "Energy Forecast Scenario Tomorrow",
                    "kWh",
                    "mdi:chart-bell-curve-cumulative",
                    None,
                    "measurement",
                )
                self._mqtt_publish_discovery(
                    "energy_forecast_scenario_delta_today",
                    "Energy Forecast Scenario Delta Today",
                    "kWh",
                    "mdi:chart-bell-curve-cumulative",
                    None,
                    "measurement",
                )
                for _h in range(0, 24, 3):
                    _slot = f"{_h:02d}_{_h + 3:02d}"
                    self._mqtt_publish_discovery(
                        f"energy_forecast_scenario_today_{_slot}",
                        f"Energy Forecast Scenario Today {_h:02d}:{_h + 3:02d}",
                        "kWh",
                        "mdi:chart-bell-curve-cumulative",
                        None,
                        "measurement",
                    )
                self._scenario_mqtt_discovered = True
                self._mqtt_resend_soon()
            self._mqtt_set_sensor("energy_forecast_scenario_today", scenario_today)
            self._mqtt_set_sensor("energy_forecast_scenario_tomorrow", scenario_tomorrow)
            self._mqtt_set_sensor("energy_forecast_scenario_delta_today", delta_today)
            for _slot, _val in block_values.items():
                self._mqtt_set_sensor(f"energy_forecast_scenario_today_{_slot}", _val)
        else:

            def _safe(entity_id: str, value: Any, friendly_name: str) -> None:
                val = _num_or_none(value)
                self.set_state(
                    entity_id,
                    state="unknown" if val is None else str(round(val, 3)),
                    attributes={
                        "unit_of_measurement": "kWh",
                        "friendly_name": friendly_name,
                        "unique_id": entity_id.split(".", 1)[-1],
                        "attribution": ATTRIBUTION,
                    },
                    replace=True,
                )

            _safe("sensor.energy_forecast_scenario_today", scenario_today, "Energy Forecast Scenario Today")
            _safe(
                "sensor.energy_forecast_scenario_tomorrow",
                scenario_tomorrow,
                "Energy Forecast Scenario Tomorrow",
            )
            _safe(
                "sensor.energy_forecast_scenario_delta_today",
                delta_today,
                "Energy Forecast Scenario Delta Today",
            )
            for _h in range(0, 24, 3):
                _slot = f"{_h:02d}_{_h + 3:02d}"
                _safe(
                    f"sensor.energy_forecast_scenario_today_{_slot}",
                    block_values[_slot],
                    f"Energy Forecast Scenario Today {_h:02d}:{_h + 3:02d}",
                )

    def _update_cb(self, event_name=None, data=None, kwargs=None) -> None:
        usable = self._check_units()
        if self._histories_pending and self._lock.acquire(blocking=False):  # not while a retrain reads them
            try:
                self._settle_histories(plan_retrain=True)
            finally:
                self._lock.release()
        if self._ml_model.model is None or not usable or self._retrain_first:
            if self._forecast_available is not False:
                self._set_forecast_available(False)
            self._report_model_health()
            self._report_damaged_files()
            return
        # No lock: prediction reads self._ml_model.model via atomic Python attribute
        # access (GIL). _retrain_cb replaces it atomically at the end of train().
        # Concurrent predict + retrain is safe — worst case uses the last-good model.
        try:
            self._update_sensors()
        except Exception as exc:  # noqa: BLE001
            _LOGGER.error("Sensor update failed: %s", exc, exc_info=True)
        self._report_model_health()
        self._report_damaged_files()

    # ── Physics sensor history fetch (physics-ml-hybrid) ─────────────────────

    def _fetch_physics_sensor_histories(self, recent_only: bool = False, dhw_df: Any = None) -> None:
        """Fetch (or, hourly, lightly refresh) the additional sensor histories the
        physics model needs.

        `recent_only=False` (the default, called once per cycle from `_retrain()`)
        does a full 30-day fetch and resets every attribute first — this is the
        authoritative refresh after a training cycle; a no-op when
        `self._physics_model` is None, so absent `physics:` config behaves
        identically to v0.11.7.

        `recent_only=True` is called every hourly `_update_sensors()` cycle, mirroring
        the existing `dhw_buffer_sensor`/`climate_entities` hourly-refresh pattern.
        Without it, these attributes are populated only inside a training cycle
        (weekly, or gated behind adaptive-retrain's 24h cooldown + MAE threshold);
        an AppDaemon restart resets them all to None/empty in initialize(), and they
        stay that way until the next retrain completes — which can be up to a week
        away. Every hourly predict cycle during that gap hits the model-artifact
        portability fallback and silently fills the corresponding feature with a
        constant 0.0, drifting the model off the feature distribution it was trained
        on. A failed or empty recent fetch never regresses an already-good value —
        it just leaves the attribute unchanged for this cycle.

        Room-thermostat climate histories are not fetched here (#130): physics has no
        climate consumer since the heating removal, so that copy was write-only.

        `dhw_df`: the caller's already-fetched DHW DataFrame (`_retrain()`'s `dhw_df`
        local, or `_update_sensors()`'s `dhw_recent`). When `physics.dhw_tank_temp_sensor`
        equals `self._dhw_buffer_sensor` (the same entity), reuse it instead of a second
        independent HA history fetch + on-disk cache file (#89). Falls back to independent
        fetch otherwise, or when omitted (e.g. `_recalibrate_physics_cb`'s on-demand call).
        """
        if not recent_only:
            self._physics_dhw_tank_df: Any = None
            self._physics_heating_buffer_df: Any = None

        if self._physics_model is None:
            return

        cfg = self._physics_config
        generic_fetch = ha_data.fetch_recent_generic_sensor if recent_only else ha_data.fetch_generic_sensor_history
        verb = "recent" if recent_only else "history"

        def _keep_or_replace(current: Any, df: Any) -> Any:
            if df.empty:
                return current if recent_only else df
            return _strip_tz(df, self._timezone)

        if cfg.get("dhw_tank_temp_sensor"):
            entity_id = cfg["dhw_tank_temp_sensor"]
            if dhw_df is not None and entity_id == self._dhw_buffer_sensor:
                try:
                    self._physics_dhw_tank_df = _keep_or_replace(self._physics_dhw_tank_df, dhw_df)
                # Broader except than the fetch path below: reused data is arbitrary
                # caller-supplied input (could be None/malformed), not a guaranteed DataFrame.
                except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
                    _LOGGER.warning("Physics DHW tank %s reuse failed: %s", entity_id, exc)
            else:
                path = self._generic_sensor_cache_path(entity_id, prefix="physics_dhw_tank")
                try:
                    df = generic_fetch(self, entity_id, path, column_name="buffer_temp", timezone=self._timezone)
                    self._physics_dhw_tank_df = _keep_or_replace(self._physics_dhw_tank_df, df)
                except (OSError, KeyError, ValueError) as exc:
                    _LOGGER.warning("Physics DHW tank %s %s fetch failed: %s", entity_id, verb, exc)

        if cfg.get("heating_buffer_temp_sensor"):
            entity_id = cfg["heating_buffer_temp_sensor"]
            path = self._generic_sensor_cache_path(entity_id, prefix="physics_heating_buffer")
            try:
                df = generic_fetch(self, entity_id, path, column_name="heating_buffer_temp", timezone=self._timezone)
                self._physics_heating_buffer_df = _keep_or_replace(self._physics_heating_buffer_df, df)
            except (OSError, KeyError, ValueError) as exc:
                _LOGGER.warning("Physics heating buffer %s %s fetch failed: %s", entity_id, verb, exc)

    def _recalibrate_physics_cb(self, namespace: str, domain: str, service: str, kwargs: dict) -> None:
        """AppDaemon service `energy_forecast/recalibrate_physics`: manually trigger a physics
        recalibration on demand, using the energy/weather data cached by the most recent
        training cycle (see `_retrain()`)."""
        import pandas as pd

        if self._physics_model is None:
            _LOGGER.warning("recalibrate_physics called but physics is not configured — ignoring")
            return
        if self._cached_energy_df is None or self._cached_weather_df is None:
            _LOGGER.warning(
                "recalibrate_physics called before the first training cycle has completed — "
                "no cached energy/weather data available yet. Ignoring."
            )
            return
        try:
            self._fetch_physics_sensor_histories()
            energy_df = self._cached_energy_df
            weather_df = self._cached_weather_df
            holdout_cutoff = energy_df["timestamp"].max() - pd.Timedelta(days=max(int(len(energy_df) / 24 * 0.1), 1))
            self._physics_model.calibrate(
                energy_df,
                weather_df,
                dhw_df=self._physics_dhw_tank_df,
                holdout_cutoff=holdout_cutoff,
                heating_active_df=self._cached_heating_active_df,
                ev_df=self._cached_ev_df,
                away_df=self._cached_away_df,
            )
            _LOGGER.info("Physics recalibration complete")
        except Exception as exc:  # noqa: BLE001
            _LOGGER.error(f"recalibrate_physics failed: {exc}")

    def _set_dhw_schedule_cb(self, namespace: str, domain: str, service: str, kwargs: dict) -> None:
        """AppDaemon service `energy_forecast/set_dhw_schedule`: commit a DHW schedule override
        to the physics model. Keeps _cached_forecast_df (raw weather, schedule-independent) so
        get_scenario keeps answering between cycles; the override is read at prediction time and
        the next hourly cycle publishes the new schedule."""
        if self._physics_model is None:
            _LOGGER.warning("set_dhw_schedule called but physics is not configured — ignoring")
            return
        # `clear` carries kind names to cancel. EM cannot send `{kind: None}` in dhw_schedule: AppDaemon's
        # call_service strips None values (hassapi.py remove_literals), so hef would receive `{}`.
        clear = kwargs.get("clear")
        dhw_schedule = kwargs.get("dhw_schedule")
        clear_kinds: list[str] = []
        if clear is not None:
            if isinstance(clear, list):
                clear_kinds = [k for k in clear if k in _VALID_OVERRIDE_KINDS]
                if len(clear_kinds) != len(clear):
                    _LOGGER.warning(f"set_dhw_schedule: ignoring unknown clear kinds in {clear!r}")
            else:
                _LOGGER.warning("set_dhw_schedule: clear must be a list of kinds — ignoring")
        if dhw_schedule is None and clear is not None:
            pass  # a clear-only call is valid (an invalid or empty `clear` was already handled above)
        elif not isinstance(dhw_schedule, dict):
            _LOGGER.warning("set_dhw_schedule: dhw_schedule must be a dict — ignoring")
            return
        try:
            if clear_kinds:
                self._physics_model.commit_dhw_schedule({k: None for k in clear_kinds})
                _LOGGER.info(f"DHW schedule cleared: {clear_kinds}")
            if dhw_schedule is not None:
                self._physics_model.commit_dhw_schedule(dhw_schedule)
                _LOGGER.info(f"DHW schedule committed: {dhw_schedule}")
        except Exception as exc:  # noqa: BLE001
            _LOGGER.error(f"set_dhw_schedule failed: {exc}")

    # ── Core logic ────────────────────────────────────────────────────────────

    @_tracks_retrain
    def _retrain(self) -> tuple[RetrainResult, str]:
        """Fetch the history, train a copy of the model, and switch to it. Returns the result and a detail."""
        import pandas as pd

        _LOGGER.info("Starting model retraining…")
        energy_df = ha_data.fetch_energy_history(
            self,
            self._energy_sensor,
            cache_path=self._cache_path,
            timezone=self._timezone,
            energy_unit=self._energy_unit,
        )

        if len(energy_df) < MIN_HISTORY_HOURS:
            _LOGGER.warning("Insufficient history (%d h). Skipping.", len(energy_df))
            return RetrainResult.NO_HISTORY, f"{MIN_HISTORY_HOURS - len(energy_df)} more hours are needed"

        energy_df = _strip_tz(energy_df, self._timezone)

        # ── Hand-configured known-bad date ranges (hardware faults, etc.) ────
        # Filtered as early as possible: a correction/EV-detection computed
        # from a corrupted main reading is equally meaningless.
        excluded_ranges = ha_data.load_excluded_ranges(
            self._cache_path.parent / "excluded_ranges.csv",
            self._timezone,
            _LOGGER,
            warned=self._excluded_range_warned,
        )
        energy_df = ha_data.filter_excluded_ranges(
            energy_df, excluded_ranges, _LOGGER, warned=self._excluded_range_warned
        )

        if len(energy_df) < MIN_HISTORY_HOURS:
            _LOGGER.warning(
                "Insufficient history after excluded-range filtering (%d h) — active "
                "exclusions in excluded_ranges.csv reduced the training set below the "
                "%d h minimum. Skipping.",
                len(energy_df),
                MIN_HISTORY_HOURS,
            )
            missing = MIN_HISTORY_HOURS - len(energy_df)
            return RetrainResult.NO_HISTORY, f"{missing} more hours are needed outside excluded_ranges.csv"

        now_ts = pd.Timestamp.now(tz=self._timezone).tz_localize(None)
        gap_hours = (now_ts - energy_df["timestamp"].max()).total_seconds() / 3600
        if gap_hours > 24:
            _LOGGER.warning(
                "Most recent training data is %.1fh behind now() — check for stale/missing "
                "history data, or an active excluded range freezing the recency-weighting "
                "anchor at the fault's onset.",
                gap_hours,
            )

        # ── Solar / grid-export / battery target correction ───────────────────
        # Corrects gross_kwh (grid import) to total household consumption.
        # Each sensor is optional; any combination is valid.
        # Must run BEFORE EV threshold detection below: once solar covers part
        # of the household load, raw grid-import gross_kwh during an EV-charging
        # hour can fall under ev_charging_threshold_kwh even though corrected
        # total consumption stays well above it (found 2026-07-17 — a charging
        # session with strong midday solar left raw grid import at 0.5 kWh for
        # the hour while a ~9 kW charger ran throughout). Detecting on corrected
        # gross_kwh keeps EV hours out of baseline training regardless of how
        # much of the charge came from solar vs. grid.
        correction_dfs = _fetch_correction_dfs(
            self,
            self._solar_sensor,
            self._grid_export_sensor,
            self._battery_charge_sensor,
            self._battery_discharge_sensor,
            self._cache_path.parent,
            self._timezone,
            ha_data.fetch_sub_sensor_history,
        )

        if any(v is not None for v in correction_dfs.values()):
            energy_df = _apply_target_correction(
                energy_df,
                solar_df=correction_dfs["solar_production.csv"],
                grid_export_df=correction_dfs["grid_export.csv"],
                battery_charge_df=correction_dfs["battery_charge.csv"],
                battery_discharge_df=correction_dfs["battery_discharge.csv"],
            )
            _LOGGER.info(
                "Target corrected: total_consumption = grid_import%s%s%s%s",
                " + solar" if correction_dfs["solar_production.csv"] is not None else "",
                " − grid_export" if correction_dfs["grid_export.csv"] is not None else "",
                " − battery_charge" if correction_dfs["battery_charge.csv"] is not None else "",
                " + battery_discharge" if correction_dfs["battery_discharge.csv"] is not None else "",
            )

        # ── Subtract EV charging from gross import ────────────────────────────
        _ev_sensor_coverage: tuple | None = None
        if self._ev_charging_sensor:
            try:
                _ev_hist = ha_data.fetch_sub_sensor_history(
                    self, self._ev_charging_sensor, self._ev_charging_cache_path(), timezone=self._timezone
                )
                _ev_covered_until = self._ev_covered_until(now_ts, _ev_hist.attrs.get("request_failed", False))
                _ev_hist_stripped = _strip_tz(_ev_hist, self._timezone)
                if _ev_hist_stripped.empty:
                    _LOGGER.warning(
                        "EV sensor %s returned no history — falling back to threshold detection",
                        self._ev_charging_sensor,
                    )
                    baseline_df, ev_df = ha_data.split_ev_charging(
                        energy_df, self._ev_threshold, charger_kw=self._ev_charger_kw
                    )
                else:
                    baseline_df, ev_df = ha_data.split_ev_charging_hybrid(
                        energy_df,
                        _ev_hist_stripped,
                        self._ev_threshold,
                        charger_kw=self._ev_charger_kw,
                        covered_until=_ev_covered_until,
                    )
                    _ev_sensor_coverage = ha_data.ev_sensor_coverage(_ev_hist_stripped, _ev_covered_until)
            except (OSError, ValueError, KeyError) as exc:
                _LOGGER.warning(
                    "EV sensor %s fetch failed (%s) — falling back to threshold detection",
                    self._ev_charging_sensor,
                    exc,
                )
                baseline_df, ev_df = ha_data.split_ev_charging(
                    energy_df, self._ev_threshold, charger_kw=self._ev_charger_kw
                )
        else:
            baseline_df, ev_df = ha_data.split_ev_charging(
                energy_df, self._ev_threshold, charger_kw=self._ev_charger_kw
            )
        if len(ev_df):
            charging = ev_df[ev_df["gross_kwh"] > EV_MIN_CHARGE_KWH]
            _LOGGER.info(
                "EV filter: %d charging hours detected (%.1f kWh gross). Sessions on: %s",
                len(charging),
                charging["gross_kwh"].sum(),
                sorted(charging["timestamp"].dt.date.unique().tolist()),
            )
            # Drop ±1h adjacent hours (ramp-up/down) — but only for threshold-detected
            # EV hours. split_ev_charging()'s flat charger_kw subtraction can't tell
            # exactly when a session ramps up/down, so its immediate neighbors may
            # still carry a partial co-load. split_ev_charging_from_sensor() has no
            # such ambiguity (exact per-hour wallbox kWh) — padding those hours too
            # only discards good rows, and for long solar-tracking sessions discards
            # enough of the day to push it below clustering's 18h/day completeness
            # floor (found 2026-08-28: 6 of 8 real post-wallbox EV days were silently
            # dropped from regime clustering entirely, not counted as excluded).
            ev_ts_floor = pd.to_datetime(ev_df["timestamp"]).dt.floor("1h")
            if _ev_sensor_coverage is not None:
                cov_start, cov_end = _ev_sensor_coverage
                pad_ts = ev_ts_floor[(ev_ts_floor < cov_start) | (ev_ts_floor > cov_end)]
            else:
                pad_ts = ev_ts_floor
            _ev_adj_ts: set = {ts + pd.Timedelta(hours=d) for ts in pad_ts for d in (-1, 1)}
            baseline_df = baseline_df[~pd.to_datetime(baseline_df["timestamp"]).dt.floor("1h").isin(_ev_adj_ts)]

        sub_sensors_dict: dict = {}
        program_histories: dict = {}
        for entity_id in self._sub_energy_sensors:
            prefix = self._sub_sensor_prefix(entity_id)
            cache_path = self._sub_sensor_cache_path(entity_id)
            program_entity_id = self._program_sensors.get(entity_id)
            try:
                sub_df = ha_data.fetch_sub_sensor_history(
                    self,
                    entity_id,
                    cache_path,
                    timezone=self._timezone,
                    program_entity_id=program_entity_id,
                )
                sub_df = _strip_tz(sub_df, self._timezone)
                sub_sensors_dict[prefix] = sub_df
                # Build program_histories from the persisted CSV program column
                if "program" in sub_df.columns:
                    prog_df = sub_df[sub_df["program"].notna() & (sub_df["program"].astype(str) != "")][
                        ["timestamp", "program"]
                    ].copy()
                    if not prog_df.empty:
                        program_histories[prefix] = prog_df
            except (OSError, KeyError, ValueError) as exc:
                _LOGGER.warning("Sub-sensor %s history fetch failed: %s", entity_id, exc)

        if self._baseline_mode and sub_sensors_dict:
            subtract_dict = self._subtract_only_dict(sub_sensors_dict)
            baseline_df, removed_kwh = _subtract_sub_sensors(baseline_df, subtract_dict)
            included_prefixes = {self._sub_sensor_prefix(e) for e in self._baseline_included_sensors}
            _LOGGER.info(
                "Passive Baseline: removed %.1f kWh from (%s)%s.",
                removed_kwh,
                ", ".join(subtract_dict.keys()) or "none",
                f"; keeping {', '.join(sorted(included_prefixes))} in baseline" if included_prefixes else "",
            )

        start_date = baseline_df["timestamp"].min().date()
        end_date = min(baseline_df["timestamp"].max().date(), date.today() - timedelta(days=5))

        weather_df = _empty_weather_df()
        archive_error = ""
        if start_date <= end_date:  # not with a few days of history: the archive lags behind
            try:
                weather_df = weather.fetch_historical_weather(
                    self._lat, self._lon, start_date, end_date, timezone=self._timezone
                )
                weather_df = _strip_tz(weather_df, self._timezone)
            except (OSError, KeyError, ValueError) as exc:
                archive_error = f", {weather.describe_error(exc)}"
                _LOGGER.warning("Historical weather fetch failed: %s", weather.describe_error(exc))
                weather_df = _empty_weather_df()

        # Cover the 5-day archive lag: Open-Meteo forecast API with past_days=7
        # includes measured (not forecast) data for recent hours.
        recent_weather = weather.fetch_open_meteo(self._lat, self._lon, timezone=self._timezone, past_days=7)
        recent_weather = _strip_tz(recent_weather, self._timezone)
        now_local = pd.Timestamp.now(tz=self._timezone).tz_localize(None)
        weather_df = _stitch_recent_weather(weather_df, recent_weather, now_local)

        # Checked before anything of the app changes. A model trained without weather would replace a good one.
        hours = pd.to_datetime(baseline_df["timestamp"]).dt.floor("1h")
        with_temp = int(hours.isin(weather_df.loc[weather_df["temp_c"].notna(), "timestamp"]).sum())
        if with_temp < MIN_WEATHER_SHARE * len(hours):
            return RetrainResult.NO_WEATHER, f"{with_temp} of {len(hours)} hours have a temperature{archive_error}"

        away_df = ha_data.fetch_boolean_entity_history(self, self._away_mode_entity, days=30, timezone=self._timezone)
        if not away_df.empty:
            away_df = _strip_tz(away_df, self._timezone)

        presence_df = ha_data.fetch_presence_history(
            self, self._presence_sensors or None, days=30, timezone=self._timezone
        )
        if not presence_df.empty:
            presence_df = _strip_tz(presence_df, self._timezone)

        # ── Stage 2: Climate & DHW History ──────────────────────────────────
        climate_dfs: dict[str, Any] = {}
        for entity_id in self._climate_entities:
            c_path = self._climate_cache_path(entity_id)
            try:
                c_df = ha_data.fetch_climate_history(self, entity_id, c_path, timezone=self._timezone)
                if not c_df.empty:
                    climate_dfs[entity_id] = _strip_tz(c_df, self._timezone)
            except (OSError, KeyError, ValueError) as exc:
                _LOGGER.warning("Climate %s history fetch failed: %s", entity_id, exc)

        dhw_df = pd.DataFrame()
        if self._dhw_buffer_sensor:
            dhw_path = self._generic_sensor_cache_path(self._dhw_buffer_sensor, prefix="dhw")
            try:
                dhw_df = ha_data.fetch_generic_sensor_history(
                    self, self._dhw_buffer_sensor, dhw_path, column_name="buffer_temp", timezone=self._timezone
                )
                if not dhw_df.empty:
                    dhw_df = _strip_tz(dhw_df, self._timezone)
            except (OSError, KeyError, ValueError) as exc:
                _LOGGER.warning("DHW %s history fetch failed: %s", self._dhw_buffer_sensor, exc)

        # ── Stage 2 / #55: Heating active sensor (τ calibration) ─────────────
        heating_active_df = pd.DataFrame()
        if self._heating_active_entity:
            ha_path = self._generic_sensor_cache_path(self._heating_active_entity, prefix="heating_active")
            try:
                heating_active_df = ha_data.fetch_generic_sensor_history(
                    self,
                    self._heating_active_entity,
                    ha_path,
                    column_name="heating_active",
                    timezone=self._timezone,
                )
                if not heating_active_df.empty:
                    heating_active_df = _strip_tz(heating_active_df, self._timezone)
            except (OSError, KeyError, ValueError) as exc:
                _LOGGER.warning("Heating active %s fetch failed: %s", self._heating_active_entity, exc)

        # Physics recalibrate_physics service: cache the fully-processed training data (post
        # EV-subtraction/target-correction for baseline_df, post-stitch for weather_df) so an
        # on-demand recalibration doesn't need to refetch history.
        self._cached_energy_df = baseline_df
        self._cached_weather_df = weather_df
        # (#92) Cache the additional calibrate() inputs so an on-demand
        # recalibrate_physics call doesn't need to re-derive ev_df (which needs the
        # full EV-detection pipeline) or re-fetch heating_active/away history
        # independently — same rationale as the two lines above. The sub-meter cache
        # now serves only `heating_season` (calibrate() no longer takes the sub-meter).
        self._cached_heating_active_df = heating_active_df if not heating_active_df.empty else None
        self._cached_away_df = away_df if not away_df.empty else None
        self._cached_ev_df = ev_df
        heating_sub_meter_entity = self._physics_config.get("heating_sub_meter_sensor")
        self._cached_heating_sub_meter_df = (
            sub_sensors_dict.get(self._sub_sensor_prefix(heating_sub_meter_entity))
            if heating_sub_meter_entity
            else None
        )
        if heating_sub_meter_entity and self._cached_heating_sub_meter_df is None:
            # physics.heating_sub_meter_sensor and sub_energy_sensors are two independent
            # config lists with no cross-check -- if the entity isn't also listed under
            # sub_energy_sensors, sub_sensors_dict.get() above silently returns None and
            # the heating-season meter label never fires (falls back to the switch / none, no diagnostic).
            _LOGGER.warning(
                "physics.heating_sub_meter_sensor=%s configured but not found in sub_energy_sensors "
                "— the heating-season meter label will never fire; add it to sub_energy_sensors too",
                heating_sub_meter_entity,
            )

        # ── Heating season: daily label (meter > switch > none) + learned daily-mean thresholds ──
        # The label also becomes the heating_active training feature when it comes from the meter,
        # so training and the daily-rule projection in _build_heating_active_projection agree.
        heating_label, heating_label_source = heating_season.daily_heating_label(
            self._cached_heating_sub_meter_df,
            heating_active_df if not heating_active_df.empty else None,
        )
        learned_thresholds = heating_season.learn_thresholds(
            heating_label, heating_season.daily_mean_temp(weather_df), heating_label_source
        )
        new_thresholds = heating_season.resolve_thresholds(
            self._heating_temp_on_cfg, self._heating_temp_off_cfg, learned_thresholds
        )
        _LOGGER.info(
            "Heating season: on < %.1f °C, off > %.1f °C daily mean (%s, label=%s, %d days, mismatch=%s)",
            new_thresholds.on_below,
            new_thresholds.off_above,
            new_thresholds.source,
            new_thresholds.label_source,
            new_thresholds.n_days,
            new_thresholds.mismatch_rate,
        )
        heating_feature_df = (
            heating_season.heating_feature_df(
                heating_label,
                heating_active_df if not heating_active_df.empty else None,
                until=pd.Timestamp.now(tz=self._timezone).tz_localize(None),
            )
            if heating_label_source == "meter"
            else None
        )

        # ── Physics: fetch DHW tank / heating buffer histories ──
        self._fetch_physics_sensor_histories(dhw_df=dhw_df)

        # Work on copies: an update in the meantime, or after a failure, sees the old model complete.
        new_model = self._ml_model.clone_for_training()
        new_physics = self._physics_model.clone_for_training() if self._physics_model is not None else None
        train_kwargs = dict(
            energy_df=baseline_df,
            weather_df=weather_df,
            outdoor_df=None,
            weight_halflife_days=self._weight_halflife,
            canton=self._holiday_canton,
            country=self._holiday_country,
            ev_df=ev_df,
            sub_sensors_dict=sub_sensors_dict or None,
            away_df=away_df if not away_df.empty else None,
            presence_df=presence_df if not presence_df.empty else None,
            climate_dfs=climate_dfs or None,
            dhw_df=dhw_df if not dhw_df.empty else None,
            heating_active_df=heating_active_df if not heating_active_df.empty else None,
            program_histories=program_histories or None,
            room_areas=self._climate_room_areas or None,
            enable_regimes=self._enable_regimes,
            regime_count=self._regime_count,
            physics_model=new_physics,
            heating_buffer_temp_df=self._physics_heating_buffer_df,
            heating_feature_df=heating_feature_df,
            drop_features=self._drop_features,
            regime_temp_gate=self._regime_temp_gate,
        )
        capture_id = _capture_retrain_inputs(self, train_kwargs)
        trained = new_model.train(**train_kwargs)
        if trained:
            self._ml_model = new_model
            if new_physics is not None:
                self._physics_model.adopt_calibration(new_physics)
        if capture_id is not None:
            _finish_retrain_capture(self, capture_id)
        if trained:
            _LOGGER.info("Retrained. MAE: %s", self._ml_model.last_mae)
            self._last_adaptive_retrain = self._last_trained_local()
            self._heating_thresholds = new_thresholds
            heating_season.save_thresholds(new_thresholds, self._heating_thresholds_path)
        else:  # train() skipped (too few clean rows): keep the cooldown the caller set
            _LOGGER.info("Training skipped, the previous model stays in use.")

        try:
            ha_data.fetch_energy_history_15m(
                self,
                self._energy_sensor,
                cache_path=self._cache_path_15m,
                timezone=self._timezone,
                energy_unit=self._energy_unit,
            )
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("15m cache update failed (non-fatal): %s", exc)
        if not trained:
            return RetrainResult.FAILED, "too few complete hours"
        return RetrainResult.OK, ""

    def _update_sensors(self, *, after_retrain: bool = False) -> None:
        import numpy as np
        import pandas as pd

        # ── Fetch weather forecast ────────────────────────────────────────────
        forecast_df = weather.fetch_forecast(
            self._plz,
            self._lat,
            self._lon,
            self.args.get("srg_client_id"),
            self.args.get("srg_client_secret"),
            timezone=self._timezone,
        )
        # Read before _strip_tz/drop_dst_duplicates, which may drop DataFrame.attrs.
        _weather_source = forecast_df.attrs.get("weather_source")
        forecast_df = drop_dst_duplicates(_strip_tz(forecast_df, self._timezone))

        # ── Weather-provider outage: reuse the last good frame, else median imputation ──
        # (plan 2026-12-03-empty-weather-hold). getattr defaults keep plain test stubs working.
        # The one time of this update, read before the actuals: an update that crosses a full hour
        # must not lose the hour between the last actual and the first prediction.
        _now_aware = pd.Timestamp.now(tz=self._timezone)
        now_ts = _now_aware.tz_localize(None)
        _fetched_df = forecast_df
        _last_at = getattr(self, "_last_good_weather_at", None)
        forecast_df, _weather_mode = _select_forecast_frame(
            forecast_df,
            getattr(self, "_last_good_weather_df", None),
            _last_at,
            _now_aware,
            now_ts,
        )
        if _weather_mode != "fresh":
            # WARNING when an outage starts and when it worsens (cached -> degraded), INFO while it stays the same.
            _level = logging.INFO if getattr(self, "_weather_outage_mode", None) == _weather_mode else logging.WARNING
            self._weather_outage_mode = _weather_mode
            if _weather_mode == "cached":
                _LOGGER.log(
                    _level,
                    "No usable weather forecast (source %s) — reusing the frame fetched at %s",
                    _weather_source,
                    _last_at,
                )
                _weather_source = "cached"
            else:
                _LOGGER.log(
                    _level,
                    "No usable weather forecast (source %s) and no recent frame to reuse — weather imputed from "
                    "training medians; this hour is kept out of the accuracy history",
                    _weather_source,
                )

        # ── Fetch recent actuals ──────────────────────────────────────────────
        # Uses the lightweight fetch (last 2 days only) to stay well within
        # AppDaemon's 10s callback limit. Full 30-day resync happens in _retrain().
        _ev_actuals_df: pd.DataFrame | None = None
        _ev_covered_until = None
        try:
            full_actuals = ha_data.fetch_recent_energy(
                self,
                self._energy_sensor,
                cache_path=self._cache_path,
                timezone=self._timezone,
                energy_unit=self._energy_unit,
            )
            full_actuals = _strip_tz(full_actuals, self._timezone)

            # ── Solar / grid-export / battery target correction ───────────────
            # Mirrors _retrain()'s correction so recent_actuals (lag features) and
            # full_actuals (-> _actuals_history -> anomaly detector + MAE sensors)
            # use the same "true household consumption" definition the model was
            # trained on, instead of raw grid import (found 2026-07-16: battery
            # charging inflated raw grid import, causing false anomaly alerts).
            #
            # Must run BEFORE EV threshold detection below: once solar covers
            # part of the household load, raw grid-import gross_kwh during an
            # EV-charging hour can fall under ev_charging_threshold_kwh even
            # though corrected total consumption stays well above it (found
            # 2026-07-17). Detecting on corrected gross_kwh keeps such hours out
            # of _actuals_history regardless of how much of the charge came
            # from solar vs. grid.
            if not full_actuals.empty:
                correction_dfs = _fetch_correction_dfs(
                    self,
                    self._solar_sensor,
                    self._grid_export_sensor,
                    self._battery_charge_sensor,
                    self._battery_discharge_sensor,
                    self._cache_path.parent,
                    self._timezone,
                    ha_data.fetch_recent_sub_sensor,
                )
                if any(v is not None for v in correction_dfs.values()):
                    full_actuals = _apply_target_correction(
                        full_actuals,
                        solar_df=correction_dfs["solar_production.csv"],
                        grid_export_df=correction_dfs["grid_export.csv"],
                        battery_charge_df=correction_dfs["battery_charge.csv"],
                        battery_discharge_df=correction_dfs["battery_discharge.csv"],
                    )

            # Subtract EV from actuals so lag_24h pointing at a charging hour
            # doesn't inflate tomorrow's baseline prediction.
            if self._ev_charging_sensor:
                try:
                    _ev_recent = ha_data.fetch_recent_sub_sensor(
                        self, self._ev_charging_sensor, self._ev_charging_cache_path(), timezone=self._timezone
                    )
                    _ev_covered_until = self._ev_covered_until(
                        now_ts,
                        _ev_recent.attrs.get("request_failed", False),
                    )
                    _ev_actuals_df = _strip_tz(_ev_recent, self._timezone)
                except (OSError, ValueError, KeyError) as exc:
                    _LOGGER.warning(
                        "EV sensor %s recent fetch failed (%s) — falling back to threshold detection",
                        self._ev_charging_sensor,
                        exc,
                    )
                    _ev_actuals_df = pd.DataFrame()
                if not _ev_actuals_df.empty:
                    recent_actuals, ev_detected = ha_data.split_ev_charging_hybrid(
                        full_actuals,
                        _ev_actuals_df,
                        self._ev_threshold,
                        charger_kw=self._ev_charger_kw,
                        covered_until=_ev_covered_until,
                    )
                else:
                    _ev_actuals_df = None
                    recent_actuals, ev_detected = ha_data.split_ev_charging(
                        full_actuals, self._ev_threshold, charger_kw=self._ev_charger_kw
                    )
            else:
                recent_actuals, ev_detected = ha_data.split_ev_charging(
                    full_actuals, self._ev_threshold, charger_kw=self._ev_charger_kw
                )
        except units.UnsupportedUnit:
            raise  # without the main meters there is no forecast
        except (OSError, ValueError, KeyError, AttributeError) as exc:
            _LOGGER.warning("Could not fetch recent actuals for lag features: %s", exc)
            recent_actuals = None
            full_actuals = None
            ev_detected = None

        ev_mae_excluded: set = _ev_mae_excluded_hours(ev_detected)
        ev_sensor_kwh: dict = _ev_sensor_kwh_by_hour(ev_detected)

        sub_sensors_recent: dict = {}
        for entity_id in self._sub_energy_sensors:
            prefix = self._sub_sensor_prefix(entity_id)
            cache_path = self._sub_sensor_cache_path(entity_id)
            program_entity_id = self._program_sensors.get(entity_id)
            try:
                sub_df = ha_data.fetch_recent_sub_sensor(
                    self,
                    entity_id,
                    cache_path,
                    timezone=self._timezone,
                    program_entity_id=program_entity_id,
                )
                sub_df = _strip_tz(sub_df, self._timezone)
                sub_sensors_recent[prefix] = sub_df
            except (OSError, KeyError, ValueError) as exc:
                _LOGGER.warning("Sub-sensor %s recent fetch failed: %s", entity_id, exc)

        if self._baseline_mode and sub_sensors_recent:
            if recent_actuals is not None:
                recent_actuals, _ = _subtract_sub_sensors(recent_actuals, self._subtract_only_dict(sub_sensors_recent))

        live_temp = self._read_live_temp()
        away_series = self._build_away_prediction_series(now_ts)
        people_home_series = self._build_people_home_prediction_series(now_ts)

        # ── Stage 2: Climate & DHW Recent Fetch ──────────────────────────────
        climate_recent: dict[str, Any] = {}
        for entity_id in self._climate_entities:
            c_path = self._climate_cache_path(entity_id)
            try:
                c_df = ha_data.fetch_recent_climate(self, entity_id, c_path, timezone=self._timezone)
                if not c_df.empty:
                    climate_recent[entity_id] = _strip_tz(c_df, self._timezone)
            except (OSError, KeyError, ValueError) as exc:
                _LOGGER.warning("Climate %s recent fetch failed: %s", entity_id, exc)

        dhw_recent = pd.DataFrame()
        if self._dhw_buffer_sensor:
            dhw_path = self._generic_sensor_cache_path(self._dhw_buffer_sensor, prefix="dhw")
            try:
                dhw_recent = ha_data.fetch_recent_generic_sensor(
                    self, self._dhw_buffer_sensor, dhw_path, column_name="buffer_temp", timezone=self._timezone
                )
                if not dhw_recent.empty:
                    dhw_recent = _strip_tz(dhw_recent, self._timezone)
            except (OSError, KeyError, ValueError) as exc:
                _LOGGER.warning("DHW %s recent fetch failed: %s", self._dhw_buffer_sensor, exc)

        if self._heating_active_entity:
            ha_path = self._generic_sensor_cache_path(self._heating_active_entity, prefix="heating_active")
            try:
                ha_data.fetch_recent_generic_sensor(
                    self,
                    self._heating_active_entity,
                    ha_path,
                    column_name="heating_active",
                    timezone=self._timezone,
                )
            except (OSError, KeyError, ValueError) as exc:
                _LOGGER.warning("Heating active %s recent fetch failed: %s", self._heating_active_entity, exc)

        # ── Physics: keep DHW tank / heating buffer data
        # fresh every hourly cycle, independent of the weekly/adaptive retrain ──
        self._fetch_physics_sensor_histories(recent_only=True, dhw_df=dhw_recent)

        # ── Hand-configured known-bad date ranges (hardware faults, etc.) ────
        # Applied to recent_actuals (feeds lag/rolling features for live
        # prediction) so an active fault doesn't feed the model corrupted
        # readings it was trained to treat as NaN during the same window.
        # Does NOT extend to full_actuals (anomaly/MAE sensors) — spec §6.
        if recent_actuals is not None and not recent_actuals.empty:
            excluded_ranges = ha_data.load_excluded_ranges(
                self._cache_path.parent / "excluded_ranges.csv",
                self._timezone,
                _LOGGER,
                warned=self._excluded_range_warned,
            )
            recent_actuals = ha_data.filter_excluded_ranges(
                recent_actuals, excluded_ranges, _LOGGER, warned=self._excluded_range_warned
            )

        # An early retrain comes before the prediction, so that the update uses one model.
        if _weather_mode == "fresh":  # with a weather outage the retrain would fail as well
            _actuals_for_retrain = (
                recent_actuals[~pd.to_datetime(recent_actuals["timestamp"]).dt.floor("1h").isin(ev_mae_excluded)]
                if (recent_actuals is not None and not recent_actuals.empty and ev_mae_excluded)
                else recent_actuals
            )
            self._maybe_adaptive_retrain(_actuals_for_retrain)
        model = self._ml_model  # one model for the whole update; a retrain may replace it meanwhile

        # ── Heating active projection (after an early retrain, which learns new thresholds) ──────────────────
        heating_active_series = None
        heating_setpoint_on = None
        heating_setpoint_off = None
        if self._heating_active_entity or self._heating_thresholds.label_source == "meter":
            try:
                heating_active_series, heating_setpoint_on, heating_setpoint_off = (
                    self._build_heating_active_projection(forecast_df, climate_recent, sub_sensors_recent, now_ts)
                )
            except Exception as exc:  # noqa: BLE001
                _LOGGER.warning("Heating active projection failed: %s", exc)

        # Cache inputs for scenario/what-if API (Stage 4)
        self._cached_forecast_df = forecast_df
        self._cached_live_temp = live_temp
        self._cached_recent_actuals = recent_actuals
        self._cached_sub_sensors = sub_sensors_recent or None
        self._cached_away_series = away_series
        self._cached_people_home = people_home_series
        self._cached_climate_recent = climate_recent or None
        self._cached_dhw_recent = dhw_recent if not dhw_recent.empty else None
        self._cached_heating_active_series = heating_active_series
        self._cached_heating_setpoints = (heating_setpoint_on, heating_setpoint_off)

        # Build the 48h feature matrix once; predict/predict_intervals/shap_summary
        # all receive the pre-computed result to avoid triple feature engineering.
        predict_kwargs = {
            "forecast_df": forecast_df,
            "live_temp": live_temp,
            "recent_actuals": recent_actuals,
            "sub_sensors_recent": sub_sensors_recent or None,
            "away_series": away_series,
            "people_home_series": people_home_series,
            "climate_recent": climate_recent or None,
            "dhw_recent": dhw_recent if not dhw_recent.empty else None,
            "room_areas": self._climate_room_areas or None,
            "heating_active_series": heating_active_series,
            "setpoint_on": heating_setpoint_on,
            "setpoint_off": heating_setpoint_off,
            "heating_buffer_temp_recent": self._physics_heating_buffer_df,
        }
        _capture_snapshot = _snapshot_predict_inputs(self, predict_kwargs, now_ts, model)
        _prepared = model._prepare_prediction_X(
            now=now_ts,
            **predict_kwargs,
        )
        _regime_info = dict(getattr(model, "_last_regime_info", None) or {})

        predictions = model.predict(
            **predict_kwargs,
            _prepared=_prepared,
        )
        _model_predictions = predictions.copy() if _capture_snapshot is not None else None
        predictions["timestamp"] = pd.to_datetime(predictions["timestamp"]).dt.tz_localize(None)

        # ── Goal 1: deterministic post-model DHW override correction ──────────
        # Added unconditionally to the model's already-final output — never fed
        # back into the trained model, so double-counting is
        # structurally impossible (spec's Design section). Direct fix for the
        # 2026-08-04 live bug: a committed override must move the published
        # forecast by its true expected kWh amount, independent of whatever
        # weight the trained model happens to give the override features.
        # _override_delta stays None when there's no physics model or no forecast row
        # at or after the first predicted hour.
        _override_delta = None
        if self._physics_model is not None:
            # forecast_df carries a past tail (fetch_open_meteo past_days=3). Simulating over it
            # seeds the tank from days ago and lets a finished override, which committed_override
            # keeps, shift future reheats by ±1 kWh. The correction only applies to overrides still
            # ahead: once an override's hour has passed, its modelled tail is deliberately dropped.
            _serving_df = forecast_df[pd.to_datetime(forecast_df["timestamp"]) >= predictions["timestamp"].iloc[0]]
            if not _serving_df.empty:
                _override_timestamps = pd.DatetimeIndex(_serving_df["timestamp"])
                # t_ambient for the DHW ODE is INDOOR air (the room the tank stands in),
                # derived through the same climate-projection path as the forecast
                # features — not raw outdoor temperature
                # (final-review #2). Feeding outdoor temp here modelled a tank standing
                # outside, inflating standing losses and therefore the correction itself.
                _t_ambient = self._physics_model._t_indoor_for_window(
                    climate_recent or None,
                    _override_timestamps,
                    pd.Series(_serving_df["temp_c"].values, index=_override_timestamps),
                    room_areas=self._climate_room_areas or None,
                    heating_active_series=heating_active_series,
                    setpoint_on=heating_setpoint_on,
                    setpoint_off=heating_setpoint_off,
                )
                _initial_t_tank = self._physics_model._initial_t_tank_for_window(
                    dhw_recent if not dhw_recent.empty else None, _override_timestamps
                )
                _override_delta = self._physics_model.compute_serving_override_delta(
                    _override_timestamps, _t_ambient, _initial_t_tank
                )
                # Floored at zero, same as model.py's own `np.maximum(0, preds)`: this is a
                # SIGNED delta applied to an already-final forecast with nothing downstream of
                # it, so without the floor a large negative correction publishes a visibly
                # negative hourly forecast (final-review #4).
                predictions["predicted_kwh"] = np.maximum(
                    0.0,
                    predictions["predicted_kwh"].to_numpy()
                    + _override_delta.reindex(pd.DatetimeIndex(predictions["timestamp"])).fillna(0.0).to_numpy(),
                )

        try:
            self._publish_thermal_pressure(model, forecast_df, now_ts)
        except Exception as exc:  # noqa: BLE001 — a side value must not stop the forecast
            _LOGGER.warning("Thermal pressure not published: %s", exc)

        intervals = model.predict_intervals(
            forecast_df,
            live_temp,
            recent_actuals,
            sub_sensors_recent=sub_sensors_recent or None,
            away_series=away_series,
            people_home_series=people_home_series,
            climate_recent=climate_recent or None,
            dhw_recent=dhw_recent if not dhw_recent.empty else None,
            room_areas=self._climate_room_areas or None,
            heating_active_series=heating_active_series,
            setpoint_on=heating_setpoint_on,
            setpoint_off=heating_setpoint_off,
            _prepared=_prepared,
        )
        if intervals is not None:
            intervals["timestamp"] = pd.to_datetime(intervals["timestamp"]).dt.tz_localize(None)
            # Shift P10/P90 by the same DHW override delta the point forecast got, before they are stored or aggregated.
            if _override_delta is not None:
                intervals = _safe_shift_intervals(intervals, _override_delta)

        # ── Store predictions for adaptive retrain tracking ───────────────────
        # Median-weather hours (degraded) stay out: they would inflate live MAE and could trigger an adaptive retrain.
        if _weather_mode != "degraded":
            _old_pred_keys = set(self._pred_history)
            self._pred_history = _accumulate_pred_history(self._pred_history, predictions, now_ts)
            self._pred_trained = {ts: mark for ts, mark in self._pred_trained.items() if ts in self._pred_history}
            self._pred_trained |= dict.fromkeys(set(self._pred_history) - _old_pred_keys, str(model.last_trained))
            try:
                self._band_history = _accumulate_band_history(
                    self._band_history, intervals, set(self._pred_history) - _old_pred_keys, now_ts
                )
            except Exception as exc:  # band history must never break a forecast update
                _LOGGER.warning("Band history accumulation failed: %s", exc)

        # ── Populate rolling actuals history for mae_7d / mae_30d sensors (#41, #117) ─
        # keep-last semantics: fresher actuals overwrite older ones for the same hour.
        # Stored kWh = target-corrected consumption minus the baseline_mode sub-meters
        # (same set as the training target) minus wallbox EV kWh.
        # Wallbox-sensor EV hours are stored net of the exact wallbox kWh; threshold-inferred
        # EV hours (+-1 h) are excluded. Keep-last means a late wallbox reading self-corrects.
        # While the one-time migration is pending, history stays GROSS (no sub-meter
        # subtraction) so the migration converts every stored hour exactly once.
        _score_subs = (
            self._subtract_only_dict(sub_sensors_recent) if (self._baseline_mode and sub_sensors_recent) else None
        )
        if not self._actuals_on_target_basis:
            if self._baseline_mode:
                _expected = {self._sub_sensor_prefix(e) for e in self._sub_energy_sensors} - {
                    self._sub_sensor_prefix(e) for e in self._baseline_included_sensors
                }
            else:
                _expected = set()
            _migrated, _done = _migrate_actuals_to_target(self._actuals_history, _score_subs, _expected)
            if not _done:
                _missing = frozenset(_missing_sub_prefixes(_score_subs, _expected))
                if _missing != self._actuals_migration_warned:
                    self._actuals_migration_warned = _missing
                    _LOGGER.warning(
                        "Actuals migration to the training-target basis is waiting for sub-meter history: %s; "
                        "scoring stays on the old basis until it loads",
                        ", ".join(sorted(_missing)),
                    )
            else:
                self._actuals_migration_warned = frozenset()
                _removed = sum(self._actuals_history.get(k, 0.0) - v for k, v in _migrated.items())
                self._actuals_history = _migrated
                self._actuals_on_target_basis = True
                _LOGGER.info(
                    "Stored actuals migrated to the training-target basis "
                    "(%d hours, %.2f kWh appliance energy removed)",
                    len(_migrated),
                    _removed,
                )
        if full_actuals is not None and not full_actuals.empty:
            # Retroactively evict EV hours + neighbors already in actuals_history.
            # Handles stale partials stored before the session was fully detected and
            # ramp-down hours stored before adjacent exclusion kicked in.
            for _ts in ev_mae_excluded:
                self._actuals_history.pop(_ts, None)
            self._actuals_history.update(
                _scoring_actuals(
                    full_actuals,
                    _score_subs if self._actuals_on_target_basis else None,
                    ev_mae_excluded,
                    ev_sensor_kwh,
                    now_ts.floor("1h"),
                )
            )
        actuals_cutoff = now_ts.floor("1h") - pd.Timedelta(days=30)
        self._actuals_history = {
            ts: kwh for ts, kwh in self._actuals_history.items() if pd.Timestamp(ts) >= actuals_cutoff
        }

        self._save_pred_history()

        # ── Compute rolling MAE sensors (#41) ────────────────────────────────
        actuals_hist_df = None
        if self._actuals_history:
            actuals_hist_df = pd.DataFrame(
                [(ts, kwh) for ts, kwh in self._actuals_history.items()],
                columns=["timestamp", "gross_kwh"],
            )
        cutoff_7d = now_ts.floor("1h") - pd.Timedelta(days=7)
        pred_hist_7d = {ts: kwh for ts, kwh in self._pred_history.items() if pd.Timestamp(ts) >= cutoff_7d}
        mae_7d, n_7d = _compute_live_mae(pred_hist_7d, actuals_hist_df)
        mae_30d, n_30d = _compute_live_mae(self._pred_history, actuals_hist_df)

        # ── Relative MAE sensors (#54) ──────────────────────────────────────────
        actuals_7d = [v for ts, v in self._actuals_history.items() if pd.Timestamp(ts) >= cutoff_7d]
        actuals_30d = list(self._actuals_history.values())
        mean_7d = float(np.mean(actuals_7d)) if actuals_7d else float("nan")
        mean_30d = float(np.mean(actuals_30d)) if actuals_30d else float("nan")
        mae_7d_pct = round(mae_7d / mean_7d * 100, 2) if mean_7d > 0 and not math.isnan(mae_7d) else float("nan")
        mae_30d_pct = round(mae_30d / mean_30d * 100, 2) if mean_30d > 0 and not math.isnan(mae_30d) else float("nan")

        # ── Anomaly detection (#39) ───────────────────────────────────────────
        is_anomaly, anomaly_residual, anomaly_std, anomaly_n = _compute_anomaly(
            self._pred_history,
            self._actuals_history,
            self._anomaly_sigma_threshold,
            now_ts=now_ts,
        )

        # ── SHAP feature importance (#42) ─────────────────────────────────────
        shap_data: dict = {}
        if self._shap_top_n > 0:
            try:
                shap_data = model.shap_summary(
                    forecast_df,
                    live_temp,
                    recent_actuals,
                    sub_sensors_recent=sub_sensors_recent or None,
                    away_series=away_series,
                    people_home_series=people_home_series,
                    climate_recent=climate_recent or None,
                    dhw_recent=dhw_recent if not dhw_recent.empty else None,
                    room_areas=self._climate_room_areas or None,
                    n=self._shap_top_n,
                    heating_buffer_temp_recent=self._physics_heating_buffer_df,
                    _prepared=_prepared,
                )
            except Exception as exc:  # noqa: BLE001
                _LOGGER.warning("SHAP summary failed: %s", exc)

        # ── Block band calibration (#121) ─────────────────────────────────────
        band_cal, band_status = _fit_band_calibration(
            self._pred_history, self._band_history, self._actuals_history, now_ts, self._actuals_on_target_basis
        )

        # ── Aggregate and publish ─────────────────────────────────────────────
        aggregated = self._aggregate(
            predictions,
            full_actuals,
            live_temp,
            intervals=intervals,
            sub_sensors_recent=sub_sensors_recent or None,
            ev_actuals_df=_ev_actuals_df,
            band_cal=band_cal,
            band_status=band_status,
            ev_covered_until=_ev_covered_until,
            now_aware=_now_aware,
        )
        _bands = aggregated["bands"]
        self._last_band_log_key = _log_band_status(_bands, self._last_band_log_key)
        if any(q is not None and q > INTERVAL_CAL_Q_WARN for q in (_bands["q_up_pool"], _bands["q_dn_pool"])):
            _LOGGER.warning(
                "Interval calibration factor above %s: q_up_pool=%s q_dn_pool=%s",
                INTERVAL_CAL_Q_WARN,
                _bands["q_up_pool"],
                _bands["q_dn_pool"],
            )
        try:
            _append_regime_log(
                REGIME_LOG_PATH,
                _build_regime_log_record(
                    _now_aware.isoformat(),  # tz-aware: DST fall-back safe
                    model.last_trained,
                    _tomorrow_local_date(now_ts),
                    round(float(aggregated["tomorrow"]), 3),
                    _regime_info,
                ),
            )
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("regime_log record failed: %s", exc)
        _write_predict_capture(
            self,
            _capture_snapshot,
            _model_predictions,
            predictions,
            aggregated,
            weather_source=_weather_source,
            after_retrain=after_retrain,
        )
        aggregated["shap_top_features"] = shap_data
        aggregated["shap_narrative"] = _build_shap_narrative(shap_data)
        aggregated["mae_7d"] = mae_7d
        aggregated["mae_7d_pct"] = mae_7d_pct
        aggregated["mae_30d"] = mae_30d
        aggregated["mae_30d_pct"] = mae_30d_pct
        aggregated["mae_7d_n_pairs"] = n_7d
        aggregated["mae_30d_n_pairs"] = n_30d
        try:
            aggregated.update(_accuracy_windows(self._pred_history, self._actuals_history, now_ts))
        except Exception as exc:  # never let the new metrics stop the forecast publish
            _LOGGER.warning("Accuracy metrics failed: %s", exc)
        try:
            aggregated["forecast_history"] = _forecast_history(
                self._pred_history, self._actuals_history, now_ts, self._timezone, self._actuals_on_target_basis
            )
        except Exception as exc:  # history must never stop the forecast publish
            _LOGGER.warning("Forecast history failed: %s", exc)
        aggregated["is_anomaly"] = is_anomaly
        aggregated["anomaly_residual"] = anomaly_residual
        aggregated["anomaly_std"] = anomaly_std
        aggregated["anomaly_n"] = anomaly_n
        self._publish(aggregated, model)
        self._forecast_published()
        if _weather_mode == "fresh":  # only after a successful publish (an exception above leaves it unset)
            self._last_good_weather_df = _fetched_df
            self._last_good_weather_at = _now_aware
            self._weather_outage_mode = None

        try:
            ha_data.fetch_recent_energy_15m(
                self,
                self._energy_sensor,
                cache_path=self._cache_path_15m,
                timezone=self._timezone,
                energy_unit=self._energy_unit,
            )
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("15m cache hourly update failed (non-fatal): %s", exc)

    def _ev_covered_until(self, now_ts: Any, request_failed: bool = False) -> Any:
        """Return the last hour for which the wallbox counter is known, or None.

        An idle wallbox writes no new values. While its state is a number, every
        hour without a row was an hour without charging, unless the history request
        failed. During a dropout the last known hour still counts, so days of known
        idle time are not judged again.
        """
        import pandas as pd

        try:
            known = math.isfinite(float(self.get_state(self._ev_charging_sensor)))
        except (TypeError, ValueError):
            known = False
        if known and not request_failed:
            self._ev_last_known_hour = pd.Timestamp(now_ts).floor("1h")
        return self._ev_last_known_hour

    def _read_live_temp(self) -> float | None:
        if not self._outdoor_sensor:
            return None
        state = self.get_state(self._outdoor_sensor)
        if state in (None, "unavailable", "unknown"):
            return None
        try:
            unit = self.get_state(self._outdoor_sensor, attribute="unit_of_measurement")
            value = units.to_celsius(float(state), unit)
        except (ValueError, TypeError):
            return None
        return value if LIVE_TEMP_RANGE[0] <= value <= LIVE_TEMP_RANGE[1] else None  # also excludes nan

    @staticmethod
    def _parse_room_areas(raw: Any) -> dict[str, float]:
        """Validate and coerce ``climate_room_areas`` from apps.yaml.

        Expects a dict ``{entity_id: float}``. Non-numeric values are silently
        dropped (invalid entries must not crash the app on startup).
        """
        if not isinstance(raw, dict):
            return {}
        result: dict[str, float] = {}
        for eid, area in raw.items():
            try:
                val = float(area)
                if val > 0:
                    result[str(eid)] = val
            except (TypeError, ValueError):
                pass
        return result

    def _build_away_prediction_series(self, now_ts: Any) -> Any:
        """Return a 48-value pd.Series (indexed by naive prediction timestamps) of is_away flags.

        Logic:
        - Entity is "off" (or not configured)  → all zeros.
        - Entity is "on", no return entity or return datetime already past → all ones.
        - Entity is "on", return datetime in the future → 1 before return_dt, 0 at/after.
        """
        import pandas as pd

        future_hours = pd.date_range(start=pd.Timestamp(now_ts).floor("1h"), periods=48, freq="1h")
        is_away = pd.Series(0, index=future_hours, dtype=int)

        if not self._away_mode_entity:
            return is_away

        state = self.get_state(self._away_mode_entity)
        if state not in ("on",):
            return is_away  # "off", "unavailable", "unknown", None → all zeros

        # Entity is "on" — determine when the away period ends
        return_dt: pd.Timestamp | None = None
        if self._away_return_entity:
            try:
                raw_return = self.get_state(self._away_return_entity)
                if raw_return not in (None, "unavailable", "unknown", ""):
                    return_dt = pd.Timestamp(raw_return)
                    # Strip tz if present, normalise to naive Europe/Zurich
                    if return_dt.tzinfo is not None:
                        return_dt = return_dt.tz_convert(self._timezone).tz_localize(None)
            except (ValueError, TypeError) as exc:
                _LOGGER.warning("Could not parse away_return_entity state as datetime: %s", exc)
                return_dt = None

        if return_dt is None or return_dt <= pd.Timestamp(now_ts):
            # No valid return time → away for the whole 48h window
            is_away[:] = 1
        else:
            is_away[future_hours < return_dt] = 1

        return is_away

    def _build_people_home_prediction_series(self, now_ts: Any) -> Any:
        """Return a 48-value pd.Series (indexed by naive prediction timestamps) of people_home counts.

        Counts how many person entities in _presence_sensors are currently in state "home",
        returns a constant Series with that count replicated across all 48 hours.
        If no sensors are configured, returns all zeros.
        """
        import pandas as pd

        future_hours = pd.date_range(start=pd.Timestamp(now_ts).floor("1h"), periods=48, freq="1h")

        if not self._presence_sensors:
            return pd.Series(0, index=future_hours, dtype=int)

        # Count how many person entities are currently home
        n_home = sum(1 for entity_id in self._presence_sensors if self.get_state(entity_id) == PRESENCE_STATE_HOME)

        return pd.Series(n_home, index=future_hours, dtype=int)

    def _heating_prior_and_today(self, sub_sensors_recent: dict | None) -> tuple[int, int | None]:
        """(prior_state, today_state) for heating_season.project_heating_active.

        Meter tier: prior = yesterday's meter heating-day label, today = 1 once today's heating
        energy passes METER_DAY_KWH. Entity tier: the live switch state is both. An unknown /
        unavailable entity yields prior 0 and lets the daily rule decide today.
        """
        import pandas as pd

        entity_state: int | None = None
        if self._heating_active_entity:
            raw = self.get_state(self._heating_active_entity)
            if raw in ("on", "1", "true", "True"):
                entity_state = 1
            elif raw in ("off", "0", "false", "False"):
                entity_state = 0
        if self._heating_thresholds.label_source == "meter":
            meter_entity = self._physics_config.get("heating_sub_meter_sensor")
            meter_df = (sub_sensors_recent or {}).get(self._sub_sensor_prefix(meter_entity)) if meter_entity else None
            now = pd.Timestamp.now(tz=self._timezone).tz_localize(None)
            prior, today = heating_season.meter_prior_and_today(meter_df, now)
            if prior is None:
                prior = entity_state if entity_state is not None else 0
            return prior, today
        return (entity_state if entity_state is not None else 0), entity_state

    def _heating_season_attr(self) -> dict | None:
        """Learned/config heating thresholds for the energy_forecast_today attributes (None when unused)."""
        from dataclasses import asdict

        t = self._heating_thresholds
        if not self._heating_active_entity and t.label_source != "meter":
            return None
        return asdict(t)

    def _build_heating_active_projection(
        self,
        forecast_df: Any,
        climate_recent: dict[str, Any],
        sub_sensors_recent: dict | None = None,
        now_ts: Any = None,
    ) -> tuple[Any, float, float]:
        """Return (heating_active_series, setpoint_on, setpoint_off) for 48-hour window.

        heating_active_series: pd.Series[int] indexed by naive hourly timestamps (1=heating on).
        setpoint_on/off: live values derived from climate entities when available, else config defaults.
        Projects future heating state with the daily-mean rule in heating_season.py
        (learned or configured thresholds in self._heating_thresholds).
        """
        import numpy as np
        import pandas as pd

        now_naive = pd.Timestamp.now(tz=self._timezone).tz_localize(None) if now_ts is None else now_ts

        prior_state, today_state = self._heating_prior_and_today(sub_sensors_recent)
        active = bool(today_state if today_state is not None else prior_state)

        # Derive setpoint_on / setpoint_off from live climate entity data when available
        live_setpoints = []
        for eid, cdf in (climate_recent or {}).items():
            if cdf is not None and not cdf.empty and "setpoint" in cdf.columns:
                # Skip entity-unavailable (NaN) rows: float(nan) doesn't raise, and one NaN would make the
                # mean — and so setpoint_on/off for the indoor projection — NaN (same rule as _project_indoor_temps).
                valid = cdf.dropna(subset=["setpoint"])
                if valid.empty:
                    continue
                latest_sp = valid.sort_values("timestamp").iloc[-1]["setpoint"]
                try:
                    live_setpoints.append(float(latest_sp))
                except (TypeError, ValueError):
                    pass

        live_setpoint = float(np.mean(live_setpoints)) if live_setpoints else None

        if active:
            s_on = live_setpoint if live_setpoint is not None else self._heating_setpoint_on
            s_off = self._heating_setpoint_off
        else:
            s_off = live_setpoint if live_setpoint is not None else self._heating_setpoint_off
            s_on = self._heating_setpoint_on

        heating_active_series = heating_season.project_heating_active(
            now_naive, forecast_df, prior_state, self._heating_thresholds, today_state=today_state
        )
        return heating_active_series, float(s_on), float(s_off)

    def _maybe_adaptive_retrain(self, actuals_df: Any) -> None:
        """Trigger an early retrain if live MAE exceeds threshold × CV MAE."""
        import pandas as pd

        cv_mae = self._ml_model.last_cv_mae
        if cv_mae is None or self._adaptive_retrain_threshold == 0:  # 0 = disabled
            return
        # Use configured local time (tz-naive) consistent with pipeline timestamps.
        # datetime.now() would use system time, which is UTC in Docker/HA and
        # causes the cooldown to fire up to ±2h early/late and wrong during DST.
        _now = pd.Timestamp.now(self._timezone).tz_localize(None)
        hours_since = (_now - self._last_adaptive_retrain).total_seconds() / 3600
        if hours_since < 24:
            return
        if self._rollback_holds():
            return
        current = str(self._ml_model.last_trained)
        own = {ts: kwh for ts, kwh in self._pred_history.items() if self._pred_trained.get(ts) == current}
        live_mae, n_pairs = _compute_live_mae(own, actuals_df)
        if n_pairs < 24:
            return
        if live_mae > self._adaptive_retrain_threshold * cv_mae:
            if not self._lock.acquire(blocking=False):
                _LOGGER.debug("Adaptive retrain deferred — training lock busy (scheduled retrain in progress).")
                return
            try:
                _LOGGER.warning(
                    "Adaptive retrain triggered: live_MAE=%.4f > %.4f× cv_MAE=%.4f (over %d matched hours)",
                    live_mae,
                    self._adaptive_retrain_threshold,
                    cv_mae,
                    n_pairs,
                )
                self._last_adaptive_retrain = pd.Timestamp.now(self._timezone).tz_localize(None)
                self._run_retrain()
            finally:
                self._lock.release()

    # ── Sensor publishing ─────────────────────────────────────────────────────

    def _cleanup_legacy_states(self) -> None:
        """Remove AppDaemon-managed states for sensors now served via MQTT Discovery.

        Called at startup when mqtt_discovery=True to eliminate ghost entities left
        over from a previous run with mqtt_discovery=False.
        """
        legacy_ids: list[str] = [
            "sensor.energy_forecast_setup_status",
            "sensor.energy_forecast_next_1h",
            "sensor.energy_forecast_next_3h",
            "sensor.energy_forecast_today",
            "sensor.energy_forecast_tomorrow",
            "sensor.energy_forecast_hourly",
            "sensor.energy_forecast_ev_today",
            "sensor.energy_forecast_ev_yesterday",
            "sensor.energy_forecast_model_mae",
            # Rolling MAE sensors (#41)
            "sensor.energy_forecast_mae_7d",
            "sensor.energy_forecast_mae_30d",
            # Relative MAE sensors (#54)
            "sensor.energy_forecast_relative_mae_7d",
            "sensor.energy_forecast_relative_mae_30d",
            # Block / daily accuracy sensors (#114)
            "sensor.energy_forecast_block_mae_7d",
            "sensor.energy_forecast_block_mae_30d",
            "sensor.energy_forecast_daily_bias_7d",
            "sensor.energy_forecast_daily_bias_30d",
            # Anomaly detection sensor (#39)
            "binary_sensor.energy_forecast_unusual_consumption",
            # Interval sensors
            "sensor.energy_forecast_next_3h_low",
            "sensor.energy_forecast_next_3h_high",
            "sensor.energy_forecast_today_low",
            "sensor.energy_forecast_today_high",
            "sensor.energy_forecast_tomorrow_low",
            "sensor.energy_forecast_tomorrow_high",
            # Thermal pressure sensor (now served via MQTT)
            "sensor.energy_forecast_thermal_pressure_net",
            # Physics baseline / ML adjustment sensors (now served via MQTT)
            "sensor.energy_forecast_physics_base_today",
            "sensor.energy_forecast_ml_adjustment_today",
            # Scenario sensors (now served via MQTT when mqtt_discovery=True)
            "sensor.energy_forecast_scenario_today",
            "sensor.energy_forecast_scenario_tomorrow",
            "sensor.energy_forecast_scenario_delta_today",
        ]
        # Block sensors
        for day in ("today", "tomorrow"):
            for slot in BLOCK_SLOTS:
                legacy_ids.append(f"sensor.energy_forecast_{day}_{slot}")
                legacy_ids.append(f"sensor.energy_forecast_{day}_{slot}_10th_pct")
                legacy_ids.append(f"sensor.energy_forecast_{day}_{slot}_90th_pct")
        # Scenario block sensors
        for slot in BLOCK_SLOTS:
            legacy_ids.append(f"sensor.energy_forecast_scenario_today_{slot}")

        for entity_id in legacy_ids:
            try:
                if self.entity_exists(entity_id):
                    self.remove_entity(entity_id)
            except Exception:  # noqa: BLE001
                pass

    def _read_live_rooms(self) -> dict[str, RoomNow | None]:
        """Temperature and setpoint of each room as Home Assistant shows them; None without a usable reading.

        A room whose thermostat is switched off is not in the result: it wants no heat, whatever its old target is.
        """
        rooms: dict[str, RoomNow | None] = {}
        unit = ha_data.climate_unit(self) if self._climate_entities else ""
        for entity_id in self._climate_entities:
            rooms[entity_id] = None
            try:
                full = self.get_state(entity_id, attribute="all") or {}
                if full.get("state") == "off":
                    del rooms[entity_id]
                    continue
                if full.get("state") in (None, "unavailable", "unknown"):
                    continue
                attributes = full.get("attributes") or {}
                current, setpoint = float(attributes["current_temperature"]), float(attributes["temperature"])
                room = RoomNow(units.to_celsius(current, unit), units.to_celsius(setpoint, unit))
                if math.isfinite(room.current_temp) and math.isfinite(room.setpoint):
                    rooms[entity_id] = room
            except (KeyError, TypeError, ValueError):
                pass  # no usable numbers
            except Exception as exc:  # noqa: BLE001
                _LOGGER.warning("Climate %s could not be read: %s", entity_id, exc)
        return rooms

    def _publish_thermal_pressure(self, model: EnergyForecastModel | None, forecast_df: Any, now_ts: Any) -> None:
        """Publish the current heating demand of the rooms, minus the gain from the sun."""
        model = self._ml_model if model is None else model
        now = current_thermal_pressure(
            self._read_live_rooms(),
            self._climate_room_areas or None,
            _radiation_of_hour(forecast_df, now_ts),
            now_ts.hour,
        )
        attrs = {
            "tau_hours": model._tau_hours,  # None as it is; consumers distinguish None from 0.0
            "unit_of_measurement": "°C",
            "friendly_name": "Thermal Pressure (net)",
            "gross": None if now is None else round(now.gross, 3),
            "solar_known": None if now is None else now.solar_known,
            "rooms_used": 0 if now is None else now.rooms_used,
            "rooms_total": len(self._climate_entities),
        }
        unique_id = "energy_forecast_thermal_pressure_net"
        if not self._mqtt_discovery:
            state = "unavailable" if now is None else str(round(now.net, 3))
            self.set_state(f"sensor.{unique_id}", state=state, attributes=attrs)
            return
        if now is None:
            self._mqtt_set_sensor_raw(unique_id, "None")  # Home Assistant shows this text as "unknown"
        else:
            self._mqtt_set_sensor(unique_id, now.net)
        self._mqtt_publish_sensor_attributes(unique_id, attrs)

    def _publish_unavailable(self) -> None:
        if self._mqtt_discovery:
            return  # availability topic serves this purpose in MQTT mode
        for slot in ["next_1h", "next_3h", "today", "tomorrow"]:
            self.set_state(
                f"sensor.energy_forecast_{slot}",
                state="unavailable",
                attributes={
                    "unit_of_measurement": "kWh",
                    "friendly_name": f"Energy Forecast {slot.title().replace('_', ' ')}",
                    "unique_id": f"energy_forecast_{slot}",
                    "icon": "mdi:lightning-bolt",
                },
                replace=True,
            )
        self.set_state(
            "sensor.energy_forecast_hourly",
            state="unavailable",
            attributes=_HOURLY_SENSOR_ATTRS,
            replace=True,
        )
        for day in ("today", "yesterday"):
            self.set_state(
                f"sensor.energy_forecast_ev_{day}",
                state="unavailable",
                attributes={
                    "unit_of_measurement": "kWh",
                    "friendly_name": f"EV Charging Detected {day.title()}",
                    "unique_id": f"energy_forecast_ev_{day}",
                    "icon": "mdi:car-electric",
                },
                replace=True,
            )

    def _publish(self, data: dict, model: EnergyForecastModel | None = None) -> None:
        model = self._ml_model if model is None else model
        trained_str = model.last_trained.strftime("%Y-%m-%d %H:%M") if model.last_trained != datetime.min else "never"
        base_attrs = {
            "unit_of_measurement": "kWh",
            "attribution": ATTRIBUTION,
            "model_engine": str(model.engine),
            "last_trained": trained_str,
        }

        def safe_set(
            entity_id: str, value: Any, friendly_name: str, extra_attrs: dict | None = None, icon: str | None = None
        ) -> None:
            val = _num_or_none(value)
            if self._mqtt_discovery:
                self._mqtt_set_sensor(entity_id.split(".", 1)[-1], val)
            else:
                attrs = {
                    **base_attrs,
                    "friendly_name": friendly_name,
                    "unique_id": entity_id.split(".", 1)[-1],
                }
                if icon:
                    attrs["icon"] = icon
                if extra_attrs:
                    attrs.update(extra_attrs)
                self.set_state(
                    entity_id,
                    state="unknown" if val is None else str(round(val, 3)),
                    attributes=attrs,
                    replace=True,
                )

        # ── Forecast totals ───────────────────────────────────────────────────
        shap_features = data.get("shap_top_features") or {}
        shap_narrative = data.get("shap_narrative") or ""
        heating_season_attr = self._heating_season_attr()
        for key, label in [
            ("next_1h", "Next 1h"),
            ("next_3h", "Next 3h"),
            ("today", "Today"),
            ("tomorrow", "Tomorrow"),
        ]:
            extra = None
            if key == "today":
                extra = {}
                if shap_features:
                    extra["shap_top_features"] = shap_features
                if shap_narrative:
                    extra["shap_narrative"] = shap_narrative
                if heating_season_attr is not None:
                    extra["heating_season"] = heating_season_attr
                if not extra:  # if no attributes, set to None
                    extra = None
            safe_set(
                f"sensor.energy_forecast_{key}",
                data.get(key),
                f"Energy Forecast {label}",
                extra_attrs=extra,
                icon="mdi:lightning-bolt",
            )
        # In MQTT mode, publish shap_top_features and shap_narrative as
        # json_attributes for energy_forecast_today
        if self._mqtt_discovery and (shap_features or shap_narrative or heating_season_attr is not None):
            attrs = {}
            if shap_features:
                attrs["shap_top_features"] = shap_features
            if shap_narrative:
                attrs["shap_narrative"] = shap_narrative
            if heating_season_attr is not None:
                attrs["heating_season"] = heating_season_attr
            if attrs:
                self._mqtt_publish_sensor_attributes(
                    "energy_forecast_today",
                    attrs,
                )

        # ── Hourly forecast (timestamp state, records in attributes; no unit) ─
        hourly_records = data.get("hourly_records")
        generated_at = data.get("forecast_generated_at")
        if hourly_records is not None and generated_at:
            hourly_attrs = {
                "attribution": ATTRIBUTION,
                "model_engine": base_attrs["model_engine"],
                "last_trained": base_attrs["last_trained"],
                "forecast": hourly_records,
            }
            forecast_history = data.get("forecast_history")
            if forecast_history is not None:
                hourly_attrs["history"] = forecast_history["records"]
                hourly_attrs["history_basis"] = forecast_history["basis"]
            if self._mqtt_discovery:
                # Records first: automations trigger on the state and read the records at once.
                self._mqtt_publish_sensor_attributes("energy_forecast_hourly", hourly_attrs)
                self._mqtt_set_sensor_raw("energy_forecast_hourly", generated_at)
            else:
                self.set_state(
                    "sensor.energy_forecast_hourly",
                    state=generated_at,
                    attributes={**_HOURLY_SENSOR_ATTRS, **hourly_attrs},
                    replace=True,
                )

        # ── Prediction intervals (only published when quantile models trained) ─
        _any_intervals = any(
            data.get(f"{key}_low") is not None and data.get(f"{key}_high") is not None
            for key in ("next_3h", "today", "tomorrow")
        )
        if _any_intervals and self._mqtt_discovery and not self._mqtt_intervals_discovered:
            self._mqtt_publish_band_discovery()
            self._mqtt_intervals_discovered = True
            self._mqtt_resend_soon()
            self._update_forecast_state(bands=True)  # discovered again at the next start
        for key, label in [("next_3h", "Next 3h"), ("today", "Today"), ("tomorrow", "Tomorrow")]:
            low = data.get(f"{key}_low")
            high = data.get(f"{key}_high")
            if low is not None and high is not None:
                safe_set(
                    f"sensor.energy_forecast_{key}_low",
                    low,
                    f"Energy Forecast {label} Low (10th pct)",
                    icon="mdi:arrow-down-bold",
                )
                safe_set(
                    f"sensor.energy_forecast_{key}_high",
                    high,
                    f"Energy Forecast {label} High (90th pct)",
                    icon="mdi:arrow-up-bold",
                )

        if not _any_intervals:  # the forecast has no bands (now): the last ones do not belong to it
            for unique_id in BAND_ENTITIES:
                if self._mqtt_discovery and self._mqtt_intervals_discovered:
                    self._mqtt_set_sensor_raw(unique_id, "None")  # Home Assistant shows this as unknown
                elif not self._mqtt_discovery and self.entity_exists(f"sensor.{unique_id}"):
                    self.set_state(f"sensor.{unique_id}", state="unknown")

        # ── Forecast 3-hour blocks ────────────────────────────────────────────
        for day in ("today", "tomorrow"):
            blocks = data.get(f"blocks_{day}", {})
            blocks_low = data.get(f"blocks_{day}_low", {})
            blocks_high = data.get(f"blocks_{day}_high", {})
            for slot in BLOCK_SLOTS:
                h_start, h_end = slot.split("_")
                safe_set(
                    f"sensor.energy_forecast_{day}_{slot}",
                    blocks.get(slot),
                    f"Energy Forecast {day.title()} {h_start}:00–{h_end}:00",
                    icon="mdi:calendar-clock",
                )
                kwh10 = blocks_low.get(slot)
                kwh90 = blocks_high.get(slot)
                if kwh10 is not None:
                    safe_set(
                        f"sensor.energy_forecast_{day}_{slot}_10th_pct",
                        kwh10,
                        f"Energy Forecast {day.title()} {h_start}:00–{h_end}:00 P10",
                        icon="mdi:calendar-clock",
                    )
                if kwh90 is not None:
                    safe_set(
                        f"sensor.energy_forecast_{day}_{slot}_90th_pct",
                        kwh90,
                        f"Energy Forecast {day.title()} {h_start}:00–{h_end}:00 P90",
                        icon="mdi:calendar-clock",
                    )

        # ── EV actuals sensors ────────────────────────────────────────────────
        ev_attrs = {
            "ev_threshold_kwh": self._ev_threshold,
            "ev_charger_kw": self._ev_charger_kw,
        }
        safe_set(
            "sensor.energy_forecast_ev_today",
            data.get("ev_today"),
            "EV Charging Detected Today",
            extra_attrs=ev_attrs,
            icon="mdi:car-electric",
        )
        safe_set(
            "sensor.energy_forecast_ev_yesterday",
            data.get("ev_yesterday"),
            "EV Charging Detected Yesterday",
            extra_attrs=ev_attrs,
            icon="mdi:car-electric",
        )

        # ── Model MAE sensor ──────────────────────────────────────────────────
        mae_val = _num_or_none(model.last_mae)
        if self._mqtt_discovery:
            self._mqtt_set_sensor("energy_forecast_model_mae", mae_val)
        else:
            self.set_state(
                "sensor.energy_forecast_model_mae",
                state="unknown" if mae_val is None else str(round(mae_val, 4)),
                attributes={
                    "unit_of_measurement": "kWh",
                    "friendly_name": "Energy Forecast Model MAE",
                    "unique_id": "energy_forecast_model_mae",
                    "icon": "mdi:chart-bell-curve-cumulative",
                    "attribution": ATTRIBUTION,
                    "cv_mae": str(model.last_cv_mae) if model.last_cv_mae is not None else "n/a",
                    "model_engine": str(model.engine),
                    "last_trained": trained_str,
                },
                replace=True,
            )

        # ── Rolling MAE sensors (#41) ─────────────────────────────────────────
        for key, label in [("mae_7d", "7-day MAE"), ("mae_30d", "30-day MAE")]:
            val = _num_or_none(data.get(key))
            if self._mqtt_discovery:
                self._mqtt_set_sensor(f"energy_forecast_{key}", val)
            else:
                self.set_state(
                    f"sensor.energy_forecast_{key}",
                    state="unknown" if val is None else str(round(val, 4)),
                    attributes={
                        "unit_of_measurement": "kWh",
                        "friendly_name": f"Energy Forecast {label}",
                        "unique_id": f"energy_forecast_{key}",
                        "icon": "mdi:chart-bell-curve-cumulative",
                        "attribution": ATTRIBUTION,
                        "n_pairs": data.get(f"{key}_n_pairs", 0),
                        "model_engine": str(model.engine),
                    },
                    replace=True,
                )

        # ── Relative MAE sensors (#54) ──────────────────────────────────────────
        for key, label in [("mae_7d_pct", "7-day Rel. MAE"), ("mae_30d_pct", "30-day Rel. MAE")]:
            val = _num_or_none(data.get(key))
            uid = key.removesuffix("_pct")  # convert "mae_7d_pct" → "mae_7d"
            if self._mqtt_discovery:
                self._mqtt_set_sensor(f"energy_forecast_relative_{uid}", val)
            else:
                self.set_state(
                    f"sensor.energy_forecast_relative_{uid}",
                    state="unknown" if val is None else str(val),
                    attributes={
                        "unit_of_measurement": "%",
                        "friendly_name": f"Energy Forecast {label}",
                        "unique_id": f"energy_forecast_relative_{uid}",
                        "icon": "mdi:percent",
                        "attribution": ATTRIBUTION,
                        "model_engine": str(model.engine),
                    },
                    replace=True,
                )

        # ── Block / daily accuracy sensors (#114) ───────────────────────────────
        def _acc_attr(v: Any) -> Any:
            f = _num_or_none(v)
            return None if f is None else round(f, 3)

        for _w in ("7d", "30d"):
            acc = data.get(f"accuracy_{_w}") or {}
            block_attrs = {
                "n_blocks": int(acc.get("n_blocks") or 0),
                "naive_block_mae": _acc_attr(acc.get("naive_block_mae")),
                "skill_vs_naive_pct": _acc_attr(acc.get("block_skill_pct")),
                "hourly_mae": _acc_attr(acc.get("mae")),
                "hourly_naive_mae": _acc_attr(acc.get("naive_mae")),
                "hourly_skill_vs_naive_pct": _acc_attr(acc.get("skill_pct")),
                "block_hours": 3,
            }
            bias_attrs = {
                "bias_pct": _acc_attr(acc.get("daily_bias_pct")),
                "daily_abs_error": _acc_attr(acc.get("daily_abs_error")),
                "n_days": int(acc.get("n_days") or 0),
            }
            for uid, label, icon, val, decimals, attrs in [
                (
                    f"energy_forecast_block_mae_{_w}",
                    f"Block MAE {_w}",
                    "mdi:chart-timeline-variant",
                    _num_or_none(acc.get("block_mae")),
                    4,
                    block_attrs,
                ),
                (
                    f"energy_forecast_daily_bias_{_w}",
                    f"Daily Bias {_w}",
                    "mdi:scale-unbalanced",
                    _num_or_none(acc.get("daily_bias")),
                    3,
                    bias_attrs,
                ),
            ]:
                if self._mqtt_discovery:
                    self._mqtt_set_sensor(uid, None if val is None else round(val, decimals))
                    self._mqtt_publish_sensor_attributes(uid, attrs)
                else:
                    self.set_state(
                        f"sensor.{uid}",
                        state="unknown" if val is None else f"{val:.{decimals}f}",
                        attributes={
                            "unit_of_measurement": "kWh",
                            "friendly_name": f"Energy Forecast {label}",
                            "unique_id": uid,
                            "icon": icon,
                            "attribution": ATTRIBUTION,
                            **attrs,
                        },
                        replace=True,
                    )

        # ── Anomaly detection sensor (#39) ────────────────────────────────────
        is_anomaly = data.get("is_anomaly", False)
        anomaly_attrs = {
            "residual_kwh": data.get("anomaly_residual"),
            "residual_std_kwh": data.get("anomaly_std"),
            "sigma_threshold": self._anomaly_sigma_threshold,
            "n_pairs": data.get("anomaly_n", 0),
        }
        if self._mqtt_discovery:
            _anomaly_uid = "energy_forecast_unusual_consumption"
            _state_topic = f"{self._mqtt_discovery_prefix}/energy_forecast/binary_sensor/{_anomaly_uid}/state"
            try:
                self._mqtt_send(_state_topic, "ON" if is_anomaly else "OFF")
            except Exception as exc:  # noqa: BLE001
                _LOGGER.warning("MQTT anomaly state publish failed: %s", exc)
            _attr_topic = f"{self._mqtt_discovery_prefix}/energy_forecast/binary_sensor/{_anomaly_uid}/attributes"
            try:
                self._mqtt_send(_attr_topic, json.dumps(anomaly_attrs))
            except Exception as exc:  # noqa: BLE001
                _LOGGER.warning("MQTT anomaly attributes publish failed: %s", exc)
        else:
            self.set_state(
                "binary_sensor.energy_forecast_unusual_consumption",
                state="on" if is_anomaly else "off",
                attributes={
                    "friendly_name": "Unusual Consumption",
                    "unique_id": "energy_forecast_unusual_consumption",
                    "device_class": "problem",
                    "icon": "mdi:alert-circle-outline",
                    "attribution": ATTRIBUTION,
                    **anomaly_attrs,
                },
                replace=True,
            )

    # ── Aggregation ───────────────────────────────────────────────────────────

    def _aggregate(
        self,
        predictions: Any,
        full_actuals: Any,
        live_temp: float | None,
        intervals: Any = None,
        sub_sensors_recent: dict[str, Any] | None = None,
        ev_actuals_df: Any = None,
        band_cal: BlockCalibration | None = None,
        band_status: str | None = None,
        ev_covered_until: Any = None,
        now_aware: Any = None,
    ) -> dict:
        import numpy as np
        import pandas as pd

        if now_aware is None:
            now_aware = pd.Timestamp.now(tz=self._timezone)
        if now_aware.tzinfo is None:  # tests patch Timestamp.now with naive values
            now_aware = now_aware.tz_localize(self._timezone)
        else:
            now_aware = now_aware.tz_convert(self._timezone)
        now_dt = now_aware.tz_localize(None)
        now_np = np.datetime64(now_dt.floor("h"))
        today_np = np.datetime64(now_dt.normalize())
        tomorrow_np = today_np + np.timedelta64(1, "D")
        yesterday_np = today_np - np.timedelta64(1, "D")

        p_times = pd.to_datetime(predictions["timestamp"]).values.astype("datetime64[ns]")
        p_vals = predictions["predicted_kwh"].values.astype(float)

        def _sum(s, e):
            return round(float(np.sum(p_vals[(p_times >= s) & (p_times < e)])), 3)

        def _blocks(day_start):
            return {
                f"{h:02d}_{h + 3:02d}": _sum(
                    day_start + np.timedelta64(h, "h"),
                    day_start + np.timedelta64(h + 3, "h"),
                )
                for h in range(0, 24, 3)
            }

        # For the "today" blended total, use actuals for elapsed hours.
        # Training is unconditionally EV-free → predictions are always EV-free baseline.
        # Strip EV in both modes so elapsed actuals and future predictions share the same
        # semantic.  Sub-sensors are only stripped in baseline_mode because in non-baseline
        # mode they are included in training and therefore in predictions too.
        blended_actuals = full_actuals
        if full_actuals is not None and not full_actuals.empty:
            if ev_actuals_df is not None and not ev_actuals_df.empty:
                blended_actuals, ev_detected = ha_data.split_ev_charging_hybrid(
                    full_actuals,
                    ev_actuals_df,
                    self._ev_threshold,
                    charger_kw=self._ev_charger_kw,
                    covered_until=ev_covered_until,
                )
            else:
                blended_actuals, _ = ha_data.split_ev_charging(
                    full_actuals, self._ev_threshold, charger_kw=self._ev_charger_kw
                )
            if self._baseline_mode and sub_sensors_recent:
                blended_actuals, _ = _subtract_sub_sensors(
                    blended_actuals, self._subtract_only_dict(sub_sensors_recent)
                )

        today_total, blocks_today = _blend_today_totals(p_times, p_vals, blended_actuals, today_np, tomorrow_np, now_np)

        result = {
            "next_1h": _sum(now_np, _end_of_hours(p_times, now_np, 1)),
            "next_3h": _sum(now_np, _end_of_hours(p_times, now_np, 3)),
            "today": today_total,
            "tomorrow": _sum(tomorrow_np, tomorrow_np + np.timedelta64(1, "D")),
            "blocks_today": blocks_today,
            "blocks_tomorrow": _blocks(tomorrow_np),
            "live_temp": live_temp,
            "ev_today": None,  # not known without actuals
            "ev_yesterday": None,
            "hourly_records": _hourly_records(p_times, p_vals, self._timezone),
            # replace(), not floor("s"): floor re-localizes and raises in the DST fall-back hour
            "forecast_generated_at": now_aware.replace(microsecond=0).isoformat(),
        }

        # ── Prediction intervals ─────────────────────────────────────────────
        bands_info: dict[str, Any] = {
            "status": "unavailable",
            "shipped": None,
            "calibrated": None,
            "n_days": None,
            "q_up_pool": None,
            "q_dn_pool": None,
        }
        if intervals is not None:
            iv_times = pd.to_datetime(intervals["timestamp"]).values.astype("datetime64[ns]")
            iv_low = intervals["low_kwh"].values.astype(float)
            iv_high = intervals["high_kwh"].values.astype(float)

            def _isum(vals, s, e):
                return round(float(np.sum(vals[(iv_times >= s) & (iv_times < e)])), 3)

            today_low, blocks_low = _blend_today_totals(
                iv_times, iv_low, blended_actuals, today_np, tomorrow_np, now_np
            )
            today_high, blocks_high = _blend_today_totals(
                iv_times, iv_high, blended_actuals, today_np, tomorrow_np, now_np
            )

            result.update(
                {
                    "next_3h_low": _isum(iv_low, now_np, _end_of_hours(iv_times, now_np, 3)),
                    "next_3h_high": _isum(iv_high, now_np, _end_of_hours(iv_times, now_np, 3)),
                    "today_low": today_low,
                    "today_high": today_high,
                    "tomorrow_low": _isum(iv_low, tomorrow_np, tomorrow_np + np.timedelta64(1, "D")),
                    "tomorrow_high": _isum(iv_high, tomorrow_np, tomorrow_np + np.timedelta64(1, "D")),
                }
            )
            result["blocks_today_low"] = blocks_low
            result["blocks_today_high"] = blocks_high
            result["blocks_tomorrow_low"] = {
                f"{h:02d}_{h + 3:02d}": _isum(
                    iv_low,
                    tomorrow_np + np.timedelta64(h, "h"),
                    tomorrow_np + np.timedelta64(h + 3, "h"),
                )
                for h in range(0, 24, 3)
            }
            result["blocks_tomorrow_high"] = {
                f"{h:02d}_{h + 3:02d}": _isum(
                    iv_high,
                    tomorrow_np + np.timedelta64(h, "h"),
                    tomorrow_np + np.timedelta64(h + 3, "h"),
                )
                for h in range(0, 24, 3)
            }

            # Calibrated bands (#121): computed next to the shipped ones, published only when live.
            shipped = copy.deepcopy({k: result[k] for k in _BAND_KEYS})
            calibrated = None
            status = band_status or "warming_up"
            if band_cal is not None:
                try:
                    calibrated = _calibrated_bands(
                        p_times,
                        p_vals,
                        iv_times,
                        iv_low,
                        iv_high,
                        blended_actuals,
                        today_np,
                        tomorrow_np,
                        now_np,
                        band_cal,
                    )
                    status = "live" if INTERVAL_CALIBRATION_LIVE else "shadow"
                except Exception as exc:  # calibration must never break a forecast update
                    _LOGGER.warning("Calibrated bands failed: %s", exc)
                    status = "error"
            if status == "live":
                result.update(copy.deepcopy(calibrated))
            bands_info = {
                "status": status,
                "shipped": shipped,
                "calibrated": calibrated,
                "n_days": band_cal.n_days if band_cal is not None else None,
                "q_up_pool": round(band_cal.q_up_pool, 3) if band_cal is not None else None,
                "q_dn_pool": round(band_cal.q_dn_pool, 3) if band_cal is not None else None,
            }
        result["bands"] = bands_info

        # ── EV kWh from actuals ───────────────────────────────────────────────
        if full_actuals is not None and not full_actuals.empty:
            # 0 only for a day with actuals; for today also while the newest ones are from just before midnight.
            hours = pd.to_datetime(full_actuals["timestamp"]).values.astype("datetime64[ns]")
            if hours.max() >= today_np or now_np - hours.max() <= np.timedelta64(ANOMALY_MAX_AGE_H, "h"):
                result["ev_today"] = 0.0
            if ((hours >= yesterday_np) & (hours < today_np)).any():
                result["ev_yesterday"] = 0.0
            if ev_actuals_df is not None and not ev_actuals_df.empty:
                ev_rows = ev_actuals_df[ev_actuals_df["kwh"] > 0].copy()
                # Hours outside the wallbox history come from threshold detection (charger power, not gross).
                inferred = ev_detected[ev_detected["ev_source"] == "threshold"]
                ev_times = pd.to_datetime(pd.concat([ev_rows["timestamp"], inferred["timestamp"]])).values.astype(
                    "datetime64[ns]"
                )
                ev_vals = np.concatenate(
                    [
                        ev_rows["kwh"].values,
                        np.minimum(inferred["gross_kwh"].values, self._ev_charger_kw),
                    ]
                ).astype(float)
            else:
                ev_mask = full_actuals["gross_kwh"] > self._ev_threshold
                ev_rows = full_actuals[ev_mask].copy()
                ev_times = ev_rows["timestamp"].values.astype("datetime64[ns]")
                ev_vals = np.minimum(ev_rows["gross_kwh"].values, self._ev_charger_kw).astype(float)

            if len(ev_vals):
                for key, s, e in (("ev_today", today_np, tomorrow_np), ("ev_yesterday", yesterday_np, today_np)):
                    in_day = (ev_times >= s) & (ev_times < e)
                    if in_day.any():
                        result[key] = round(float(np.sum(ev_vals[in_day])), 3)

        return result

    def _check_for_update_cb(self, kwargs: Any) -> None:
        """Daily check: compare __version__ against the latest GitHub release tag.

        Skips entirely for pre-release (-alpha/-beta) builds — those track ahead
        of main and must never nag the maintainer's own dev instance. Any
        fetch/parse failure is caught, logged, and retried on the next daily run.
        """
        if "-alpha" in __version__ or "-beta" in __version__:
            _LOGGER.debug("Update check skipped: running a pre-release version (%s)", __version__)
            return

        import requests

        try:
            res = requests.get(GITHUB_RELEASES_URL, timeout=10)
            res.raise_for_status()
            raw_tag = res.json()["tag_name"]
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            _LOGGER.warning("Update check failed: %s", exc)
            return

        if not raw_tag:
            _LOGGER.warning("Update check failed: tag_name missing or empty in release response")
            return

        tag = str(raw_tag).removeprefix("v")

        if not _is_newer_release(tag, __version__):
            return  # already up to date — no dedup check, no state read/write

        state = self._load_update_check_state()
        if state.get("last_notified_tag") == tag:
            return  # already notified about this version

        result = self.call_service(
            "persistent_notification/create",
            title=f"HA Energy Forecast {tag} available",
            message=f"A new version ({tag}) is available. You are running {__version__}.",
            notification_id="hef_update_available",
        )
        # See _notification_outcome: not sent → again at the next daily check; no result → once more.
        outcome = _notification_outcome(result)
        if outcome == "failed":
            return
        if outcome == "unknown" and state.get("unconfirmed_tag") != tag:
            self._save_update_check_state({**state, "unconfirmed_tag": tag})
            return
        self._save_update_check_state({"last_notified_tag": tag})

    def _load_pred_history(self) -> None:
        """Merge the saved accuracy history of the last 30 days into memory; values in memory win.

        Format: {"pred": {"<ISO ts>": float}, "actuals": {...}, "bands": {"<ISO ts>": [lo, hi]}}.
        Entries that cannot be used are skipped and a copy of the file is kept. If the file cannot be
        read at all, _save_pred_history() tries again before it writes.
        """
        import pandas as pd

        try:
            data = storage.read_json(PRED_HISTORY_PATH, {})
        except storage.StorageUnreadable as exc:
            self._pred_history_unread = True
            _LOGGER.warning("Accuracy history not loaded, trying again with the next update: %s", exc)
            return
        self._pred_history_unread = False
        if not data:
            return

        on_target_basis = data.get("actuals_basis") == "target"
        if not self._actuals_history:
            self._actuals_on_target_basis = on_target_basis
        # Gross and target-corrected actuals must not share one history; those in memory are current.
        same_basis = on_target_basis == self._actuals_on_target_basis

        cutoff = pd.Timestamp.now(tz=self._timezone).tz_localize(None).floor("1h") - pd.Timedelta(days=30)
        skipped = 0

        def merge(key: str, history: dict, convert: Callable[[Any], Any]) -> None:
            nonlocal skipped
            saved = data.get(key) or {}
            if not isinstance(saved, dict):
                skipped += 1
                return
            for ts_str, value in saved.items():
                try:
                    ts, converted = pd.Timestamp(ts_str), convert(value)
                    if ts >= cutoff and ts not in history:
                        history[ts] = converted
                except (ValueError, TypeError, IndexError, KeyError):
                    skipped += 1

        in_memory = set(self._pred_history)
        merge("pred", self._pred_history, float)
        if same_basis:
            merge("actuals", self._actuals_history, float)
        saved_marks: dict = {}
        merge("trained", saved_marks, str)
        # A mark belongs to its forecast: one made in the meantime keeps its own.
        self._pred_trained |= {
            ts: mark for ts, mark in saved_marks.items() if ts in self._pred_history and ts not in in_memory
        }
        merge("bands", self._band_history, lambda band: (float(band[0]), float(band[1])))
        if skipped:
            _LOGGER.warning("Accuracy history: %d unusable entries skipped", skipped)
            try:
                storage.keep_damaged_copy(PRED_HISTORY_PATH)
            except OSError as exc:
                _LOGGER.warning("No copy of the damaged accuracy history could be kept: %s", exc)
        _LOGGER.info(
            "Loaded pred_history: %d predictions, %d actuals", len(self._pred_history), len(self._actuals_history)
        )

    def _save_pred_history(self) -> None:
        """Save prediction and actuals history; a failure is logged and never breaks the forecast cycle."""
        if self._pred_history_unread:
            self._load_pred_history()
            if self._pred_history_unread:
                return  # do not replace a file whose content is unknown
        try:
            data = {
                "pred": {ts.isoformat(): float(kwh) for ts, kwh in self._pred_history.items()},
                "trained": {ts.isoformat(): m for ts, m in self._pred_trained.items() if ts in self._pred_history},
                "actuals": {ts.isoformat(): float(kwh) for ts, kwh in self._actuals_history.items()},
                "bands": {ts.isoformat(): [float(lo), float(hi)] for ts, (lo, hi) in self._band_history.items()},
                "actuals_basis": "target" if self._actuals_on_target_basis else "gross",
            }
            storage.write_json(data, PRED_HISTORY_PATH)
        except OSError as exc:
            _LOGGER.warning("Failed to save pred_history: %s", exc)

    def _update_check_state_path(self) -> Path:
        return self._cache_path.parent / "update_check_state.json"

    def _load_update_check_state(self) -> dict[str, str]:
        """Load the update-check state (`{"last_notified_tag": ...}`); empty if it cannot be used."""
        try:
            return storage.read_json(self._update_check_state_path(), {})
        except storage.StorageUnreadable as exc:
            _LOGGER.warning("Failed to load update_check_state: %s", exc)
            return {}

    def _save_update_check_state(self, state: dict[str, str]) -> None:
        """Save the update-check state. On failure the same version is announced again the next day."""
        try:
            storage.write_json(state, self._update_check_state_path())
        except OSError as exc:
            _LOGGER.warning("Failed to save update_check_state: %s", exc)


# ── Helpers ───────────────────────────────────────────────────────────────────


def _accuracy_windows(pred_history: dict, actuals_history: dict, now_ts: pd.Timestamp) -> dict[str, dict]:
    """Block/daily/naive accuracy summaries over the trailing 7 days and the full history (#114)."""
    import pandas as pd

    since_7d = now_ts.floor("1h") - pd.Timedelta(days=7)
    # Daily metrics (bias, abs error, n_days) use complete local calendar days ending at today's midnight, so they
    # roll over once a day instead of drifting 22:00-03:00 as partial days cross MIN_DAY_HOURS. 7d = the last 7
    # complete days; 30d = the last 29, because hourly pruning at floor(now) - 30d truncates the 30th day.
    today = now_ts.normalize()
    # The 30-day window relies on _pred_history/_actuals_history being pruned to 30 days (same as mae_30d). The naive
    # baseline is thin at its start: actuals are pruned to 30 days too, so the first 2 days have no naive and days
    # 3-8 average fewer than 7 lookback days.
    return {
        "accuracy_7d": accuracy.summarize_windows(
            pred_history, actuals_history, since=since_7d, day_start=today - pd.Timedelta(days=7), day_end=today
        ),
        "accuracy_30d": accuracy.summarize_windows(
            pred_history, actuals_history, since=None, day_start=today - pd.Timedelta(days=29), day_end=today
        ),
    }


def _tomorrow_local_date(now_local: Any) -> date:
    """Tomorrow's calendar date in local time — same rule as ``_aggregate`` (normalize() + 1 day)."""
    return (now_local.normalize() + timedelta(days=1)).date()


def _build_regime_log_record(
    ts: str,
    last_trained: datetime | None,
    tomorrow_date: date,
    tomorrow_kwh: float,
    regime_info: dict,
) -> dict:
    """Pure builder for one regime_log.jsonl line (JSON-native values only).

    ``last_trained`` is logged raw (``isoformat()``, no conversion) as a retrain identifier.
    """
    lt: str | None = None
    if last_trained is not None and last_trained != datetime.min:
        lt = last_trained.isoformat()
    info = regime_info.get(tomorrow_date)
    return {
        "ts": ts,
        "last_trained": lt,
        "target_date": tomorrow_date.isoformat(),
        "tomorrow_kwh": tomorrow_kwh,
        "label": info["label"] if info else None,
        "proba": info["proba"] if info else None,
    }


def _append_regime_log(path: Path, record: dict) -> None:
    """Append one JSON line to the regime log. Never raises."""
    try:
        line = json.dumps(record) + "\n"
        with path.open("a", encoding="utf-8") as f:
            f.write(line)
    except Exception as exc:  # noqa: BLE001
        _LOGGER.warning("Could not write regime log %s: %s", path, exc)


def _strip_tz(df: Any, timezone: str = "Europe/Zurich") -> Any:
    """Convert timestamp column to naive local time. Delegates to const.strip_tz."""
    return _strip_tz_util(df, timezone)


def _stitch_recent_weather(archive_df: Any, recent_df: Any, now_local: Any) -> Any:
    """Extend archive weather with the measured tail from Open-Meteo, archive wins on overlap.

    Trims recent_df to rows at or before now_local (strips forecast hours).
    Returns archive_df unchanged when recent_df is empty after trimming.
    """
    import pandas as pd

    tail = recent_df[recent_df["timestamp"] <= now_local]
    if tail.empty:
        return archive_df
    return (
        pd.concat([archive_df, tail])
        .drop_duplicates(subset="timestamp", keep="first")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )


def _empty_weather_df() -> Any:
    import pandas as pd

    return pd.DataFrame(
        {
            "timestamp": pd.Series(dtype="datetime64[ns]"),
            "temp_c": pd.Series(dtype=float),
            "precipitation_mm": pd.Series(dtype=float),
            "sunshine_min": pd.Series(dtype=float),
            "wind_kmh": pd.Series(dtype=float),
            "cloud_cover_pct": pd.Series(dtype=float),
            "direct_radiation_wm2": pd.Series(dtype=float),
            "humidity": pd.Series(dtype=float),
        }
    )


def _apply_target_correction(
    df: Any,
    solar_df: Any,
    grid_export_df: Any,
    battery_charge_df: Any,
    battery_discharge_df: Any,
) -> Any:
    """Correct gross_kwh (grid import) to total household consumption.

    total_consumption = grid_import
                        + solar_production
                        − grid_export
                        − battery_charge
                        + battery_discharge

    Each correction DataFrame has columns [timestamp, kwh] and may be None.
    Timestamps are matched exactly (hourly floor assumed). Unmatched hours
    receive zero correction — absence of data means no flow, not NaN.
    The result is clipped to 0 (consumption cannot be negative).
    Returns a copy of df with corrected gross_kwh.
    """
    import numpy as np
    import pandas as pd

    df = df.copy()
    ts_index = pd.DatetimeIndex(df["timestamp"])
    delta = pd.Series(np.zeros(len(df), dtype=float), index=ts_index)

    signed_dfs = [
        (solar_df, +1.0),
        (grid_export_df, -1.0),
        (battery_charge_df, -1.0),
        (battery_discharge_df, +1.0),
    ]
    for correction_df, sign in signed_dfs:
        if correction_df is None or correction_df.empty:
            continue
        corr = (
            correction_df.set_index(pd.DatetimeIndex(correction_df["timestamp"]))["kwh"].reindex(ts_index).fillna(0.0)
        )
        delta = delta + sign * corr

    df["gross_kwh"] = (df["gross_kwh"] + delta.values).clip(lower=0.0)
    return df


def _ev_mae_excluded_hours(ev_detected: pd.DataFrame | None) -> set:
    """Hours dropped from the MAE/actuals history because their EV subtraction may leave residue.

    Only threshold-inferred EV hours (plus +-1h ramp) qualify; wallbox-sensor hours are
    subtracted exactly and are scored like any other hour.
    """
    import pandas as pd

    resid = ha_data.residual_ev_rows(ev_detected)
    if resid is None or resid.empty:
        return set()
    hours = set(pd.to_datetime(resid["timestamp"]).dt.floor("1h"))
    return hours | {ts + pd.Timedelta(hours=d) for ts in hours for d in (-1, 1)}


def _ev_sensor_kwh_by_hour(ev_detected: pd.DataFrame | None) -> dict:
    """Wallbox kWh per hour for sensor-tagged EV rows — used to store MAE actuals net of EV."""
    import pandas as pd

    if ev_detected is None or ev_detected.empty or "ev_source" not in ev_detected.columns:
        return {}
    s = ev_detected[ev_detected["ev_source"] == "sensor"]
    return dict(zip(pd.to_datetime(s["timestamp"]).dt.floor("1h"), s["gross_kwh"].astype(float)))


def _fetch_correction_dfs(
    app: Any,
    solar_sensor: str | None,
    grid_export_sensor: str | None,
    battery_charge_sensor: str | None,
    battery_discharge_sensor: str | None,
    cache_dir: Path,
    timezone: str,
    fetch_fn: Any,
) -> dict[str, Any]:
    """Fetch the four optional solar/battery correction sensors via fetch_fn.

    fetch_fn is ha_data.fetch_sub_sensor_history (full 30-day history, for
    _retrain) or ha_data.fetch_recent_sub_sensor (lightweight 2-day, for
    _update_sensors) — both accept (app, entity_id, cache_path, timezone=...).
    Shared between both call sites so they can't drift out of sync on which
    correction sensors are fetched or which cache files they use.

    Returns a dict keyed by cache filename -> DataFrame|None, ready to pass
    into _apply_target_correction's solar_df/grid_export_df/battery_charge_df/
    battery_discharge_df kwargs.
    """
    _correction_specs = [
        (solar_sensor, "solar_production.csv"),
        (grid_export_sensor, "grid_export.csv"),
        (battery_charge_sensor, "battery_charge.csv"),
        (battery_discharge_sensor, "battery_discharge.csv"),
    ]
    correction_dfs: dict[str, Any] = {}
    for sensor, cache_name in _correction_specs:
        if sensor:
            cache = cache_dir / cache_name
            try:
                cdf = fetch_fn(app, sensor, cache, timezone=timezone)
                correction_dfs[cache_name] = _strip_tz(cdf, timezone)
            except units.UnsupportedUnit:
                raise  # consumption cannot be calculated without this meter
            except (OSError, KeyError, ValueError) as exc:
                _LOGGER.warning("Target correction fetch failed (%s): %s", cache_name, exc)
                correction_dfs[cache_name] = None
        else:
            correction_dfs[cache_name] = None
    return correction_dfs


def _subtract_sub_sensors(
    df: Any,
    sub_sensors_dict: dict[str, Any] | None,
    column: str = "gross_kwh",
) -> tuple[Any, float]:
    """Subtract all sub-sensor consumption from the target column.

    Returns (df_corrected, total_removed_kwh).
    """
    import numpy as np
    import pandas as pd

    if not sub_sensors_dict:
        return df.copy(), 0.0

    df = df.copy()
    ts_index = pd.DatetimeIndex(df["timestamp"])
    sub_total = pd.Series(np.zeros(len(df), dtype=float), index=ts_index)

    for prefix, sub_df in sub_sensors_dict.items():
        if sub_df is None or sub_df.empty:
            continue
        # Sub-sensors use column "kwh"
        val = sub_df.set_index(pd.DatetimeIndex(sub_df["timestamp"]))["kwh"].reindex(ts_index).fillna(0.0)
        sub_total += val

    removed_kwh = float(sub_total.sum())
    df[column] = (df[column] - sub_total.values).clip(lower=0.0)
    return df, removed_kwh


def _scoring_actuals(
    full_actuals: Any,
    sub_sensors_dict: dict[str, Any] | None,
    ev_excluded: set,
    ev_sensor_kwh: dict,
    completed_cutoff: Any,
) -> dict:
    """Per-hour actuals for MAE/bias scoring, using the training-target definition (#117).

    Appliance sub-meter energy is subtracted (floored at 0), then wallbox EV kWh is
    subtracted (floored at 0).  EV-excluded hours and hours at/after ``completed_cutoff``
    are skipped.  Pure: inputs are not mutated.
    """
    import pandas as pd

    corrected, _ = _subtract_sub_sensors(full_actuals, sub_sensors_dict)
    out: dict = {}
    for ts, kwh in zip(
        pd.to_datetime(corrected["timestamp"]).dt.floor("1h"),
        corrected["gross_kwh"].astype(float),
    ):
        if ts >= completed_cutoff or ts in ev_excluded:
            continue
        out[ts] = max(0.0, kwh - ev_sensor_kwh.get(ts, 0.0))
    return out


def _missing_sub_prefixes(sub_sensors_dict: dict[str, Any] | None, expected_prefixes: set[str]) -> set[str]:
    """Expected sub-sensor prefixes whose frame is missing or empty (history not loaded yet)."""
    subs = sub_sensors_dict or {}
    return {p for p in expected_prefixes if subs.get(p) is None or subs[p].empty}


def _migrate_actuals_to_target(
    actuals_history: dict,
    sub_sensors_dict: dict[str, Any] | None,
    expected_prefixes: set[str],
) -> tuple[dict, bool]:
    """One-time conversion of stored gross actuals to the training-target basis (#117).

    Returns ``(new_history, done)``.  ``done`` is False and the history is returned
    unchanged while any expected sub-sensor prefix is missing or has an empty frame
    (sub-sensor history not loaded yet).  Pure: inputs are not mutated.
    """
    import pandas as pd

    if not expected_prefixes:
        return dict(actuals_history), True
    subs = sub_sensors_dict or {}
    if _missing_sub_prefixes(subs, expected_prefixes):
        return dict(actuals_history), False
    if not actuals_history:
        return {}, True

    stamps = list(actuals_history)
    df = pd.DataFrame({"timestamp": stamps, "gross_kwh": [float(actuals_history[t]) for t in stamps]})
    corrected, _ = _subtract_sub_sensors(df, {p: subs[p] for p in expected_prefixes})
    return dict(zip(stamps, corrected["gross_kwh"].astype(float))), True


def _actual_sum_fn(full_actuals: Any) -> Any:
    """Return ``f(s, e)`` summing actual kWh over ``[s, e)``; 0.0 when full_actuals is None or empty."""
    import numpy as np

    if full_actuals is None or getattr(full_actuals, "empty", True):
        return lambda s, e: 0.0
    fa_times = full_actuals["timestamp"].values.astype("datetime64[ns]")
    fa_vals = full_actuals["gross_kwh"].values.astype(float)
    return lambda s, e: float(np.sum(fa_vals[(fa_times >= s) & (fa_times < e)]))


_HOURLY_SENSOR_ATTRS: dict[str, str] = {
    "friendly_name": "Energy Forecast Hourly",
    "unique_id": "energy_forecast_hourly",
    "icon": "mdi:chart-timeline-variant",
    "device_class": "timestamp",
}


def _num_or_none(value: Any) -> float | None:
    """*value* as a number; None if it is missing, not a number, or not finite."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _hourly_records(p_times: Any, p_vals: Any, timezone: str) -> list[dict[str, Any]]:
    """Turn naive local prediction hours into ``{"start", "kwh"}`` records with UTC offsets.

    The spring-forward hour does not exist and is dropped; the single naive fall-back
    02:00 maps to its first (DST) occurrence. An hour without a value is left out.
    Consumers must join by ``start``.
    """
    import numpy as np
    import pandas as pd

    starts = pd.DatetimeIndex(p_times).tz_localize(timezone, nonexistent="NaT", ambiguous=True)
    records: list[dict[str, Any]] = []
    for start, value in zip(starts, np.asarray(p_vals, dtype=float), strict=True):
        if pd.isna(start) or not math.isfinite(value):
            continue
        records.append({"start": start.isoformat(), "kwh": round(float(value), 3)})
    return records


def _forecast_history(
    pred_history: dict, actuals_history: dict, now_ts: Any, timezone: str, on_target_basis: bool
) -> dict[str, Any]:
    """Last 48 complete hours of stored day-ahead forecast vs actual, as ``{"records", "basis"}``.

    ``forecast_day_ahead`` is the first stored forecast for the hour (keep-first, at most 25 h ahead, as scored by
    mae_7d); ``actual`` is the baseline (training-target basis) consumption, null for EV-excluded hours. While the
    actuals are still on the legacy gross basis every ``actual`` is null and ``basis`` is ``"raw"``. Hours are
    paired like ``accuracy.paired_errors`` and never padded or zero-filled. ``start`` follows the ``_hourly_records``
    DST rule: the spring-forward hour is dropped and the single naive autumn 02:00 maps to its first (DST) occurrence.
    """
    import pandas as pd

    end = now_ts.floor("1h")
    pred = accuracy._hourly_series(pred_history)
    actual = accuracy._hourly_series(actuals_history) if on_target_basis else pd.Series(dtype=float)
    hours = pred.index.union(actual.index).sort_values()
    hours = hours[(hours >= end - pd.Timedelta(hours=48)) & (hours < end)]
    starts = pd.DatetimeIndex(hours).tz_localize(timezone, nonexistent="NaT", ambiguous=True)

    def _val(series: Any, hour: Any) -> float | None:
        v = series.get(hour)
        return None if v is None or not math.isfinite(v) else round(float(v), 3)

    records = [
        {"start": start.isoformat(), "forecast_day_ahead": _val(pred, hour), "actual": _val(actual, hour)}
        for hour, start in zip(hours, starts, strict=True)
        if not pd.isna(start)
    ]
    return {"records": records, "basis": "target" if on_target_basis else "raw"}


def _is_newer_release(tag: str, current: str) -> bool:
    """True if release *tag* is newer than *current*. A pre-release is older than its release."""

    def _key(version: str) -> tuple[list[int], bool] | None:
        m = re.match(r"\d+(?:\.\d+)*", version)
        if m is None:
            return None
        numbers = [int(n) for n in m.group().split(".")]
        while numbers and numbers[-1] == 0:
            numbers.pop()
        return numbers, m.end() == len(version)

    tag_key, current_key = _key(tag), _key(current)
    if tag_key is None or current_key is None:
        return tag != current
    return tag_key > current_key


def _end_of_hours(times: Any, now_np: Any, n: int) -> Any:
    """End of the *n*-th predicted hour from *now_np* on: an hour later than usual if a clock change skips one."""
    import numpy as np

    hour = np.timedelta64(1, "h")
    left = times[times >= now_np]
    return left[n - 1] + hour if len(left) >= n else now_np + n * hour


def _blend_today_totals(
    p_times: Any,  # np.ndarray of datetime64[ns] — prediction timestamps
    p_vals: Any,  # np.ndarray of float — predicted kWh per hour
    full_actuals: Any,  # pd.DataFrame | None — cols: timestamp, gross_kwh
    today_np: Any,  # np.datetime64 — midnight today
    tomorrow_np: Any,  # np.datetime64 — midnight tomorrow
    now_np: Any,  # np.datetime64 — current hour (floored)
) -> tuple[float, dict]:
    """Compute today's blended total and 3h blocks.

    Elapsed hours (< now_np) use actuals from full_actuals where available;
    future hours (>= now_np) use model predictions.  Falls back to predictions
    only when full_actuals is None or empty.
    """
    import numpy as np

    _actual_sum = _actual_sum_fn(full_actuals)

    def _pred_sum(s: Any, e: Any) -> float:
        return float(np.sum(p_vals[(p_times >= s) & (p_times < e)]))

    def _blended(s: Any, e: Any) -> float:
        elapsed_end = min(e, now_np)
        future_start = max(s, now_np)
        total = 0.0
        if elapsed_end > s:
            total += _actual_sum(s, elapsed_end)
        if future_start < e:
            total += _pred_sum(future_start, e)
        return round(total, 3)

    today_total = _blended(today_np, tomorrow_np)
    blocks = {
        f"{h:02d}_{h + 3:02d}": _blended(
            today_np + np.timedelta64(h, "h"),
            today_np + np.timedelta64(h + 3, "h"),
        )
        for h in range(0, 24, 3)
    }
    return today_total, blocks


def _fit_band_calibration(
    pred_history: dict,
    band_history: dict,
    actuals_history: dict,
    now_ts: Any,
    on_target_basis: bool,
) -> tuple[BlockCalibration | None, str | None]:
    """Fit the block calibration for this update; returns (cal, pre-fit status) and never raises."""
    if not on_target_basis:
        return None, "basis_pending"
    try:
        return fit_block_calibration(pred_history, band_history, actuals_history, now_ts), None
    except Exception as exc:  # calibration must never break a forecast update
        _LOGGER.warning("Interval calibration fit failed: %s", exc)
        return None, "error"


def _log_band_status(bands: dict, last_key: tuple | None) -> tuple:
    """Log the calibration status at INFO only when (status, n_days) changed, else DEBUG; returns the new key."""
    key = (bands["status"], bands["n_days"])
    level = logging.INFO if key != last_key else logging.DEBUG
    _LOGGER.log(
        level,
        "Interval calibration: status=%s n_days=%s q_up_pool=%s q_dn_pool=%s",
        bands["status"],
        bands["n_days"],
        bands["q_up_pool"],
        bands["q_dn_pool"],
    )
    return key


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


def _calibrated_bands(
    p_times: Any,  # np.ndarray datetime64[ns] — prediction timestamps
    p_vals: Any,  # np.ndarray float — P50 kWh per hour
    iv_times: Any,  # np.ndarray datetime64[ns] — interval timestamps
    iv_low: Any,  # np.ndarray float — P10 kWh per hour
    iv_high: Any,  # np.ndarray float — P90 kWh per hour
    blended_actuals: Any,  # pd.DataFrame | None — cols: timestamp, gross_kwh
    today_np: Any,
    tomorrow_np: Any,
    now_np: Any,  # current hour (floored)
    cal: BlockCalibration,
) -> dict:
    """Calibrated P10/P90 for the shipped band keys (#121).

    3 h blocks scale the summed shipped band by the slot's factors; today's blocks keep elapsed actuals
    and calibrate only the future part. Day totals add block half-widths in quadrature (rss_band);
    next_3h uses the pooled factors.
    """
    import numpy as np

    actual_sum = _actual_sum_fn(blended_actuals)
    hour = np.timedelta64(1, "h")

    def _sums(s: Any, e: Any) -> tuple[float, float, float]:
        pm = (p_times >= s) & (p_times < e)
        im = (iv_times >= s) & (iv_times < e)
        return float(np.sum(p_vals[pm])), float(np.sum(iv_low[im])), float(np.sum(iv_high[im]))

    def _piece(s: Any, e: Any, q_up: float, q_dn: float) -> tuple[float, float, float]:
        p50, lo, hi = _sums(s, e)
        c_lo, c_hi = calibrated_band(p50, lo, hi, q_up, q_dn)
        return p50, c_lo, c_hi

    out: dict[str, Any] = {k: {} for k in _BAND_KEYS if k.startswith("blocks_")}
    tomorrow_parts: list[tuple[float, float, float]] = []
    today_parts: list[tuple[float, float, float]] = []
    for h in range(0, 24, 3):
        key = f"{h:02d}_{h + 3:02d}"
        q_up, q_dn = cal.q_up[h], cal.q_dn[h]

        t_part = _piece(tomorrow_np + h * hour, tomorrow_np + (h + 3) * hour, q_up, q_dn)
        tomorrow_parts.append(t_part)
        out["blocks_tomorrow_low"][key] = round(t_part[1], 3)
        out["blocks_tomorrow_high"][key] = round(t_part[2], 3)

        s, e = today_np + h * hour, today_np + (h + 3) * hour
        elapsed_end, future_start = min(e, now_np), max(s, now_np)
        act = actual_sum(s, elapsed_end) if elapsed_end > s else 0.0
        lo = hi = act
        if future_start < e:
            f_part = _piece(future_start, e, q_up, q_dn)
            today_parts.append(f_part)
            lo, hi = act + f_part[1], act + f_part[2]
        out["blocks_today_low"][key] = round(lo, 3)
        out["blocks_today_high"][key] = round(hi, 3)

    t_lo, t_hi = rss_band(tomorrow_parts)
    elapsed = actual_sum(today_np, min(tomorrow_np, now_np)) if now_np > today_np else 0.0
    d_lo, d_hi = rss_band(today_parts)
    n_lo, n_hi = calibrated_band(*_sums(now_np, _end_of_hours(p_times, now_np, 3)), cal.q_up_pool, cal.q_dn_pool)
    out.update(
        {
            "next_3h_low": round(n_lo, 3),
            "next_3h_high": round(n_hi, 3),
            "today_low": round(elapsed + d_lo, 3),
            "today_high": round(elapsed + d_hi, 3),
            "tomorrow_low": round(t_lo, 3),
            "tomorrow_high": round(t_hi, 3),
        }
    )
    return out


def _accumulate_pred_history(
    pred_history: dict,
    predictions: Any,
    now_ts: Any,
) -> dict:
    """Keep-first at ≤25h horizon; prune entries older than 30 days.

    Each target hour is stored the first time it enters the 24–25h window, so
    mae_7d/mae_30d measure genuine day-ahead forecast quality.  Targets beyond
    25h are deferred until the next hourly cycle when they enter the window.
    """
    import pandas as pd

    cutoff = now_ts.floor("1h") - pd.Timedelta(days=30)
    result = {ts: kwh for ts, kwh in pred_history.items() if pd.Timestamp(ts) >= cutoff}
    now_h = now_ts.floor("1h")
    for _, row in predictions.iterrows():
        ts = pd.Timestamp(row["timestamp"])
        if ts not in result and (ts - now_h).total_seconds() / 3600 <= 25:
            result[ts] = float(row["predicted_kwh"])
    return result


def _accumulate_band_history(
    band_history: dict,
    intervals: Any,
    new_ts: set,
    now_ts: Any,
) -> dict:
    """Store served (low_kwh, high_kwh) for the hours _accumulate_pred_history added in this update.

    Only hours in ``new_ts`` are stored so point and band come from the same forecast. Prunes with the same
    cutoff as pred_history (now floored to the hour minus 30 days). ``intervals is None`` returns the pruned input.
    """
    import pandas as pd

    cutoff = now_ts.floor("1h") - pd.Timedelta(days=30)
    result = {ts: band for ts, band in band_history.items() if pd.Timestamp(ts) >= cutoff}
    if intervals is None:
        return result
    for ts, lo, hi in zip(intervals["timestamp"], intervals["low_kwh"], intervals["high_kwh"], strict=True):
        ts = pd.Timestamp(ts)
        if ts in new_ts and ts not in result:
            result[ts] = (float(lo), float(hi))
    return result


def _shift_intervals(intervals: Any, delta: Any) -> Any:
    """Return a copy of ``intervals`` with low_kwh/high_kwh shifted by ``delta`` (matched by timestamp, missing = 0).

    Both indices are normalised to tz-naive before matching; each bound is floored at 0.
    """
    import numpy as np
    import pandas as pd

    out = intervals.copy()
    d = delta.copy()
    d_idx = pd.DatetimeIndex(d.index)
    d.index = d_idx.tz_localize(None) if d_idx.tz is not None else d.index
    ts = pd.DatetimeIndex(pd.to_datetime(out["timestamp"]))
    if ts.tz is not None:
        ts = ts.tz_localize(None)
    shift = d.reindex(ts).fillna(0.0).to_numpy()
    for col in ("low_kwh", "high_kwh"):
        out[col] = np.maximum(0.0, out[col].to_numpy() + shift)
    return out


def _safe_shift_intervals(intervals: Any, delta: Any) -> Any:
    """``_shift_intervals`` that never raises: calibration must not break a forecast update (keeps unshifted bands)."""
    try:
        return _shift_intervals(intervals, delta)
    except Exception as exc:
        _LOGGER.warning("Interval override shift failed, keeping unshifted bands: %s", exc)
        return intervals


def _compute_live_mae(
    pred_history: dict,  # {timestamp-like: predicted_kwh}
    actuals_df: Any,  # pd.DataFrame | None — cols: timestamp, gross_kwh
) -> tuple[float, int]:
    """Compute MAE between stored predictions and actuals for matched timestamps.

    Returns (mae, n_pairs).  mae is float('nan') when n_pairs == 0.
    Only hours present in both pred_history and actuals_df are included.

    DST fall-back caveat: during the October clock-back, the naive 02:xx hour
    appears twice in the history.  Both occurrences map to the same floor("1h")
    key here, so the second occurrence overwrites the first in actuals_map and
    the wrong actual may be matched to the prediction.  This is an accepted
    edge case (one hour per year) and not worth the complexity of tz-aware storage.
    """
    import pandas as pd

    if actuals_df is None or getattr(actuals_df, "empty", True) or not pred_history:
        return float("nan"), 0

    actuals_map = {
        pd.Timestamp(ts).floor("1h"): float(kwh) for ts, kwh in zip(actuals_df["timestamp"], actuals_df["gross_kwh"])
    }

    errors = []
    for ts, pred in pred_history.items():
        key = pd.Timestamp(ts).floor("1h")
        if key in actuals_map:
            errors.append(abs(actuals_map[key] - pred))

    n = len(errors)
    if n == 0:
        return float("nan"), 0
    return round(sum(errors) / n, 4), n


def _compute_anomaly(
    pred_history: dict,  # {timestamp-like: predicted_kwh}  keep-first, raw ts keys
    actuals_history: dict,  # {pd.Timestamp: float}            keep-last, floored 1h keys
    sigma_threshold: float,
    min_pairs: int = 10,
    now_ts: Any = None,
) -> tuple[bool, float | None, float | None, int]:
    """Return (is_anomaly, latest_abs_residual, residual_std, n_pairs).

    Fires when |latest actual − latest prediction| > sigma_threshold × std(all residuals).
    Returns (False, None, None, n) during cold start (< min_pairs matched pairs).

    DST fall-back caveat: the naive 02:xx hour appears twice in October; both map to
    the same floor("1h") key in pred_map, so the second overwrites the first — accepted
    edge case (one hour per year).
    """
    import numpy as np
    import pandas as pd

    if not pred_history or not actuals_history:
        return False, None, None, 0

    pred_map = {pd.Timestamp(ts).floor("1h"): kwh for ts, kwh in pred_history.items()}

    matched: dict = {}
    for ts, actual in actuals_history.items():
        key = pd.Timestamp(ts).floor("1h")
        if key in pred_map:
            matched[key] = actual - pred_map[key]

    n = len(matched)
    if n < min_pairs:
        return False, None, None, n

    latest_ts = max(matched.keys())
    latest_residual = matched[latest_ts]
    std = float(np.std(list(matched.values())))

    # Guard: near-perfect model → avoid spurious fires from floating-point noise
    if std < 0.01:
        return False, round(abs(latest_residual), 4), round(std, 4), n

    is_anomaly = abs(latest_residual) > sigma_threshold * std
    if now_ts is not None and now_ts - latest_ts > pd.Timedelta(hours=ANOMALY_MAX_AGE_H):
        is_anomaly = False  # nothing is known about the consumption now
    return is_anomaly, round(abs(latest_residual), 4), round(std, 4), n
