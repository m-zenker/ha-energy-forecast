from __future__ import annotations

import logging
import time
from datetime import date
from typing import TYPE_CHECKING

from .const import strip_tz as _strip_tz

if TYPE_CHECKING:
    import pandas as pd

_LOGGER = logging.getLogger("energy_forecast")

# Module-level OAuth token cache.  Avoids a new token request on every hourly
# forecast update (~24+ per day) and reduces the risk of SRG rate-limiting.
_srg_token: str | None = None
_srg_token_expires_at: float = 0.0  # Unix timestamp after which token is invalid

# Module-level geolocation ID cache.  Since lat/lon are fixed config values,
# the geolocation endpoint always returns the same station ID per location.
# Caching avoids ~24 redundant geolocation lookups per day (50% quota savings).
_srg_geo_id: dict[tuple[float, float], str] = {}  # (lat, lon) → geo station ID

# Canonical column list for weather DataFrames.  Used to return a properly-columned
# empty DataFrame on fetch failure so _engineer_features median-imputation applies
# instead of raising KeyError on missing columns.
_WEATHER_COLUMNS = [
    "timestamp",
    "temp_c",
    "precipitation_mm",
    "sunshine_min",
    "wind_kmh",
    "cloud_cover_pct",
    "direct_radiation_wm2",
    "humidity",
]

# Delay before each retry attempt; the attempt count is derived from it (1 initial + one per
# delay), so hand-editing this tuple can never desynchronise the two.
_ARCHIVE_BACKOFF_S = (2, 4, 8)


def _parse_sunshine_min(sunshine_seconds: list) -> list:
    """Convert Open-Meteo sunshine_duration (seconds) to minutes, clamped to [0, 60].

    Values above 60 min/h are physically impossible for hourly slots and indicate
    API bugs or schema drift; they are clamped and logged as a warning. Null values
    become NaN, so they are imputed by the median later.
    """
    result = [float("nan") if s is None else s / 60.0 for s in sunshine_seconds]
    over = [v for v in result if v > 60.0]
    if over:
        _LOGGER.warning(
            "sunshine_duration contains %d value(s) > 60 min/h (max=%.1f) — clamping. "
            "This may indicate an API schema change.",
            len(over),
            max(over),
        )
    return [60.0 if v > 60.0 else v for v in result]


def describe_error(exc: BaseException) -> str:
    """Return log text for *exc* without the request address, which holds the home coordinates."""
    import requests

    if not isinstance(exc, requests.RequestException):
        return f"{type(exc).__name__}: {exc}"
    status = getattr(exc.response, "status_code", None)
    return type(exc).__name__ if status is None else f"{type(exc).__name__} {status}"


def fetch_historical_weather(
    lat: float, lon: float, start_date: date, end_date: date, timezone: str = "Europe/Zurich"
) -> pd.DataFrame:
    """Fetch hourly historical weather from the Open-Meteo Archive API.

    Returns a DataFrame with columns:
        timestamp (naive, UTC+local via timezone param), temp_c,
        precipitation_mm, sunshine_min, wind_kmh,
        cloud_cover_pct, direct_radiation_wm2, humidity
    """
    import urllib.parse

    import numpy as np
    import pandas as pd
    import requests

    # Coerce defensively: AppDaemon's get_timezone() is type-hinted -> str but
    # can return a pytz tzinfo object at runtime (GitHub Discussion #15) --
    # str() recovers the IANA zone key from both pytz and zoneinfo objects.
    tz_encoded = urllib.parse.quote(str(timezone), safe="")
    url = (
        "https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={lat}&longitude={lon}"
        f"&start_date={start_date.isoformat()}&end_date={end_date.isoformat()}"
        "&hourly=temperature_2m,precipitation,sunshine_duration,windspeed_10m"
        ",cloud_cover,direct_radiation,relative_humidity_2m"
        f"&timezone={tz_encoded}"
    )
    max_attempts = len(_ARCHIVE_BACKOFF_S) + 1
    last_exc: requests.RequestException | None = None
    for attempt in range(max_attempts):
        try:
            res = requests.get(url, timeout=30)
            res.raise_for_status()
            break
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status is None or (status < 500 and status != 429):
                # 4xx other than 429 (or no response object) — not transient, fail immediately
                raise type(exc)(describe_error(exc), response=exc.response) from None
            last_exc = exc
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as exc:
            last_exc = exc
        except requests.RequestException as exc:
            raise type(exc)(describe_error(exc), response=exc.response) from None
        if attempt < max_attempts - 1:
            delay = _ARCHIVE_BACKOFF_S[attempt]
            _LOGGER.info(
                "Open-Meteo archive request failed (attempt %d/%d): %s — retrying in %ds",
                attempt + 1,
                max_attempts,
                describe_error(last_exc),
                delay,
            )
            time.sleep(delay)
    else:
        _LOGGER.warning(
            "Open-Meteo archive request failed after %d attempts: %s",
            max_attempts,
            describe_error(last_exc),
        )
        raise type(last_exc)(describe_error(last_exc), response=last_exc.response) from None

    h = res.json()["hourly"]
    n = len(h["time"])
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(h["time"]),
            "temp_c": h["temperature_2m"],
            "precipitation_mm": h["precipitation"],
            # Open-Meteo returns sunshine_duration in seconds; model expects minutes
            "sunshine_min": _parse_sunshine_min(h["sunshine_duration"]),
            "wind_kmh": h["windspeed_10m"],
            # Default to NaN (not 0) when the field is absent so the safety-net NaN fill
            # in _engineer_features applies the feature median rather than 0% cloud cover
            # (which would falsely imply a perfectly clear sky).
            "cloud_cover_pct": h.get("cloud_cover", [np.nan] * n),
            "direct_radiation_wm2": h.get("direct_radiation", [np.nan] * n),
            "humidity": h.get("relative_humidity_2m", [np.nan] * n),
        }
    )


def forecast_covers(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> bool:
    """True iff *df* has forecast rows from *start* on that reach *end* (naive local timestamps).

    An empty frame (both providers failed), a frame without a ``timestamp`` column, or Open-Meteo's
    past tail alone does not cover.
    """
    import pandas as pd

    if "timestamp" not in df.columns or df.empty:
        return False
    ts = pd.to_datetime(df["timestamp"])
    return bool((ts >= start).any()) and ts.max() >= end


def _tag_source(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Record which provider produced the frame (metadata only; data untouched)."""
    df.attrs["weather_source"] = source
    return df


def fetch_forecast(
    plz: str,
    lat: float,
    lon: float,
    client_id: str | None = None,
    client_secret: str | None = None,
    timezone: str = "Europe/Zurich",
) -> pd.DataFrame:
    """Fetches high-quality forecast from SRG-SSR API with Open-Meteo fallback.

    When SRG credentials are provided and the fetch succeeds, Open-Meteo is
    called as a supplement to fill in cloud_cover_pct, direct_radiation_wm2,
    and the 3-day historical tail needed to anchor temp_rolling_3d.  SRG
    values for temp_c, precipitation_mm, sunshine_min, wind_kmh are preserved.
    """
    import pandas as pd
    import requests

    if not client_id or not client_secret:
        return _tag_source(fetch_open_meteo(lat, lon, timezone=timezone), "open_meteo")

    try:
        # 1. Get OAuth Token (cached for 55 minutes to avoid rate-limiting).
        global _srg_token, _srg_token_expires_at
        if _srg_token is None or time.monotonic() >= _srg_token_expires_at:
            auth_url = "https://api.srgssr.ch/oauth/v1/accesstoken?grant_type=client_credentials"
            auth_res = requests.post(auth_url, auth=(client_id, client_secret), timeout=10)
            auth_res.raise_for_status()
            try:
                _srg_token = auth_res.json()["access_token"]
                _srg_token_expires_at = time.monotonic() + 55 * 60  # 55-minute window
            except (ValueError, KeyError):
                _LOGGER.warning(
                    "SRG-SSR auth failed — HTTP %s, unreadable answer — falling back to Open-Meteo.",
                    auth_res.status_code,
                )
                return _tag_source(fetch_open_meteo(lat, lon, timezone=timezone), "open_meteo")
        token = _srg_token
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}

        # 2. Resolve geolocation ID (cached — station doesn't change for fixed coordinates).
        # The Freemium plan locks a single registered location; using lat/lon ensures
        # we always resolve the same station that was registered in the developer app.
        global _srg_geo_id
        loc_key = (lat, lon)
        if loc_key not in _srg_geo_id:
            geo_res = requests.get(
                f"https://api.srgssr.ch/srf-meteo/v2/geolocations?latitude={lat}&longitude={lon}",
                headers=headers,
                timeout=10,
            )
            geo_res.raise_for_status()
            geo_hits = geo_res.json()
            geo_id = geo_hits[0]["id"] if geo_hits else None

            if not geo_id:
                _LOGGER.warning("SRG-SSR geolocation lookup returned no results — falling back to Open-Meteo.")
                return _tag_source(fetch_open_meteo(lat, lon, timezone=timezone), "open_meteo")
            _srg_geo_id[loc_key] = geo_id
        geo_id = _srg_geo_id[loc_key]

        # 3. Get Forecast (60min intervals)
        forecast_url = f"https://api.srgssr.ch/srf-meteo/v2/forecastpoint/{geo_id}"
        res = requests.get(forecast_url, headers=headers, timeout=10)
        if res.status_code in (400, 404):
            _srg_geo_id.pop(loc_key, None)  # the station number is no longer valid: look it up again next time
        res.raise_for_status()
        try:
            data = res.json()
        except ValueError:
            _LOGGER.warning(
                "SRG-SSR forecast parse failed — HTTP %s, unreadable answer — falling back to Open-Meteo.",
                res.status_code,
            )
            return _tag_source(fetch_open_meteo(lat, lon, timezone=timezone), "open_meteo")

        records = []
        for hour in data.get("hours", []):
            records.append(
                {
                    "timestamp": hour.get("date_time"),
                    "temp_c": float(hour["TTT_C"]),  # missing or null: fall back, never invent 0 °C
                    "precipitation_mm": float(hour.get("RRR_MM", 0)),
                    "sunshine_min": float(hour.get("SUN_MIN", 0)),
                    "wind_kmh": float(hour.get("FF_KMH", 0)),
                }
            )

        if not records:
            raise ValueError("response has no hourly rows")
        srg_df = pd.DataFrame(records)

        # 3. Supplement with Open-Meteo: cloud/radiation + 3-day historical tail
        om_df = fetch_open_meteo(lat, lon, timezone=timezone)
        return _tag_source(_supplement_from_open_meteo(srg_df, om_df, timezone=timezone), "srg")

    except (requests.RequestException, KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, requests.HTTPError) and exc.response is not None and exc.response.status_code == 401:
            _srg_token = None  # force re-auth on next call
            _srg_token_expires_at = 0.0
        _LOGGER.warning("SRG-SSR forecast failed (%s) — falling back to Open-Meteo.", describe_error(exc))
    # Outside the except block: a later error must not carry the SRG error, with its address, along.
    return _tag_source(fetch_open_meteo(lat, lon, timezone=timezone), "open_meteo")


def _supplement_from_open_meteo(
    srg_df: pd.DataFrame, om_df: pd.DataFrame, timezone: str = "Europe/Zurich"
) -> pd.DataFrame:
    """Merge Open-Meteo data into an SRG forecast DataFrame.

    Combines two sources into one DataFrame:
      - Historical rows (timestamps before the SRG window) from Open-Meteo only,
        providing the 3-day tail needed to anchor temp_rolling_3d.
      - Future rows (SRG timestamps): SRG values for temp_c, precipitation_mm,
        sunshine_min, wind_kmh; cloud_cover_pct, direct_radiation_wm2, and
        humidity from Open-Meteo (joined by timestamp, NaN where OM has no matching row).

    If om_df is empty (Open-Meteo call failed), returns srg_df unchanged.
    """
    import pandas as pd

    if om_df.empty:
        return srg_df

    srg_df = srg_df.copy()
    try:
        srg_df["timestamp"] = pd.to_datetime(srg_df["timestamp"])
    except ValueError:
        # SRG strings carry mixed UTC offsets (+01:00 / +02:00 across DST boundary);
        # utc=True normalises them before converting to local time.
        srg_df["timestamp"] = pd.to_datetime(srg_df["timestamp"], utc=True)
    srg_df = _strip_tz(srg_df, timezone)
    om_df = om_df.copy()
    om_df["timestamp"] = pd.to_datetime(om_df["timestamp"])

    srg_start = srg_df["timestamp"].min()

    # Historical tail: Open-Meteo rows before the SRG window
    om_hist = om_df[om_df["timestamp"] < srg_start].copy()

    # Cloud/radiation/humidity columns to pull from Open-Meteo for future rows.
    # Guard against API schema drift: only select columns that actually exist.
    desired_supplement = ["cloud_cover_pct", "direct_radiation_wm2", "humidity"]
    available_supplement = [c for c in desired_supplement if c in om_df.columns]
    if not available_supplement:
        _LOGGER.warning(
            "_supplement_from_open_meteo: Open-Meteo response missing supplement columns "
            "(%s) — SRG forecast returned without supplement.",
            desired_supplement,
        )
        return srg_df
    om_supplement_cols = ["timestamp"] + available_supplement
    om_future = om_df[om_df["timestamp"] >= srg_start][om_supplement_cols]

    # Join supplement columns onto SRG future rows
    srg_df = srg_df.merge(om_future, on="timestamp", how="left")

    # Stack historical tail above SRG future rows
    combined = pd.concat([om_hist, srg_df], ignore_index=True)
    return combined.sort_values("timestamp").reset_index(drop=True)


def fetch_open_meteo(lat: float, lon: float, timezone: str = "Europe/Zurich", past_days: int = 3) -> pd.DataFrame:
    """Forecast (+ measured historical tail) using the free Open-Meteo API.

    past_days adds measured history before the forecast window; default=3 anchors
    temp_rolling_3d. Pass past_days=7 from _retrain to cover the 5-day archive lag.
    This anchors the temp_rolling_3d feature in _engineer_features so the
    3-day rolling mean is based on real observations, not forecast values.
    """
    import urllib.parse

    import numpy as np
    import pandas as pd
    import requests

    # Coerce defensively: AppDaemon's get_timezone() is type-hinted -> str but
    # can return a pytz tzinfo object at runtime (GitHub Discussion #15) --
    # str() recovers the IANA zone key from both pytz and zoneinfo objects.
    tz_encoded = urllib.parse.quote(str(timezone), safe="")
    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
        "&hourly=temperature_2m,precipitation,sunshine_duration,windspeed_10m"
        ",cloud_cover,direct_radiation,relative_humidity_2m"
        f"&past_days={past_days}"
        f"&timezone={tz_encoded}"
    )
    try:
        res = requests.get(url, timeout=10)
        res.raise_for_status()
        h = res.json()["hourly"]
        n = len(h["time"])
        # Open-Meteo returns sunshine_duration in seconds; model expects minutes.
        # Use .get() with zero-filled fallbacks in case any field is absent.
        sunshine_s = h.get("sunshine_duration", [0] * n)
        return pd.DataFrame(
            {
                "timestamp": pd.to_datetime(h["time"]),
                "temp_c": h["temperature_2m"],
                "precipitation_mm": h["precipitation"],
                "sunshine_min": _parse_sunshine_min(sunshine_s),
                "wind_kmh": h["windspeed_10m"],
                # Default to NaN (not 0) so missing data is imputed by median, not
                # interpreted as "perfectly clear sky" / "zero radiation".
                "cloud_cover_pct": h.get("cloud_cover", [np.nan] * n),
                "direct_radiation_wm2": h.get("direct_radiation", [np.nan] * n),
                "humidity": h.get("relative_humidity_2m", [np.nan] * n),
            }
        )
    except (requests.RequestException, KeyError, TypeError, ValueError) as exc:
        _LOGGER.warning(
            "Open-Meteo forecast fetch failed (%s) — weather features will be imputed from training medians.",
            describe_error(exc),
        )
        # Typed empty frame: a bare columns-only DataFrame has object dtype, which
        # later makes np.exp()/np.maximum() fail in _engineer_features.
        empty = pd.DataFrame(columns=_WEATHER_COLUMNS)
        for col in _WEATHER_COLUMNS:
            empty[col] = empty[col].astype("datetime64[ns]" if col == "timestamp" else "float64")
        return empty
