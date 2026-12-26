"""
energy_history_backfill.py — One-off AppDaemon app to backfill energy_history.csv
from Home Assistant long-term statistics via direct SQLite access.

HOW TO USE
----------
1. Copy this file into your AppDaemon apps folder alongside energy_forecast.py.

2. Add the following block to apps.yaml (no token needed):

       energy_history_backfill:
         module: energy_forecast.energy_history_backfill
         class: EnergyHistoryBackfill
         energy_sensor: sensor.gplugk_z_ei
         ha_db_path: /config/home-assistant_v2.db   # default for HAOS
         # timezone: Europe/Zurich   # optional; defaults to HA's own configured
                                     # timezone. Set explicitly only if AppDaemon's
                                     # timezone differs from your HA instance's.
         # cache_path: ...          # only if the main app has cache_path: the same value

3. AppDaemon will start the app automatically. Watch the AppDaemon log for
   the final summary line.

4. Once you see "Backfill complete — remove this app from apps.yaml", do exactly
   that and delete this file.

DETAILS
-------
- Reads the HA `statistics` table directly via sqlite3 — no REST API, no token.
  The `statistics` table is never purged by the recorder.
- Joins `statistics_meta` to filter by statistic_id (= entity_id).
- The `sum` column is the cumulative kWh total; we diff() to get per-hour kWh.
- Negative diffs (meter reset) are clipped to 0.
- Hours > MAX_HOURLY_KWH (50 kWh) are dropped as spikes/resets.
- Merges into the existing CSV — CSV wins on timestamp conflicts.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import hassapi as hass

from . import history_units, storage, units
from .const import CACHE_PATH, resolve_timezone

_LOGGER = logging.getLogger("energy_forecast")

# ── Tunables ──────────────────────────────────────────────────────────────────
LOOKBACK_YEARS = 1
MAX_HOURLY_KWH = 50.0
DEFAULT_DB_PATH = "/config/home-assistant_v2.db"


class EnergyHistoryBackfill(hass.Hass):
    """Runs once on startup, backfills the CSV from the HA SQLite DB."""

    def initialize(self) -> None:
        global _LOGGER
        _LOGGER = self.logger
        _LOGGER.info("=" * 60)
        _LOGGER.info("EnergyHistoryBackfill starting…")
        self.run_in(self._run, 5)

    def _run(self, kwargs: dict) -> None:
        try:
            self._backfill()
        except Exception as exc:  # noqa: BLE001
            import traceback

            _LOGGER.error("Backfill FAILED: %s\n%s", exc, traceback.format_exc())

    # ── Main logic ────────────────────────────────────────────────────────────

    def _backfill(self) -> None:
        import sqlite3

        import pandas as pd

        entity_id = self.args["energy_sensor"]
        db_path = self.args.get("ha_db_path", DEFAULT_DB_PATH)
        cache_path = Path(self.args.get("cache_path") or CACHE_PATH)
        timezone: str = resolve_timezone(self.args.get("timezone") or None, self.get_timezone(), _LOGGER)

        if not Path(db_path).exists():
            raise FileNotFoundError(
                f"HA database not found at '{db_path}'. "
                "Check ha_db_path in apps.yaml. "
                "Common paths: /config/home-assistant_v2.db (HAOS addon), "
                "/homeassistant/home-assistant_v2.db (some setups)."
            )

        _LOGGER.info("Reading statistics for %s from %s …", entity_id, db_path)
        _LOGGER.info("Using timezone: %s", timezone)
        _LOGGER.info("History file: %s", cache_path)

        cutoff_ts = (datetime.now(tz=UTC) - timedelta(days=365 * LOOKBACK_YEARS)).timestamp()

        # ── 1. Query the statistics table ─────────────────────────────────────
        # HA stores timestamps as Unix epoch in `start_ts` (since ~2022.10).
        # Older installs used a `start` datetime column — we handle both.
        con = sqlite3.connect(db_path)
        try:
            cols = {row[1] for row in con.execute("PRAGMA table_info(statistics)")}

            if "start_ts" in cols:
                ts_expr = "s.start_ts"
                where_col = "s.start_ts"
                cutoff_val: float | str = cutoff_ts
            else:
                cutoff_val = datetime.utcfromtimestamp(cutoff_ts).strftime("%Y-%m-%d %H:%M:%S")
                ts_expr = "strftime('%s', s.start)"
                where_col = "s.start"

            # where_col is a hardcoded column reference, not user input.
            # cutoff_val is passed as a bound parameter to prevent injection.
            query = f"""
                SELECT
                    {ts_expr}  AS epoch,
                    s.sum      AS cumsum,
                    sm.unit_of_measurement
                FROM statistics s
                JOIN statistics_meta sm ON s.metadata_id = sm.id
                WHERE sm.statistic_id = ?
                  AND {where_col} >= ?
                ORDER BY epoch
            """
            rows = con.execute(query, (entity_id, cutoff_val)).fetchall()
        finally:
            con.close()

        if not rows:
            raise ValueError(
                f"No statistics rows found for '{entity_id}' in the last "
                f"{LOOKBACK_YEARS} year(s). "
                "Check that the entity has state_class: total_increasing and "
                "has been tracked by the recorder."
            )

        _LOGGER.info("Retrieved %d raw statistic rows from DB.", len(rows))

        # The statistics have a unit of their own. As in the main app, the setting counts instead of it.
        statistics_unit, setting = units.clean(rows[0][2]), units.clean(self.args.get("energy_unit"))
        unit = setting or statistics_unit
        if setting and statistics_unit and setting != statistics_unit:
            _LOGGER.warning(
                "The statistics are in %s, but energy_unit is %s, which is used. If the statistics are right, remove "
                "energy_unit here, restore %s and import again.",
                statistics_unit,
                setting,
                cache_path,
            )
        factor = units.energy_factor(unit)  # raises for a unit that cannot be converted, before anything is written
        if factor != 1.0:
            _LOGGER.info("Applying unit conversion: %s → kWh (×%.4g)", unit, factor)

        # ── 2. Convert to hourly kWh ──────────────────────────────────────────
        df = pd.DataFrame(rows, columns=["epoch", "cumsum", "unit"]).drop(columns="unit")
        df["epoch"] = pd.to_numeric(df["epoch"], errors="coerce")
        df["cumsum"] = pd.to_numeric(df["cumsum"], errors="coerce")
        df = df.dropna()

        # Convert Unix epoch → naive local timestamp (resolved timezone, see resolve_timezone())
        df["timestamp"] = pd.to_datetime(df["epoch"], unit="s", utc=True).dt.tz_convert(timezone).dt.tz_localize(None)

        df = df.sort_values("timestamp").reset_index(drop=True)

        # Diff cumulative sum → per-hour kWh; apply unit conversion.
        # A negative raw diff (meter reset) is dropped, not clipped-and-kept —
        # true consumption during a reset is unknown, unlike a genuinely flat hour.
        # All three conditions are evaluated against the pre-dropna index together
        # to avoid a boolean-Series alignment mismatch after row removal.
        raw_diff = df["cumsum"].diff()
        df["gross_kwh"] = raw_diff.clip(lower=0) * factor
        valid = raw_diff.notna() & (raw_diff >= 0) & (df["gross_kwh"] < MAX_HOURLY_KWH)
        df = df[valid]

        df_new = df[["timestamp", "gross_kwh"]].reset_index(drop=True)
        _LOGGER.info("After diff & filtering: %d clean hourly rows.", len(df_new))

        # ── 3. Merge into the existing CSV — its rows win on conflicts ─────────
        # The first training of the main app writes the same file at about the same time:
        # read, merge, and replace under the lock that it uses too.
        with storage.file_lock(cache_path):
            converts = factor != 1.0 and not self.args.get("energy_unit")  # older versions used the setting too
            history_units.before_import(cache_path, cache_path.parent / "units.json", converts)
            df_cache = storage.read_history_csv(cache_path, ["gross_kwh"], timezone=timezone)
            _LOGGER.info("Loaded %d existing rows from %s.", len(df_cache), cache_path)
            combined = (
                pd.concat([df_new, df_cache] if not df_cache.empty else [df_new])  # cache last → keep="last" favours it
                .drop_duplicates(subset=["timestamp"], keep="last")
                .sort_values("timestamp")
                .dropna(subset=["timestamp", "gross_kwh"])
                .reset_index(drop=True)
            )
            storage.write_csv(combined, cache_path)

        added = len(combined) - len(df_cache)
        date_range = f"{combined['timestamp'].min().date()} → {combined['timestamp'].max().date()}"

        _LOGGER.info(
            "Saved %d rows to %s (%+d rows added). Range: %s.",
            len(combined),
            cache_path,
            added,
            date_range,
        )
        _LOGGER.info("=" * 60)
        _LOGGER.info(
            "Backfill complete — remove 'energy_history_backfill' from apps.yaml and delete energy_history_backfill.py."
        )
        _LOGGER.info("=" * 60)
