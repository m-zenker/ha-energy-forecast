"""Tests for energy_history_backfill unit conversion."""

from __future__ import annotations

import sqlite3
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from energy_forecast.units import UnsupportedUnit


class _BackfillStub:
    """Minimal stub with only what _backfill() accesses (self.args, self.get_timezone)."""

    def __init__(self, args: dict, ha_timezone: str | None = None):
        self.args = args
        self._ha_timezone = ha_timezone

    def get_timezone(self) -> str | None:
        return self._ha_timezone


def _run_backfill(
    energy_unit: str,
    cumsum_rows: list[tuple],
    tmp_path,
    timezone_arg: str | None = None,
    ha_timezone: str | None = None,
) -> pd.DataFrame:
    """Run EnergyHistoryBackfill._backfill() with a mocked SQLite DB.

    Args:
        energy_unit: Value for the energy_unit arg (e.g. "kWh", "MWh").
        cumsum_rows: List of (epoch_seconds, cumulative_sum) tuples as the
                     statistics table would return.
        tmp_path:    pytest tmp_path fixture for the CSV output.
        timezone_arg: Value for the optional `timezone` apps.yaml key, or
                      None to omit it.
        ha_timezone:  Value returned by self.get_timezone() (simulates HA's
                      own configured timezone), or None.

    Returns:
        DataFrame read from the written CSV.
    """
    from energy_forecast.energy_history_backfill import EnergyHistoryBackfill

    args = {
        "energy_sensor": "sensor.grid_import",
        "ha_db_path": str(tmp_path / "fake.db"),
        "energy_unit": energy_unit,
    }
    if timezone_arg is not None:
        args["timezone"] = timezone_arg
    stub = _BackfillStub(args=args, ha_timezone=ha_timezone)
    cache_path = tmp_path / "energy_history.csv"

    # Create the fake DB file so Path(db_path).exists() passes
    (tmp_path / "fake.db").touch()

    # Mock sqlite3.connect so no real DB access occurs
    mock_con = MagicMock()
    # First execute() call: PRAGMA table_info → row[1] must contain "start_ts"
    pragma_rows = [(0, "start_ts", "REAL", 0, None, 0)]
    # Second execute() call: statistics query → rows with (epoch, cumsum)
    mock_cursor = MagicMock()
    mock_cursor.fetchall.return_value = [(*row, None) for row in cumsum_rows]  # no unit: the setting counts
    mock_con.execute.side_effect = [pragma_rows, mock_cursor]

    with (
        patch("energy_forecast.energy_history_backfill.CACHE_PATH", cache_path),
        patch("sqlite3.connect", return_value=mock_con),
    ):
        EnergyHistoryBackfill._backfill(stub)

    return pd.read_csv(cache_path)


class TestBackfillUnitMultiplier:
    """Backfill applies energy_unit conversion before writing the CSV."""

    def test_kwh_sensor_unchanged(self, tmp_path):
        """Default kWh unit: diff values are stored as-is (no scaling)."""
        # Cumulative kWh: 0 → 1.5 → 3.0 over two hours
        base = 1705312800.0  # 2024-01-15 09:00 UTC
        rows = [(base, 0.0), (base + 3600, 1.5), (base + 7200, 3.0)]
        df = _run_backfill("kWh", rows, tmp_path)
        assert len(df) > 0
        assert all(df["gross_kwh"] <= 50.0)
        assert any(abs(v - 1.5) < 1e-6 for v in df["gross_kwh"])

    def test_mwh_sensor_scaled(self, tmp_path):
        """energy_unit=MWh: diff values multiplied by 1000 before storage."""
        # Cumulative MWh: 0 → 0.0015 → 0.003 over two hours
        base = 1705312800.0  # 2024-01-15 09:00 UTC
        rows = [(base, 0.0), (base + 3600, 0.0015), (base + 7200, 0.003)]
        df = _run_backfill("MWh", rows, tmp_path)
        assert len(df) > 0
        # 0.0015 MWh × 1000 = 1.5 kWh
        assert any(abs(v - 1.5) < 1e-6 for v in df["gross_kwh"])


class TestBackfillZeroConsumptionKept:
    """gross_kwh == 0 (e.g. solar covering 100% of load for an hour) is a real
    reading and must be kept as a row, not silently dropped like a bad reading."""

    def test_zero_diff_hour_kept_not_dropped(self, tmp_path):
        base = 1705312800.0  # 2024-01-15 09:00 UTC
        rows = [
            (base, 0.0),
            (base + 3600, 1.5),  # diff 1.5
            (base + 7200, 1.5),  # diff 0.0 — flat hour, e.g. solar covered the load
            (base + 10800, 3.0),  # diff 1.5
        ]
        df = _run_backfill("kWh", rows, tmp_path)
        # First row's diff is NaN (no prior reading) and is correctly dropped —
        # the other three diffs (1.5, 0.0, 1.5) must all be kept.
        assert len(df) == 3
        assert any(abs(v - 0.0) < 1e-9 for v in df["gross_kwh"])

    def test_meter_reset_dropped_not_fabricated_as_zero(self, tmp_path):
        """A meter reset (negative raw diff) must be dropped, not recorded as a
        fabricated gross_kwh=0.0 — true consumption during a reset is unknown,
        unlike a genuinely flat hour where the raw diff really is 0."""
        base = 1705312800.0  # 2024-01-15 09:00 UTC
        rows = [
            (base, 100.0),
            (base + 3600, 99.0),  # meter reset: raw diff -1.0
            (base + 7200, 101.0),  # diff 2.0 → kept normally
        ]
        df = _run_backfill("kWh", rows, tmp_path)
        # Only the h2 diff (2.0) should survive; the reset hour is dropped, not zeroed.
        assert len(df) == 1
        assert abs(df["gross_kwh"].iloc[0] - 2.0) < 1e-6


class TestBackfillTimezone:
    """_backfill() must honour timezone/get_timezone() instead of hardcoding Europe/Zurich."""

    def test_default_falls_back_to_europe_zurich(self, tmp_path):
        # base = 2024-01-15 10:00 UTC; the first row's diff is NaN and is
        # dropped, so the surviving row is timestamped at base+3600
        # (2024-01-15 11:00 UTC) == 2024-01-15 12:00 CET.
        base = 1705312800.0
        rows = [(base, 0.0), (base + 3600, 1.5)]
        df = _run_backfill("kWh", rows, tmp_path, timezone_arg=None, ha_timezone=None)
        assert pd.Timestamp(df["timestamp"].iloc[0]) == pd.Timestamp("2024-01-15 12:00:00")

    def test_explicit_timezone_arg_used(self, tmp_path):
        # Surviving row at base+3600 == 2024-01-15 11:00 UTC.
        base = 1705312800.0
        rows = [(base, 0.0), (base + 3600, 1.5)]
        df = _run_backfill("kWh", rows, tmp_path, timezone_arg="America/New_York", ha_timezone=None)
        # January = EST = UTC-5
        assert pd.Timestamp(df["timestamp"].iloc[0]) == pd.Timestamp("2024-01-15 06:00:00")

    def test_falls_back_to_get_timezone_when_arg_absent(self, tmp_path):
        base = 1705312800.0
        rows = [(base, 0.0), (base + 3600, 1.5)]
        df = _run_backfill("kWh", rows, tmp_path, timezone_arg=None, ha_timezone="America/New_York")
        assert pd.Timestamp(df["timestamp"].iloc[0]) == pd.Timestamp("2024-01-15 06:00:00")

    def test_mismatch_between_arg_and_ha_timezone_logs_warning(self, tmp_path, caplog):
        import logging

        base = 1705312800.0
        rows = [(base, 0.0), (base + 3600, 1.5)]
        with caplog.at_level(logging.WARNING, logger="energy_forecast"):
            _run_backfill("kWh", rows, tmp_path, timezone_arg="Europe/Zurich", ha_timezone="America/New_York")
        assert any("America/New_York" in r.message for r in caplog.records)


class TestBackfillAndRetrain:
    """The import and the first training write the same file seconds apart (11.2)."""

    IMPORTED = pd.date_range("2024-01-01", periods=48, freq="1h")

    def _backfill(self, cache_path, tmp_path):
        from energy_forecast import energy_history_backfill as module

        (tmp_path / "fake.db").touch()
        start = int(pd.Timestamp("2023-12-31 22:00", tz="UTC").timestamp())
        rows = [(start + 3600 * i, float(i), "kWh") for i in range(49)]
        con = MagicMock()
        con.execute.side_effect = lambda sql, *a: (
            [(0, "start_ts")] if "PRAGMA" in sql else MagicMock(fetchall=lambda: rows)
        )
        args = {"energy_sensor": "sensor.x", "ha_db_path": str(tmp_path / "fake.db"), "timezone": "Europe/Zurich"}
        with patch.object(module, "CACHE_PATH", cache_path), patch("sqlite3.connect", return_value=con):
            module.EnergyHistoryBackfill._backfill(_BackfillStub(args))

    def _retrain(self, cache_path, monkeypatch):
        from energy_forecast import ha_data

        now = pd.Timestamp.now(tz="Europe/Zurich").floor("1h")
        ts = pd.date_range(now - pd.Timedelta(hours=5), now, freq="1h")
        raw = pd.DataFrame({"timestamp": ts, "value": range(100, 100 + len(ts))})
        monkeypatch.setattr(ha_data, "_fetch_history", lambda *a, **k: raw.copy())
        ha_data.fetch_energy_history(MagicMock(), "sensor.x", cache_path)
        return len(ts) - 2  # no increment for the first hour, and the open hour is not stored

    def _assert_complete(self, cache_path, fresh_rows):
        ts = pd.to_datetime(pd.read_csv(cache_path)["timestamp"], format="mixed")
        assert set(self.IMPORTED) <= set(ts)
        assert len(ts) == len(self.IMPORTED) + fresh_rows

    def test_one_after_the_other(self, tmp_path, monkeypatch):
        for name, order in (("a.csv", "import first"), ("b.csv", "retrain first")):
            path = tmp_path / name
            if order == "import first":
                self._backfill(path, tmp_path)
            fresh = self._retrain(path, monkeypatch)
            if order == "retrain first":
                self._backfill(path, tmp_path)
            self._assert_complete(path, fresh)

    def test_backfill_and_retrain_keep_all_rows(self, tmp_path, monkeypatch):
        """The retrain saves while the import is between reading and saving."""
        import threading

        path = tmp_path / "energy_history.csv"
        pd.DataFrame({"timestamp": ["2024-01-01 00:00:00"], "gross_kwh": [1.0]}).to_csv(path, index=False)
        result = {}
        retrain = threading.Thread(target=lambda: result.update(fresh=self._retrain(path, monkeypatch)))
        real_concat = pd.concat

        def concat(*args, **kwargs):
            if threading.current_thread() is threading.main_thread() and not result.get("started"):
                result["started"] = True
                retrain.start()
                retrain.join(1)  # with the lock, the retrain waits here instead of saving
            return real_concat(*args, **kwargs)

        monkeypatch.setattr(pd, "concat", concat)
        self._backfill(path, tmp_path)
        retrain.join(30)
        self._assert_complete(path, result["fresh"])

    def test_damaged_line_keeps_the_other_rows(self, tmp_path):
        path = tmp_path / "energy_history.csv"
        path.write_text("timestamp,gross_kwh\n2022-05-01 10:00:00,0.5\ngarbage\n")
        self._backfill(path, tmp_path)
        assert "2022-05-01 10:00:00,0.5" in path.read_text()
        assert len(pd.read_csv(path)) == 49


def _import_from_database(tmp_path, statistics_unit, **settings):
    """Import three hourly sums (0, 2000, 5000) from a real SQLite file; the path of the history."""
    from energy_forecast.energy_history_backfill import EnergyHistoryBackfill

    database = tmp_path / "ha.db"
    con = sqlite3.connect(database)
    con.execute("CREATE TABLE statistics_meta (id INTEGER, statistic_id TEXT, unit_of_measurement TEXT)")
    con.execute("CREATE TABLE statistics (metadata_id INTEGER, start_ts REAL, sum REAL)")
    con.execute("INSERT INTO statistics_meta VALUES (1, 'sensor.grid_import', ?)", (statistics_unit,))
    start = pd.Timestamp.now(tz="UTC").floor("1h") - pd.Timedelta(days=2)
    for hour, total in enumerate([0, 2000, 5000]):
        con.execute("INSERT INTO statistics VALUES (1, ?, ?)", ((start + pd.Timedelta(hours=hour)).timestamp(), total))
    con.commit()
    con.close()
    path = tmp_path / "energy_history.csv"
    stub = _BackfillStub({"energy_sensor": "sensor.grid_import", "ha_db_path": str(database), **settings})
    with patch("energy_forecast.energy_history_backfill.CACHE_PATH", path):
        EnergyHistoryBackfill._backfill(stub)
    return path


@pytest.mark.parametrize(
    "statistics_unit, settings",
    [("Wh", {}), (None, {"energy_unit": "Wh"}), ("", {"energy_unit": "Wh"}), ("kWh", {"energy_unit": "Wh"})],
)
def test_backfill_uses_statistics_unit(tmp_path, statistics_unit, settings):
    """Statistics keep their own unit; as in the main app, the setting counts instead of it."""
    path = _import_from_database(tmp_path, statistics_unit, **settings)
    assert pd.read_csv(path)["gross_kwh"].tolist() == pytest.approx([2.0, 3.0])


@pytest.mark.parametrize(
    "statistics_unit, setting, warns", [("kWh", "Wh", True), ("Wh", "Wh", False), (None, "Wh", False)]
)
def test_import_warns_if_the_setting_differs(tmp_path, caplog, statistics_unit, setting, warns):
    _import_from_database(tmp_path, statistics_unit, energy_unit=setting)
    assert any("energy_unit" in r.getMessage() for r in caplog.records if r.levelname == "WARNING") is warns


@pytest.mark.parametrize("statistics_unit, settings", [("kW", {}), (None, {"energy_unit": "kW"})])
def test_backfill_unknown_unit_writes_nothing(tmp_path, statistics_unit, settings):
    with pytest.raises(UnsupportedUnit, match="kW"):
        _import_from_database(tmp_path, statistics_unit, **settings)
    assert not (tmp_path / "energy_history.csv").exists()


def test_backfill_uses_cache_path(tmp_path, caplog):
    """The history goes where the main app reads it; the lock and the record of the units are next to it."""
    from energy_forecast import energy_history_backfill as module

    chosen = tmp_path / "chosen" / "history.csv"
    chosen.parent.mkdir()
    chosen.write_text("timestamp,gross_kwh\n2022-05-01 10:00:00,0.5\n")
    with (
        caplog.at_level("INFO"),
        patch.object(module.storage, "file_lock", wraps=module.storage.file_lock) as lock,
        patch.object(module.history_units, "before_import", wraps=module.history_units.before_import) as before,
    ):
        default = _import_from_database(tmp_path, "kWh", cache_path=str(chosen))
    assert not default.exists()
    assert pd.read_csv(chosen)["gross_kwh"].tolist() == [0.5]  # the made-up sums are above the hourly limit
    assert lock.call_args_list[0].args == (chosen,)
    assert before.call_args.args[:2] == (chosen, chosen.parent / "units.json")
    assert str(chosen) in caplog.text
