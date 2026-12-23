"""All ten history readers: damage, unreadable files, interrupted writes, and two writers."""

from __future__ import annotations

import errno
import os
import threading

import pandas as pd
import pytest
from energy_forecast import ha_data, storage

TZ = "Europe/Zurich"
OLD = ["2024-05-01 10:00:00", "2024-05-01 11:00:00"]

# reader, columns with one old row's values, history that a retrain cannot do without
READERS = {
    "energy": (ha_data.fetch_energy_history, {"gross_kwh": 0.5}, True),
    "energy recent": (ha_data.fetch_recent_energy, {"gross_kwh": 0.5}, False),
    "energy 15m": (ha_data.fetch_energy_history_15m, {"gross_kwh": 0.5}, False),
    "energy 15m recent": (ha_data.fetch_recent_energy_15m, {"gross_kwh": 0.5}, False),
    "sub-meter": (ha_data.fetch_sub_sensor_history, {"kwh": 0.5}, True),
    "sub-meter recent": (ha_data.fetch_recent_sub_sensor, {"kwh": 0.5}, False),
    "sensor": (ha_data.fetch_generic_sensor_history, {"value": 0.5}, True),
    "sensor recent": (ha_data.fetch_recent_generic_sensor, {"value": 0.5}, False),
    "climate": (ha_data.fetch_climate_history, {"current_temp": 20.5, "setpoint": 21.0}, True),
    "climate recent": (ha_data.fetch_recent_climate, {"current_temp": 20.5, "setpoint": 21.0}, False),
}
ALL = pytest.mark.parametrize("reader", READERS)


def _fresh(*args, **kwargs) -> pd.DataFrame:
    """Raw Home Assistant rows of the last six hours, for counters, sensors, and thermostats."""
    now = pd.Timestamp.now(tz=TZ).floor("1h")
    ts = pd.date_range(now - pd.Timedelta(hours=6), now, freq="15min")
    n = len(ts)
    return pd.DataFrame(
        {
            "timestamp": ts,
            "value": [100 + 0.1 * i for i in range(n)],
            "current_temperature": [20.0] * n,
            "temperature": [21.0] * n,
        }
    )


@pytest.fixture(autouse=True)
def _home_assistant(monkeypatch):
    storage.take_damage_reports()
    monkeypatch.setattr(ha_data, "_fetch_history", _fresh)
    yield
    storage.take_damage_reports()


def _write_old(path, reader) -> str:
    cols = READERS[reader][1]
    pd.DataFrame({"timestamp": OLD, **cols}).to_csv(path, index=False)
    return path.read_text()


def _run(reader, path):
    return READERS[reader][0](object(), "sensor.x", path, timezone=TZ)


def _times(path) -> set[str]:
    return set(pd.to_datetime(pd.read_csv(path)["timestamp"], format="mixed").astype(str))


def _copies(path) -> list:
    return [p for p in path.parent.iterdir() if ".damaged-" in p.name]


@ALL
def test_new_rows_are_added(tmp_path, reader):
    path = tmp_path / "h.csv"
    _write_old(path, reader)
    _run(reader, path)
    assert set(OLD) < _times(path)
    assert _copies(path) == []


@ALL
def test_damaged_line_keeps_old_rows(tmp_path, reader):
    path = tmp_path / "h.csv"
    path.write_text(_write_old(path, reader) + "2024-05-01 12:0\x00garbage\n")
    result = _run(reader, path)
    assert set(OLD) < _times(path)
    assert len(_copies(path)) == 1
    if result is not None:
        assert pd.Timestamp(OLD[0]) in set(result["timestamp"])


@ALL
def test_unreadable_file_is_not_overwritten(tmp_path, monkeypatch, reader):
    path = tmp_path / "h.csv"
    before = _write_old(path, reader)

    def denied(p):
        raise storage.StorageUnreadable("h.csv cannot be read: denied")

    monkeypatch.setattr(storage, "_read_bytes", denied)
    if READERS[reader][2]:
        with pytest.raises(storage.StorageUnreadable):
            _run(reader, path)
    else:
        result = _run(reader, path)
        if reader != "energy 15m recent":
            assert len(result) >= 5
    assert path.read_text() == before


@ALL
def test_interrupted_write_keeps_old_file(tmp_path, monkeypatch, caplog, reader):
    path = tmp_path / "h.csv"
    before = _write_old(path, reader)

    def disk_full(fd):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "fsync", disk_full)
    _run(reader, path)
    assert path.read_text() == before
    assert "No space left" in caplog.text


@ALL
def test_lock_is_free_during_request(tmp_path, monkeypatch, reader):
    path = tmp_path / "h.csv"
    _write_old(path, reader)
    free = []

    def request(*args, **kwargs):
        with storage.file_lock(path, timeout_s=0.01):
            free.append(True)
        return _fresh()

    monkeypatch.setattr(ha_data, "_fetch_history", request)
    _run(reader, path)
    assert free


@ALL
def test_locked_file_is_not_written(tmp_path, monkeypatch, caplog, reader):
    path = tmp_path / "h.csv"
    before = _write_old(path, reader)
    monkeypatch.setattr(storage, "LOCK_TIMEOUT_S", 0.05)
    held, done = threading.Event(), threading.Event()

    def hold():
        with storage.file_lock(path):
            held.set()
            done.wait(10)

    t = threading.Thread(target=hold)
    t.start()
    held.wait(5)
    try:
        result = _run(reader, path)
    finally:
        done.set()
        t.join()
    assert path.read_text() == before
    assert "locked" in caplog.text
    if result is not None:
        assert pd.Timestamp(OLD[0]) in set(result["timestamp"])


@pytest.mark.parametrize("cut", ["2024-05-01 1", "2024-05-01 12:00:00,", "2024-05-01 12:00:00,1"])
@pytest.mark.parametrize("reader", ["energy recent", "energy 15m recent"])
def test_append_after_cut_off_line(tmp_path, reader, cut):
    path = tmp_path / "h.csv"
    path.write_text(_write_old(path, reader) + cut)
    _run(reader, path)
    assert len(pd.read_csv(path)) == len(_times(path)) > 6
    assert set(OLD) < _times(path)
    assert "2024-05-01 12:00:00" not in _times(path)


@ALL
def test_second_update_after_damage_makes_no_new_copy(tmp_path, reader):
    path = tmp_path / "h.csv"
    path.write_text(_write_old(path, reader) + "garbage\n")
    _run(reader, path)
    _run(reader, path)
    assert len(_copies(path)) == 1
    assert len(storage.take_damage_reports()) == 1


def test_recent_energy_returns_only_the_tail(tmp_path):
    path = tmp_path / "h.csv"
    ts = pd.date_range("2024-01-01", periods=1000, freq="1h")
    pd.DataFrame({"timestamp": ts, "gross_kwh": 0.5}).to_csv(path, index=False)
    result = _run("energy recent", path)
    assert len(result) <= ha_data._FETCH_RECENT_TAIL_ROWS + 6
    assert len(pd.read_csv(path)) == 1000 + len(result) - ha_data._FETCH_RECENT_TAIL_ROWS


def test_unreadable_history_cancels_retrain(tmp_path):
    from unittest.mock import MagicMock

    from energy_forecast.energy_forecast import EnergyForecast

    app = MagicMock()
    app._cache_path, app._timezone, app._unit_multiplier = tmp_path / "energy_history.csv", TZ, 1.0
    app._cache_path.mkdir()  # reading a folder is an OSError, whatever the user's rights
    with pytest.raises(storage.StorageUnreadable):
        EnergyForecast._retrain(app)
    app._ml_model.train.assert_not_called()


@ALL
def test_nothing_readable_is_not_replaced_by_recent_data(tmp_path, reader):
    path = tmp_path / "h.csv"
    path.write_bytes(b"\0" * 5000)
    if READERS[reader][2]:
        with pytest.raises(storage.StorageUnreadable):
            _run(reader, path)
    else:
        _run(reader, path)
    assert path.read_bytes() == b"\0" * 5000
