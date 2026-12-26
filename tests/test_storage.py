"""Tests for storage.py: no history or model file is lost through damage or an interrupted write."""

from __future__ import annotations

import builtins
import errno
import hashlib
import json
import os
import pickle
import threading
import time

import pandas as pd
import pytest
from energy_forecast import storage

GOOD = "timestamp,kwh\n2026-01-01 00:00:00,0.5\n2026-01-01 01:00:00,1.25\n"


@pytest.fixture(autouse=True)
def _no_old_reports():
    storage.take_damage_reports()
    yield
    storage.take_damage_reports()


def _file(tmp_path, content: str | bytes, name="history.csv"):
    path = tmp_path / name
    path.write_bytes(content if isinstance(content, bytes) else content.encode())
    return path


def _copies(path):
    return sorted(p for p in path.parent.iterdir() if ".damaged-" in p.name)


def _read(path, **kwargs):
    return storage.read_history_csv(path, ["kwh"], **kwargs)


# ── atomic_write ─────────────────────────────────────────────────────────────


def test_write_replaces_content_and_keeps_mode(tmp_path):
    path = _file(tmp_path, "old")
    path.chmod(0o600)
    storage.atomic_write(path, lambda fh: fh.write(b"new"))
    assert path.read_bytes() == b"new"
    assert path.stat().st_mode & 0o777 == 0o600


def test_new_file_is_readable_for_others(tmp_path):
    storage.atomic_write(tmp_path / "new", lambda fh: fh.write(b"x"))
    assert (tmp_path / "new").stat().st_mode & 0o777 == 0o644


def test_failed_write_keeps_old_file_and_leaves_nothing_behind(tmp_path):
    path = _file(tmp_path, "old")

    def disk_full(fh):
        fh.write(b"half")
        raise OSError(errno.ENOSPC, "No space left on device")

    with pytest.raises(OSError):
        storage.atomic_write(path, disk_full)
    assert path.read_text() == "old"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("code", [errno.EINVAL, errno.ENOTSUP, errno.ENOSYS])
def test_share_without_fsync_is_accepted(tmp_path, monkeypatch, code):
    def unsupported(fd):
        raise OSError(code, "no fsync")

    monkeypatch.setattr(os, "fsync", unsupported)
    storage.atomic_write(tmp_path / "f", lambda fh: fh.write(b"new"))
    assert (tmp_path / "f").read_bytes() == b"new"


def test_fsync_error_keeps_old_file(tmp_path, monkeypatch):
    path = _file(tmp_path, "old")

    def broken(fd):
        raise OSError(errno.EIO, "I/O error")

    monkeypatch.setattr(os, "fsync", broken)
    with pytest.raises(OSError):
        storage.atomic_write(path, lambda fh: fh.write(b"new"))
    assert path.read_text() == "old"
    assert list(tmp_path.iterdir()) == [path]


def test_only_old_leftovers_of_the_same_file_are_removed(tmp_path):
    def leftover(name, age_s):
        p = _file(tmp_path, "x", name)
        os.utime(p, (time.time() - age_s,) * 2)
        return p

    old = leftover(".f.dead.tmp", 7200)
    recent = leftover(".f.alive.tmp", 60)
    other = leftover(".g.dead.tmp", 7200)
    storage.atomic_write(tmp_path / "f", lambda fh: fh.write(b"new"))
    assert not old.exists()
    assert recent.exists()
    assert other.exists()


def test_writers(tmp_path):
    df = pd.DataFrame({"timestamp": pd.to_datetime(["2026-01-01 00:00", "2026-01-01 01:00"]), "kwh": [0.5, 1.25]})
    storage.write_csv(df, tmp_path / "h.csv")
    assert (tmp_path / "h.csv").read_text() == df.to_csv(index=False)
    storage.write_json({"a": pd.Timestamp("2026-01-01")}, tmp_path / "j.json")
    assert json.loads((tmp_path / "j.json").read_text()) == {"a": "2026-01-01 00:00:00"}
    digest = storage.write_pickle({"a": 1}, tmp_path / "p.pkl")
    raw = (tmp_path / "p.pkl").read_bytes()
    assert pickle.loads(raw) == {"a": 1}
    assert digest == hashlib.sha256(raw).hexdigest()


# ── read_history_csv ─────────────────────────────────────────────────────────


def test_good_file_is_read_like_pandas(tmp_path):
    path = _file(tmp_path, GOOD)
    expected = pd.read_csv(path)
    expected["timestamp"] = pd.to_datetime(expected["timestamp"])
    pd.testing.assert_frame_equal(_read(path), expected)
    assert _copies(path) == []
    assert path.read_text() == GOOD


@pytest.mark.parametrize("content", [None, "timestamp,kwh\n"])
def test_missing_file_or_only_a_header(tmp_path, content):
    path = tmp_path / "history.csv"
    if content is not None:
        path.write_text(content)
    df = storage.read_history_csv(path, ["kwh"], ["program"])
    assert df.empty
    assert list(df.columns) == ["timestamp", "kwh"]
    assert _copies(path) == []


_DAMAGE = {
    "cut in the time": b"2026-01-01 0",
    "cut after the comma": b"2026-01-01 02:00:00,",
    "cut in the number": b"2026-01-01 02:00:00,1",
    "too few fields": b"2026-01-01 02:00:00\n",
    "too many fields": b"2026-01-01 02:00:00,1,2\n",
    "unreadable time": b"2026-01-01 1x:00:00,1\n",
    "impossible date": b"2026-02-30 01:00:00,1\n",
    "empty time": b",1\n",
    "only a year": b"2026,1\n",
    "text as a number": b"2026-01-01 02:00:00,abc\n",
    "cut in the time and joined": b"2026-01-01 2026-01-01 03:00:00,0.5\n",
    "cut in the hour and joined": b"2026-01-01 02026-01-01 03:00:00,0.5\n",
    "cut offset": b"2026-01-01 02:00:00 +01,0.5\n",
    "two lines joined": b"2026-01-01 02:00:00,12026-01-01 03:00:00,0.5\n",
    "zero bytes": b"2026-01-01 02:00:00,\x00\x00\n",
    "invalid utf-8": b"2026-01-01 02:00:00,\xff\xfe\n",
}


@pytest.mark.parametrize("bad", _DAMAGE.values(), ids=_DAMAGE.keys())
def test_damaged_line_is_dropped_and_the_file_repaired(tmp_path, bad):
    damaged = GOOD.encode() + bad
    path = _file(tmp_path, damaged)
    df = _read(path)
    assert df["kwh"].tolist() == [0.5, 1.25]
    assert [p.read_bytes() for p in _copies(path)] == [damaged]
    assert path.read_text() == GOOD
    assert len(storage.take_damage_reports()) == 1
    assert _read(path)["kwh"].tolist() == [0.5, 1.25]
    assert len(_copies(path)) == 1


def test_damaged_line_in_the_middle_keeps_what_follows(tmp_path):
    path = _file(tmp_path, GOOD + "garbage\n2026-01-01 03:00:00,3\n")
    assert _read(path)["kwh"].tolist() == [0.5, 1.25, 3.0]


@pytest.mark.parametrize(
    "content",
    [b"", b"\x00\x00\x00\x00", b"\xff\xfe\n1,2\n", b"timestamp,kwh\n01.01.2026 10:00,1\n", b"timestamp\n2026-01-01\n"],
    ids=["empty", "zero bytes", "garbage", "other time format", "no values"],
)
def test_nothing_readable_is_never_replaced(tmp_path, content):
    """Otherwise the next retrain would swap a model of a year for one of the last 30 days."""
    path = _file(tmp_path, content)
    for _ in range(2):
        with pytest.raises(storage.StorageUnreadable, match="restore .* or delete it"):
            _read(path)
    assert path.read_bytes() == content
    assert [p.read_bytes() for p in _copies(path)] == ([content] if content else [])
    (report,) = storage.take_damage_reports()
    assert "history.csv" in report and "restore it" in report


@pytest.mark.parametrize(
    "header",
    [b"timextamp,kwh", b"timestamp,kwx", b"\x00" * 40 + b"00:00,1", b"\xff,kwh"],
    ids=["time", "value", "nul", "utf"],
)
def test_rows_below_a_damaged_header_are_kept(tmp_path, header):
    damaged = header + b"\n" + GOOD.split("\n", 1)[1].encode()
    path = _file(tmp_path, damaged)
    assert _read(path)["kwh"].tolist() == [0.5, 1.25]
    assert path.read_text() == GOOD
    assert [p.read_bytes() for p in _copies(path)] == [damaged]


@pytest.mark.parametrize("last, column", [("eco", "program"), (None, None)])
def test_damaged_header_with_optional_columns(tmp_path, last, column):
    end = "" if last is None else f",{last}"
    path = _file(tmp_path, f"\0\0\n2026-01-01 00:00:00,1{end}\n2026-01-01 01:00:00,2{end}\n")
    df = storage.read_history_csv(path, ["kwh"], ["program"])
    assert df["kwh"].tolist() == [1, 2]
    assert ("program" in df.columns) == (column is not None)


def test_missing_optional_column_is_no_damage(tmp_path):
    path = _file(tmp_path, GOOD)
    assert len(storage.read_history_csv(path, ["kwh"], optional_cols=["power"])) == 2
    assert _copies(path) == []


def test_every_cut_and_joined_line_is_dropped(tmp_path):
    """An older version could cut a line anywhere and append the next one to it."""
    line, following = "2025-06-01 07:00:00+02:00,0.75", "2025-06-01 08:00:00,0.5"
    for cut in range(1, len(line)):
        path = _file(tmp_path, f"{GOOD}{line[:cut]}{following}\n{following}\n", f"cut{cut}.csv")
        times = _read(path)["timestamp"].tolist()
        assert times[:2] == list(pd.date_range("2026-01-01", periods=2, freq="1h")), cut
        assert times[2:] == [pd.Timestamp("2025-06-01 08:00")], cut


def test_unusual_but_valid_content(tmp_path, caplog):
    content = (
        "timestamp,kwh,program,extra\n"
        "2026-01-01,0.5,,7\n"
        '2026-01-01 01:00:00,,"eco, short",\n'
        "\n"
        "2026-01-01 02:00:00,1,cottons,8\n"
    )
    path = _file(tmp_path, content)
    df = storage.read_history_csv(path, ["kwh"], ["program"], optional_cols=["not_there"])
    assert df["timestamp"].tolist() == list(pd.date_range("2026-01-01", periods=3, freq="1h"))
    assert df["kwh"].isna().tolist() == [False, True, False]
    assert df["program"].tolist()[1:] == ["eco, short", "cottons"]
    assert df["extra"].tolist()[0] == 7
    assert "not_there" not in df.columns
    assert _copies(path) == []
    assert not caplog.records


def test_all_values_empty(tmp_path):
    path = _file(tmp_path, "timestamp,kwh\n2026-01-01 00:00:00,\n")
    assert _read(path)["kwh"].isna().all()
    assert _copies(path) == []


def test_byte_order_mark_and_windows_line_ends(tmp_path):
    path = _file(tmp_path, b"\xef\xbb\xbf" + GOOD.replace("\n", "\r\n").encode())
    assert _read(path)["kwh"].tolist() == [0.5, 1.25]
    assert _copies(path) == []


def test_mixed_offsets_become_naive_local_time(tmp_path):
    path = _file(
        tmp_path,
        "timestamp,kwh\n2026-01-01 00:00:00+01:00,1\n2026-07-01 00:00:00+02:00,2\n"
        "2026-07-01T00:00:00Z,3\n2026-07-01 03:00:00,4\n",
    )
    expected = ["2026-01-01 00:00", "2026-07-01 00:00", "2026-07-01 02:00", "2026-07-01 03:00"]
    assert _read(path, timezone="Europe/Zurich")["timestamp"].tolist() == [pd.Timestamp(t) for t in expected]
    assert _copies(path) == []


def test_read_error_raises_and_changes_nothing(tmp_path, monkeypatch):
    path = _file(tmp_path, GOOD)
    real = builtins.open

    def denied(file, *args, **kwargs):
        if os.fspath(file) == os.fspath(path):
            raise PermissionError(errno.EACCES, "denied")
        return real(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", denied)
    with pytest.raises(storage.StorageUnreadable):
        _read(path)
    monkeypatch.undo()
    assert path.read_text() == GOOD
    assert _copies(path) == []


def test_damage_without_room_for_a_copy_raises_and_changes_nothing(tmp_path, monkeypatch):
    damaged = GOOD + "garbage\n"
    path = _file(tmp_path, damaged)

    def disk_full(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(storage, "atomic_write", disk_full)
    with pytest.raises(storage.StorageUnreadable):
        _read(path)
    assert path.read_text() == damaged
    assert storage.take_damage_reports() == []


# ── read_json ────────────────────────────────────────────────────────────────


def test_read_json(tmp_path):
    default = {"a": []}
    missing = storage.read_json(tmp_path / "missing.json", default)
    assert missing == default
    missing["a"].append(1)
    assert default == {"a": []}
    assert storage.read_json(_file(tmp_path, "", "empty.json"), default) == default
    assert storage.read_json(_file(tmp_path, '{"b": 1}', "good.json"), default) == {"b": 1}
    assert [p for p in tmp_path.iterdir() if ".damaged-" in p.name] == []


@pytest.mark.parametrize("content", [b'{"b": 1', b"\xff\xfe", b"\x00\x00", b"[1, 2]"])
def test_damaged_json_gives_the_default_and_a_copy(tmp_path, content):
    path = _file(tmp_path, content, "state.json")
    assert storage.read_json(path, {}) == {}
    assert storage.read_json(path, {}) == {}
    assert [p.read_bytes() for p in _copies(path)] == [content]
    assert len(storage.take_damage_reports()) == 1


def test_unreadable_json_raises(tmp_path):
    (tmp_path / "state.json").mkdir()
    with pytest.raises(storage.StorageUnreadable):
        storage.read_json(tmp_path / "state.json", {})


# ── copies and reports ───────────────────────────────────────────────────────


def test_at_most_three_copies_and_none_twice(tmp_path):
    path = _file(tmp_path, "0")
    for content in ("1", "2", "3", "4"):
        path.write_text(content)
        first = storage.keep_damaged_copy(path)
        assert storage.keep_damaged_copy(path) == first
    assert sorted(p.read_text() for p in _copies(path)) == ["2", "3", "4"]


def test_reports_name_file_and_copy_once(tmp_path):
    path = _file(tmp_path, GOOD + "garbage\n")
    _read(path)
    (report,) = storage.take_damage_reports()
    assert path.name in report
    assert _copies(path)[0].name in report
    assert storage.take_damage_reports() == []


# ── file_lock ────────────────────────────────────────────────────────────────


def test_second_writer_waits_for_the_lock(tmp_path):
    path, order = tmp_path / "f", []
    entered = threading.Event()

    def first():
        with storage.file_lock(path):
            entered.set()
            time.sleep(0.1)
            order.append("first")

    t = threading.Thread(target=first)
    t.start()
    entered.wait(5)
    with storage.file_lock(tmp_path / "sub" / ".." / "f"):
        order.append("second")
    t.join()
    assert order == ["first", "second"]


def test_lock_timeout_and_release_after_an_error(tmp_path):
    path = tmp_path / "f"
    with pytest.raises(RuntimeError), storage.file_lock(path):
        raise RuntimeError
    with storage.file_lock(path):
        result = []

        def other():
            try:
                with storage.file_lock(path, timeout_s=0.05):
                    result.append("entered")
            except storage.StorageLocked:
                result.append("timeout")

        t = threading.Thread(target=other)
        t.start()
        t.join()
    assert result == ["timeout"]
