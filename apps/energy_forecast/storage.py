"""File rules for everything the app keeps: history, accuracy, schedules, and models.

- A write replaces a file completely or not at all.
- A damaged file is copied before it is changed; its good rows are kept.
- A file that cannot be read, or in which nothing can be read, is never written.
"""

from __future__ import annotations

import contextlib
import copy
import csv
import errno
import glob
import hashlib
import io
import json
import logging
import os
import pickle
import re
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

if TYPE_CHECKING:
    import pandas as pd

_LOGGER = logging.getLogger(__name__)

_MAX_DAMAGED_COPIES = 3
_LEFTOVER_AGE_S = 3600
LOCK_TIMEOUT_S = 30.0
_FSYNC_UNSUPPORTED = {errno.EINVAL, errno.ENOTSUP, errno.ENOSYS}
# Strict: the start of a cut-off time followed by the next line can look like a time with an offset.
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?: ?(?:Z|[+-]\d{2}:?\d{2}))?)?")
_OFFSET_RE = re.compile(r"\d{2}:\d{2}.*(?:Z|[+-]\d{2}:?\d{2})$")

_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()
_reports: list[str] = []
_reported_lost: set[str] = set()  # files of which nothing can be read; reported once per start
_reports_guard = threading.Lock()
_held: dict[str, str] = {}  # files that must not be used now, and why


class StorageUnreadable(Exception):
    """The file exists but cannot be read or secured: do not write it in this cycle."""


class StorageLocked(Exception):
    """Another thread kept the file locked for too long: do not write it in this cycle."""


# ── Writing ──────────────────────────────────────────────────────────────────


def atomic_write(path: Path, write: Callable[[BinaryIO], Any]) -> None:
    """Replace *path* with what *write* puts into the file object; on any error the old file stays."""
    path = Path(os.path.realpath(path))
    try:
        mode = path.stat().st_mode & 0o777
    except FileNotFoundError:
        mode = 0o644
    _remove_leftovers(path)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "wb") as fh:
            write(fh)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError as exc:
                if exc.errno not in _FSYNC_UNSUPPORTED:
                    raise
        with contextlib.suppress(PermissionError):  # network shares without modes
            os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise


def _remove_leftovers(path: Path) -> None:
    """Delete temporary files that a crash left behind for *path*."""
    for old in path.parent.glob(f".{glob.escape(path.name)}.*.tmp"):
        with contextlib.suppress(OSError):
            if time.time() - old.stat().st_mtime > _LEFTOVER_AGE_S:
                old.unlink()


def write_csv(df: pd.DataFrame, path: Path) -> None:
    data = df.to_csv(index=False).encode()
    atomic_write(path, lambda fh: fh.write(data))


def write_json(data: Any, path: Path, indent: int | None = None) -> None:
    text = json.dumps(data, indent=indent, default=str).encode()
    atomic_write(path, lambda fh: fh.write(text))


def write_pickle(obj: Any, path: Path) -> str:
    """Write *obj* and return the SHA-256 of the file."""
    data = pickle.dumps(obj)
    atomic_write(path, lambda fh: fh.write(data))
    return hashlib.sha256(data).hexdigest()


# ── Reading ──────────────────────────────────────────────────────────────────


def hold(path: Path, reason: str) -> None:
    """Let read_history_csv() fail for *path*, so that the file is not written either."""
    _held[os.path.realpath(path)] = reason


def release_all() -> None:
    _held.clear()


def _read_bytes(path: Path) -> bytes:
    """Content of *path*; empty if it does not exist."""
    try:
        with open(path, "rb") as fh:
            return fh.read()
    except FileNotFoundError:
        return b""
    except OSError as exc:
        raise StorageUnreadable(f"{Path(path).name} cannot be read: {exc}") from exc


def read_history_csv(
    path: Path,
    value_cols: Sequence[str],
    text_cols: Sequence[str] = (),
    timezone: str = "Europe/Zurich",
    optional_cols: Sequence[str] = (),
) -> pd.DataFrame:
    """Read a history file with a ``timestamp`` column; times are returned as naive local time.

    Lines that cannot be right are dropped: the damaged file is copied and replaced by its
    good rows. A last line without a line end is always dropped, because a cut-off number
    looks like a good one. *optional_cols* are numbers that older files do not have.

    Raises StorageUnreadable if the file cannot be read or secured, and also if it has content but no
    usable row: replacing it would make the next training see only the last 30 days.
    """
    import pandas as pd

    if reason := _held.get(os.path.realpath(path)):
        raise StorageUnreadable(f"{Path(path).name} is not used: {reason}")
    raw = _read_bytes(path)
    df = pd.DataFrame(columns=["timestamp", *value_cols])
    if not raw and not os.path.exists(path):
        return df
    required = ["timestamp", *value_cols]
    lines, damaged = _good_lines(raw, required, [*required, *optional_cols, *text_cols])
    if lines:
        df, bad_rows = _parse_rows(lines, [*value_cols, *optional_cols], text_cols, timezone)
        damaged = damaged or bad_rows
    if damaged and df.empty:
        _report_lost(path, raw)
        raise StorageUnreadable(f"nothing in {Path(path).name} can be read: restore it from a backup or delete it")
    if damaged:
        try:
            keep_damaged_copy(path)
            write_csv(df, path)
        except OSError as exc:
            raise StorageUnreadable(f"{Path(path).name} is damaged and cannot be repaired: {exc}") from exc
    return df


def _good_lines(raw: bytes, required: Sequence[str], columns: Sequence[str]) -> tuple[list[str], bool]:
    """Return the lines with the right number of fields, header first, and whether others were dropped.

    A header without all *required* columns is damaged: the lines below it are read as *columns*, the
    order in which the app writes them. No lines at all means that nothing can be read.
    """
    parts = raw.removeprefix(b"\xef\xbb\xbf").split(b"\n")
    damaged = parts.pop() != b""  # what follows the last line end was cut off
    rows: list[tuple[str, list[str]]] = []  # a line that cannot be split has no fields
    for part in parts:
        part = part.rstrip(b"\r")
        if not part:
            continue
        try:
            line = part.decode()
            fields = next(csv.reader([line], strict=True)) if '"' in line else line.split(",")
        except (UnicodeDecodeError, csv.Error):
            line, fields = "", []
        rows.append((line, [] if "\0" in line else fields))
    if not rows:
        return [], True
    if set(required) <= set(rows[0][1]):
        width = len(rows[0][1])
    else:
        damaged = True
        widths = Counter(len(fields) for _, fields in rows[1:] if fields)
        width = widths.most_common(1)[0][0] if widths else 0
        if not len(required) <= width <= len(columns):
            return [], True
        rows[0] = ",".join(columns[:width]), list(columns[:width])
    good = [line for line, fields in rows if len(fields) == width]
    return good, damaged or len(good) < len(rows)


def _parse_rows(
    lines: list[str], value_cols: Sequence[str], text_cols: Sequence[str], timezone: str
) -> tuple[pd.DataFrame, bool]:
    """Return the rows with a readable time and numeric values, and whether others were dropped."""
    import pandas as pd

    dtype = dict.fromkeys(["timestamp", *text_cols], "str")
    df = pd.read_csv(io.StringIO("\n".join(lines) + "\n"), dtype=dtype)
    df["timestamp"] = _parse_times(df["timestamp"], timezone)
    good = df["timestamp"].notna()
    for col in value_cols:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            numbers = pd.to_numeric(df[col], errors="coerce")
            good &= numbers.notna() | df[col].isna()
            df[col] = numbers
    if good.all():
        return df, False
    return df[good].reset_index(drop=True), True


def _parse_times(text: pd.Series, timezone: str) -> pd.Series:
    """Parse times row by row; NaT where that fails. Times with an offset are converted to local time."""
    import pandas as pd

    text = text.fillna("").str.strip()
    text = text.where(text.str.fullmatch(_DATE_RE), None)
    has_offset = text.str.contains(_OFFSET_RE, na=False)
    times = pd.to_datetime(text.where(~has_offset, None), format="mixed", errors="coerce")
    if has_offset.any():
        aware = pd.to_datetime(text[has_offset], format="mixed", errors="coerce", utc=True)
        times[has_offset] = aware.dt.tz_convert(timezone).dt.tz_localize(None)
    return times


def read_json(path: Path, default: Any) -> Any:
    """Read a JSON file; a copy of *default* if it is missing, empty, damaged, or of another type."""
    raw = _read_bytes(path)
    if not raw:
        return copy.deepcopy(default)
    try:
        data = json.loads(raw)
        if default is None or isinstance(data, type(default)):
            return data
    except ValueError:  # includes JSONDecodeError and UnicodeDecodeError
        pass
    try:
        keep_damaged_copy(path)
    except OSError as exc:
        raise StorageUnreadable(f"{Path(path).name} is damaged and cannot be copied: {exc}") from exc
    return copy.deepcopy(default)


# ── Damaged files ────────────────────────────────────────────────────────────


def _report_lost(path: Path, raw: bytes) -> None:
    """Keep a copy of a file in which nothing can be read, and report it once per start."""
    key = os.path.realpath(path)
    if key in _reported_lost:
        return
    if raw:
        try:
            keep_damaged_copy(path, report=False)
        except OSError as exc:  # the file itself stays as it is
            _LOGGER.warning("No copy of %s could be kept: %s", Path(path).name, exc)
    with _reports_guard:
        _reported_lost.add(key)
        _reports.append(f"{Path(path).name}: nothing in it can be read. Training waits: restore it or delete it")


def keep_damaged_copy(path: Path, report: bool = True) -> Path:
    """Copy *path* to ``<name>.damaged-<time>`` and report it; reuse the newest copy if it is the same."""
    path = Path(path)
    with open(path, "rb") as fh:
        data = fh.read()
    copies = sorted(path.parent.glob(f"{glob.escape(path.name)}.damaged-*"))
    if copies and copies[-1].read_bytes() == data:
        return copies[-1]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    target, n = path.with_name(f"{path.name}.damaged-{stamp}"), 1
    while target.exists():
        n += 1
        target = path.with_name(f"{path.name}.damaged-{stamp}-{n}")
    atomic_write(target, lambda fh: fh.write(data))
    for old in [*copies, target][:-_MAX_DAMAGED_COPIES]:
        with contextlib.suppress(OSError):
            old.unlink()
    _LOGGER.warning("%s is damaged — what can be read is kept, a copy is in %s.", path.name, target.name)
    if report:
        with _reports_guard:
            _reports.append(f"{path.name} (copy: {target.name})")
    return target


def take_damage_reports() -> list[str]:
    """Return the damaged files found since the last call."""
    with _reports_guard:
        taken = list(_reports)
        _reports.clear()
    return taken


# ── Locks ────────────────────────────────────────────────────────────────────


@contextlib.contextmanager
def file_lock(path: Path, timeout_s: float | None = None) -> Iterator[None]:
    """Hold the lock of *path* while it is read, merged, and replaced. Never nest two of them.

    All writers are threads of one process, so no lock file is needed.
    """
    with _locks_guard:
        lock = _locks.setdefault(os.path.realpath(path), threading.Lock())
    if not lock.acquire(timeout=LOCK_TIMEOUT_S if timeout_s is None else timeout_s):
        raise StorageLocked(f"{Path(path).name} is locked by another thread")
    try:
        yield
    finally:
        lock.release()
