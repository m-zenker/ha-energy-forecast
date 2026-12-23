"""One-time conversion of stored histories to kWh and °C.

Older versions stored the values of a sensor in the unit of the sensor. ``units.json`` next to the histories
says that this was looked at: from then on every history is in kWh or °C, whatever a sensor reports.

    {"version": 1, "pending": ["solar_production.csv"], "since": "...", "retrain": true}

A file is *pending* while the unit of its sensor is not known. It is used as it is, but not written, because old
and new values would mix. That ends after a day: the unit may never become known.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from . import storage, units

_LOGGER = logging.getLogger("energy_forecast")

MAX_PENDING = timedelta(days=1)
# Values of 50 and more were dropped when they were stored. In Wh that is nearly everything.
_MIN_USABLE_FACTOR = 0.1


@dataclass(frozen=True)
class History:
    path: Path
    entity_id: str
    quantity: Literal["energy", "temperature"]
    columns: tuple[str, ...]
    limit: float | None = None  # kWh per row
    optional_cols: tuple[str, ...] = ()
    text_cols: tuple[str, ...] = ()


def settle(
    histories: Sequence[History],
    state_path: Path,
    unit_of: Callable[[History], str | None],
    timezone: str,
    now: datetime,
) -> tuple[list[str], bool]:
    """Convert the histories that still need it. Returns a line for each changed file, and whether any must wait.

    *unit_of* returns the unit of the sensor, "" if it has none, or None if that is not known yet.
    """
    existed = state_path.exists()
    try:
        saved = storage.read_json(state_path, {})
    except storage.StorageUnreadable as exc:
        _LOGGER.warning("Units of the stored histories not checked: %s", exc)
        return [], False
    old = saved.get("pending")
    first = old is None and (not existed or "retrain" in saved)  # only "retrain": it was interrupted
    if not first and not isinstance(old, list):
        _LOGGER.warning("%s is damaged: the stored histories are taken to be in kWh and °C.", state_path.name)
        old, saved = [], {}

    def before_change() -> None:
        """If the app stops in the middle, the next start must know that a new model is needed."""
        if saved.get("retrain") is not True:
            saved["retrain"] = True
            _save(saved, state_path)

    changed, waiting = [], []
    for history in histories:
        if not first and history.path.name not in old:
            continue
        try:
            with storage.file_lock(history.path):
                message = _settle_one(history, unit_of(history), timezone, before_change)
        except (OSError, units.UnsupportedUnit, storage.StorageUnreadable, storage.StorageLocked) as exc:
            _LOGGER.warning("%s not converted yet: %s", history.path.name, exc)
            waiting.append(history.path)
            continue
        if message:
            _LOGGER.warning("Stored history: %s", message)
            changed.append(message)

    since = _time(saved.get("since")) or now
    if waiting and now - since >= MAX_PENDING:
        names = ", ".join(path.name for path in waiting)
        _LOGGER.warning("No usable unit for %s within a day: taken to be in kWh and °C.", names)
        waiting = []
    storage.hold_only(waiting)
    state: dict[str, Any] = {"version": 1, "pending": [path.name for path in waiting]}
    if waiting:
        state["since"] = since.isoformat()
    if saved.get("retrain") is True:
        state["retrain"] = True
    if state != saved:
        _save(state, state_path)
    return changed, bool(waiting)


def _settle_one(history: History, unit: str | None, timezone: str, before_change: Callable[[], None]) -> str | None:
    """Convert one file, whose lock is held; a line about it if it was changed."""
    path = history.path
    # Looked at here, under the lock: the import tool may have written the file a moment ago.
    if not path.exists() or _import_marker(path).exists():
        return None
    if unit is None:
        raise units.UnsupportedUnit(f"the unit of {history.entity_id} is not known yet")
    factor = units.energy_factor(unit) if history.quantity == "energy" else None
    if factor == 1.0 or (factor is None and units.to_celsius(1.0, unit) == 1.0):
        return None
    copy = path.with_name(f"{path.name}.before-units")
    copied = copy.exists()
    if copied and copy.read_bytes() != path.read_bytes():
        return None  # done at an earlier start whose units.json was not saved
    before_change()
    if factor is not None and factor < _MIN_USABLE_FACTOR:
        os.replace(path, copy)
        return f"{path.name} was in {unit} and incomplete; it starts again (old file: {copy.name})"
    df = storage.read_history_csv(path, history.columns, history.text_cols, timezone, history.optional_cols)
    if not copied:
        data = path.read_bytes()
        storage.atomic_write(copy, lambda fh: fh.write(data))
    for column in history.columns:
        df[column] = units.to_celsius(df[column], unit) if factor is None else df[column] * factor
        if history.limit is not None:
            df = df[~(df[column] >= history.limit)]
    storage.write_csv(df, path)
    return f"{path.name} was converted from {unit} (old file: {copy.name})"


def _time(text: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(text)
    except (TypeError, ValueError):
        return None


def _save(state: dict, state_path: Path) -> None:
    try:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        storage.write_json(state, state_path)  # no lock: only the main app writes it, in one thread
    except OSError as exc:
        _LOGGER.warning("%s not saved: %s", state_path.name, exc)


def retrain_needed(state_path: Path) -> bool:
    """Whether a file was converted and no model was trained since."""
    try:
        return storage.read_json(state_path, {}).get("retrain") is True
    except storage.StorageUnreadable:
        return False


def retrain_done(state_path: Path) -> None:
    try:
        saved = storage.read_json(state_path, {})
    except storage.StorageUnreadable:
        return
    if saved.pop("retrain", None):
        _save(saved, state_path)


def _import_marker(path: Path) -> Path:
    return path.with_name(f"{path.name}.in-kwh")


def before_import(path: Path, state_path: Path, converts: bool) -> None:
    """Call with the lock of *path* held, before the import tool adds rows in kWh to it.

    A new file is marked, because the app may not have looked at the units yet. An old file could still be in
    another unit: RuntimeError if the import *converts*, which shows that the meter does not report kWh.
    """
    pending = storage.read_json(state_path, {}).get("pending")
    if isinstance(pending, list) and path.name not in pending:
        return
    if not path.exists():
        storage.atomic_write(_import_marker(path), lambda fh: None)
    elif converts and not _import_marker(path).exists():
        raise RuntimeError(f"{path.name} may be in another unit. Let energy_forecast run first, then import again.")
