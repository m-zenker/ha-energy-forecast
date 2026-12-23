"""One-time conversion of stored histories to kWh and °C.

Older versions stored the values of a sensor in the unit of the sensor. ``units.json`` next to the histories
says that this was looked at: from then on every history is in kWh or °C, whatever a sensor reports.

    {"version": 1, "pending": ["solar_production.csv"], "since": "...", "retrain": true}

A file is *pending* while the unit of its sensor is not known. It is neither read nor written, because old and
new values would mix, but for a day at most: the sensor may be gone for good.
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
) -> list[str]:
    """Convert the histories that still need it; one line for each changed file.

    *unit_of* returns the unit of the sensor, "" if it has none, or None if that is not known yet.
    """
    existed = state_path.exists()
    try:
        saved = storage.read_json(state_path, {})
    except storage.StorageUnreadable as exc:
        _LOGGER.warning("Units of the stored histories not checked: %s", exc)
        return []
    old = saved.get("pending")
    first = old is None and (not existed or "converted" in saved)
    if not first and not isinstance(old, list):
        _LOGGER.warning("%s is damaged: the stored histories are taken to be in kWh and °C.", state_path.name)
        old, saved = [], {}

    storage.release_all()
    changed, waiting = [], []
    for history in histories:
        if not first and history.path.name not in old:
            continue
        try:
            with storage.file_lock(history.path):
                message = _settle_one(history, state_path, unit_of(history), timezone)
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
    for path in waiting:
        storage.hold(path, "the unit of its sensor is not known yet")
    state: dict[str, Any] = {"version": 1, "pending": [path.name for path in waiting]}
    if waiting:
        state["since"] = since.isoformat()
    if changed or saved.get("retrain") is True:
        state["retrain"] = True
    if state != saved:
        _save(state, state_path)
    return changed


def _settle_one(history: History, state_path: Path, unit: str | None, timezone: str) -> str | None:
    """Convert one file, whose lock is held; a line about it if it was changed."""
    path = history.path
    # Read here, under the lock: the import tool may have written the file a moment ago.
    if not path.exists() or path.name in (storage.read_json(state_path, {}).get("converted") or []):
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
        with storage.file_lock(state_path):
            storage.write_json(state, state_path)
    except (OSError, storage.StorageLocked) as exc:
        _LOGGER.warning("%s not saved: %s", state_path.name, exc)


def pending(state_path: Path) -> bool:
    """Whether a file still waits for the unit of its sensor."""
    try:
        return bool(storage.read_json(state_path, {}).get("pending"))
    except storage.StorageUnreadable:
        return False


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


def before_import(path: Path, state_path: Path, converts: bool) -> None:
    """Call with the lock of *path* held, before the import tool adds rows in kWh to it.

    A new file is noted as converted, because the app may not have started yet. An old file could still be in
    another unit: RuntimeError if the import *converts*, which shows that the meter does not report kWh.
    """
    saved = storage.read_json(state_path, {})
    if "pending" in saved:
        return
    if not path.exists():
        _save({"version": 1, "converted": [path.name]}, state_path)
    elif converts and path.name not in saved.get("converted", []):
        raise RuntimeError(f"{path.name} may be in another unit. Start energy_forecast once, then import again.")
