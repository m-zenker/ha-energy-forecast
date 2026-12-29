"""How values from apps.yaml are read when they can be written in more than one way."""

from __future__ import annotations

import logging
from typing import Any

_LOGGER = logging.getLogger(__name__)


def as_list(value: Any) -> list:
    """A list setting: one value or one mapping counts as one entry, a text is split at commas, blanks are left out."""
    if value is None:
        return []
    if isinstance(value, str):
        value = [part.strip() for part in value.split(",")]
    elif not isinstance(value, list | tuple | set):
        value = [value]
    return [item for item in value if item is not None and item != ""]


def as_bool(args: dict, name: str, default: bool) -> bool:
    """The setting *name*: true or false, *default* when missing or without a value. Anything else stops the start."""
    value = args.get(name)
    if value is None:
        return default
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false, got {value!r}")
    return value


def entity_ids(args: dict, name: str) -> list[str]:
    """The entity ids in the list setting *name*; also from ``entity_id: …`` entries and from ``the.id:`` keys."""
    ids: list[str] = []
    for item in as_list(args.get(name)):
        if isinstance(item, dict):
            found = [item["entity_id"]] if "entity_id" in item else [key for key in item if "." in str(key)]
        else:
            found = [item]
        found = [entity for entity in found if isinstance(entity, str)]
        if not found:
            _LOGGER.warning("%s: %r is not an entity id — skipping", name, item)
        ids += found
    return ids


def physics_enabled(args: dict) -> bool:
    """A physics block turns the model on, also a blank one; false turns it off, like any value that is no block."""
    if "physics" not in args:
        return False
    value = args["physics"]
    if value is None or isinstance(value, bool | dict):
        return value is not False
    _LOGGER.warning("physics: %r is not a block of settings, so the physics model is off", value)
    return False
