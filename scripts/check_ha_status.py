#!/usr/bin/env python3
"""Fetch hef's own sensor health via the HA REST API and append a snapshot to logs/ha_status.md.

hef has no watchdog/resilience/killswitch infrastructure (it's a single
AppDaemon app, apps/energy_forecast/energy_forecast.py) — this checks the
AppDaemon add-on's running state (shared with ha-energy-manager, same
add-on slug) plus two of hef's own health signals:
energy_forecast_setup_status (missing-package / setup health) and the
freshness of energy_forecast_today (hef publishes hourly; older than
FORECAST_STALE_MIN means the forecast loop stopped). The model_phase
attribute this used to read was removed with the physics heating model
(v0.12.0-alpha-43, 2026-11-17).
"""

from __future__ import annotations

import datetime
import json
import os
import pathlib
import sys
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "apps")]  # works under `python -I`

import _share  # noqa: E402

SCRIPT_META = {
    "lifecycle": "check",
    "purpose": "snapshot of AppDaemon add-on state, forecast freshness and setup status",
    "reads": "HA REST /api/states and add-on info",
    "writes": "logs/ha_status.md of the main checkout",
    "creds": ["EM_HA_TOKEN"],
    "live_writes": False,
}

HA_BASE = "http://homeassistant:8123"
STATES_URL = f"{HA_BASE}/api/states"
ADDON_INFO_URL = f"{HA_BASE}/api/hassio/addons/a0d7b954_appdaemon/info"

FORECAST_ENTITY = "sensor.ha_energy_forecast_energy_forecast_today"
FORECAST_STALE_MIN = 90  # hourly updates plus slack for a retrain
SETUP_STATUS_ENTITY = "sensor.ha_energy_forecast_energy_forecast_setup_status"
# Supervisor's /api/hassio/* proxy has returned 401 for EM_HA_TOKEN since at
# least 2026-07-13, despite that token belonging to a confirmed HA admin
# user (verified via POST /api/config/core/check_config → 200) — so it's
# not a role/permission problem fixable by regenerating the token. When the
# addon-info call fails, fall back to this update entity (present on every
# install) for a degraded-but-real signal: it can't report running/stopped,
# but confirms the add-on is registered and gives its installed version.
UPDATE_ENTITY = "update.appdaemon_update"


def _require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        print(f"ERROR: required environment variable {name!r} is not set.", file=sys.stderr)
        sys.exit(1)
    return value


TOKEN = _require_env("EM_HA_TOKEN")

STATUS_FILE = _share.default_data_dir().parent / "logs" / "ha_status.md"


def index_by_entity_id(states: list[dict]) -> dict[str, dict]:
    return {s["entity_id"]: s for s in states}


def check_addon_state(addon_info: dict) -> str:
    return addon_info.get("data", {}).get("state", "unknown")


def check_forecast_freshness(states_by_id: dict[str, dict], now: datetime.datetime) -> str:
    """'<state> kWh, updated <age> min ago' plus STALE when older than FORECAST_STALE_MIN; 'not_found' if absent."""
    state = states_by_id.get(FORECAST_ENTITY)
    if state is None:
        return "not_found"
    try:
        updated = datetime.datetime.fromisoformat(state["last_updated"])
    except (KeyError, ValueError):
        return f"{state.get('state')} (last_updated unreadable)"
    age_min = (now.astimezone(datetime.UTC) - updated.astimezone(datetime.UTC)).total_seconds() / 60
    skew = " (clock skew: HA ahead of this host)" if age_min < 0 else ""
    flag = " — STALE" if age_min > FORECAST_STALE_MIN else ""
    return f"{state.get('state')} kWh, updated {max(age_min, 0):.0f} min ago{skew}{flag}"


def check_setup_status(states_by_id: dict[str, dict]) -> str:
    state = states_by_id.get(SETUP_STATUS_ENTITY)
    return state["state"] if state else "not_found"


def check_addon_state_fallback(states_by_id: dict[str, dict]) -> str | None:
    """Best-effort AppDaemon signal when the Supervisor addon-info endpoint
    isn't reachable. Can't report running/stopped (Supervisor is the only
    source for that), but confirms the add-on is registered and reports its
    installed version + last-seen time. Returns None if the entity is
    missing too (e.g. hassio not present on this install at all).
    """
    state = states_by_id.get(UPDATE_ENTITY)
    if state is None:
        return None
    attrs = state.get("attributes", {})
    installed = attrs.get("installed_version", "?")
    in_progress = attrs.get("in_progress", False)
    last_seen = state.get("last_updated", "?")
    return f"registered, installed={installed}, update_in_progress={in_progress}, last_seen={last_seen}"


def render_status_section(run_ts: str, addon_state: str, forecast: str, setup_status: str) -> str:
    lines = [f"\n## {run_ts}\n"]
    lines.append(f"**AppDaemon add-on**: {addon_state}\n")
    lines.append(f"**forecast_today**: {forecast}")
    lines.append(f"**setup_status**: {setup_status}")
    return "\n".join(lines) + "\n"


def fetch_json(url: str) -> dict | list:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {TOKEN}", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    now = datetime.datetime.now()
    run_ts = now.strftime("%Y-%m-%d %H:%M")

    try:
        raw_states = fetch_json(STATES_URL)
    except (urllib.error.HTTPError, urllib.error.URLError, OSError) as e:
        entry = f"\n## {run_ts} — fetch failed: {e}\n"
        STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with STATUS_FILE.open("a") as f:
            f.write(entry)
        print(entry.strip(), file=sys.stderr)
        sys.exit(1)

    states_by_id = index_by_entity_id(raw_states)

    try:
        addon_info = fetch_json(ADDON_INFO_URL)
        addon_state = check_addon_state(addon_info)
    except (urllib.error.HTTPError, urllib.error.URLError, OSError) as e:
        if isinstance(e, urllib.error.HTTPError) and e.code == 401:
            hint = (
                "Supervisor API returned 401 — not a token-role issue (EM_HA_TOKEN's user "
                "is a confirmed admin); this HA install's /api/hassio/* proxy appears to "
                "reject external tokens outright"
            )
        else:
            hint = str(e)
        fallback = check_addon_state_fallback(states_by_id)
        addon_state = f"unknown ({hint})"
        if fallback:
            addon_state += f" — fallback via {UPDATE_ENTITY}: {fallback}"
        print(f"WARNING: addon-info fetch failed: {e}", file=sys.stderr)

    section = render_status_section(
        run_ts=run_ts,
        addon_state=addon_state,
        forecast=check_forecast_freshness(states_by_id, datetime.datetime.now(datetime.UTC)),
        setup_status=check_setup_status(states_by_id),
    )

    STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with STATUS_FILE.open("a") as f:
        f.write(section)

    print(f"[{run_ts}] status snapshot written")


if __name__ == "__main__":
    main()
