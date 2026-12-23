"""Physics DHW / base-load model: calibration, override deltas and open-window detection.

See docs/superpowers/specs/2026-06-22-physics-ml-hybrid-design.md for the design.
"""

from __future__ import annotations

import copy
import datetime as dt
import logging
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from . import storage
from .const import EV_MIN_CHARGE_KWH

_LOGGER = logging.getLogger("energy_forecast.physics")

_VALID_OVERRIDE_KINDS = ("legionella", "comfort_boost")

COP_MIN = 1.1
ETA_CARNOT = 0.45
WATER_SPECIFIC_HEAT_WH_PER_L_K = 1.163
DEFAULT_T_FLOW_C = 45.0
DEFAULT_AMBIENT_C = 20.0
STALE_AFTER_DAYS = 30

# Fixed 24h draw-timing shape (sums to 1.0) — see Plan A "Assumptions" section.
# Morning peak (06-08h) + evening peak (18-22h), flat baseline otherwise.
_DEFAULT_DRAW_PROFILE = np.array(
    [
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.02,
        0.08,
        0.10,
        0.06,
        0.03,
        0.02,
        0.02,
        0.03,
        0.02,
        0.02,
        0.02,
        0.03,
        0.05,
        0.09,
        0.11,
        0.10,
        0.07,
        0.04,
        0.02,
    ]
)
_DEFAULT_DRAW_PROFILE = _DEFAULT_DRAW_PROFILE / _DEFAULT_DRAW_PROFILE.sum()


def _default_calibration() -> dict[str, Any]:
    return {
        "calibrated_at": None,
        "Q_base_el": 0.35,
        "Q_dhw_daily": 3.5,
        "UA_dhw": 15.0,
        "cop_formula": None,  # None → caller falls back to config cop_formula
    }


def _default_schedule() -> dict[str, Any]:
    return {
        "T_dhw_upper": 55.0,
        "T_legionella": 60.0,
        "legionella_dow": 2,
        "legionella_hour": 14,
        "T_dhw_lower": 45.0,
        "committed_override": None,
        "override_history": [],
    }


class OverrideVerification(NamedTuple):
    """Result of verify_override_history (#124)."""

    entries: list[dict]  # entries to replay, in input order; capped ones are copies
    dropped_duplicate: int  # superseded by a later commit for the same (kind, date)
    dropped_not_run: int  # tank rise < min_rise_c
    capped: int  # target_c lowered to the observed peak
    unverified: int  # kept unchanged: no usable tank data for the window


def _parse_committed_at(entry: dict) -> pd.Timestamp | None:
    """committed_at as a UTC Timestamp (naive values read as UTC), or None when it is
    missing or unparseable."""
    try:
        ts = pd.Timestamp(entry["committed_at"])
    except Exception:  # noqa: BLE001 — read-time validation contract, R1-#20
        return None
    if pd.isna(ts):
        return None
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _is_well_formed_override(entry: dict) -> bool:
    if not isinstance(entry, dict):
        return False
    if any(k not in entry for k in ("kind", "date", "hour", "target_c", "committed_at")):
        return False
    if entry["kind"] not in _VALID_OVERRIDE_KINDS or entry["target_c"] is None:
        return False
    try:
        float(entry["target_c"])
    except (TypeError, ValueError):
        return False
    return _parse_committed_at(entry) is not None


def verify_override_history(
    history: list[dict],
    tank_df: pd.DataFrame | None,
    *,
    min_rise_c: float = 2.0,
    window_h: int = 3,
    min_shortfall_c: float = 2.0,
) -> OverrideVerification:
    """Filter override_history for the training replay (#124).

    Keeps the last-committed entry per (kind, date); drops it when the hourly tank series
    (cols timestamp, buffer_temp; naive local, labelled at the hour start, last reading of
    the hour) shows a rise of less than ``min_rise_c`` from the reading labelled T-1 h to the
    peak over T..T+window_h h; caps target_c at that peak when it fell short by at least
    ``min_shortfall_c``. Entries without usable tank data are kept unchanged. Cancelled
    entries are left out; malformed ones pass through for the replay to warn about. Never
    raises and never mutates the input.
    """
    tank: pd.Series | None = None
    try:
        if tank_df is not None and not tank_df.empty:
            t = tank_df.drop_duplicates("timestamp", keep="last")
            tank = pd.Series(
                pd.to_numeric(t["buffer_temp"], errors="coerce").to_numpy(),
                index=pd.DatetimeIndex(pd.to_datetime(t["timestamp"])),
            ).sort_index()
    except Exception as e:  # noqa: BLE001 — never stop a retrain over the tank frame
        _LOGGER.warning(f"override_history verification: unusable tank frame ignored ({e})")
        tank = None

    # Pass 1: cancelled out; malformed through; last commit per (kind, date) wins.
    winners: dict[tuple, int] = {}
    keep_pos: list[int] = []
    dropped_duplicate = 0
    for i, entry in enumerate(history):
        if isinstance(entry, dict) and entry.get("cancelled_at") is not None:
            continue
        if not _is_well_formed_override(entry):
            keep_pos.append(i)
            continue
        key = (entry["kind"], str(entry["date"]))
        prev = winners.get(key)
        if prev is not None:
            dropped_duplicate += 1
            if _parse_committed_at(entry) < _parse_committed_at(history[prev]):
                continue
        winners[key] = i
    keep_pos.extend(winners.values())

    # Pass 2: tank check on the survivors, output in input order.
    entries: list[dict] = []
    dropped_not_run = capped = unverified = 0
    for i in sorted(keep_pos):
        entry = history[i]
        if i not in winners.values():  # malformed: pass through
            entries.append(entry)
            continue
        try:
            t0 = pd.Timestamp(f"{entry['date']} {int(entry['hour']):02d}:00")
            pre = tank.get(t0 - pd.Timedelta(hours=1)) if tank is not None else None
            window = tank.loc[t0 : t0 + pd.Timedelta(hours=window_h)].dropna() if tank is not None else None
        except Exception:  # noqa: BLE001 — never raise; treat as no tank data
            pre = window = None
        if pre is None or pd.isna(pre) or window is None or len(window) < window_h + 1:
            unverified += 1
            entries.append(entry)
            continue
        peak = float(window.max())
        if peak - float(pre) < min_rise_c:
            dropped_not_run += 1
            continue
        if float(entry["target_c"]) - peak >= min_shortfall_c:
            capped += 1
            entries.append({**entry, "target_c": peak})
            continue
        entries.append(entry)
    return OverrideVerification(entries, dropped_duplicate, dropped_not_run, capped, unverified)


def _usable_override(date_str: Any, hour: Any, target_c: Any) -> bool:
    """True if the hourly lookup can use this run: a parsable date, an hour from 0 to 23, a finite target."""
    try:
        pd.Timestamp(f"{date_str} {int(hour):02d}:00")
        return 0 <= int(hour) <= 23 and bool(np.isfinite(target_c))
    except (TypeError, ValueError, OverflowError):
        return False


# The part of the schedule that calibrate() learns from the tank temperature.
_LEARNED_SCHEDULE_KEYS = ("T_dhw_upper", "T_dhw_lower", "T_legionella", "legionella_dow", "legionella_hour")


class ThermalPhysicsModel:
    """DHW tank / override / open-window model (no space-heating model).

    Infers the DHW schedule, models legionella cycles and standing losses, computes committed-override
    deltas, and flags single-hour open-window shocks.
    """

    _OVERRIDE_TAIL_THRESHOLD_C = 0.1  # R2-#3: shared cutoff, both call sites use it identically

    def __init__(self, model_dir: Path, config: dict) -> None:
        self._model_dir = model_dir
        self._model_dir.mkdir(parents=True, exist_ok=True)
        self._calibration_path = model_dir / "physics_calibration.json"
        self._schedule_path = model_dir / "physics_schedule.json"
        self._config = config

        self._schedule_lock = threading.RLock()  # held while the schedule is changed and saved
        self._calib = _default_calibration()
        self._schedule = _default_schedule()
        self._load_calibration()
        self._load_schedule()

        self._tau_hours: float | None = None  # set externally by Plan B from EnergyForecastModel._tau_hours

    # Set while a saved file could not be read. It is then not written, and read again before the next save.
    _calib_unread = False
    _schedule_unread = False
    _pending_commits: tuple[tuple[dict, str], ...] = ()  # (override, time) committed in the meantime
    _writes_files = True  # False for the copy that a retrain works on

    def clone_for_training(self) -> ThermalPhysicsModel:
        """Return an independent copy that writes no files; adopt_calibration() takes over its result."""
        clone = copy.deepcopy(self)
        clone._writes_files = False
        return clone

    def adopt_calibration(self, trained: ThermalPhysicsModel) -> None:
        """Take over what *trained* learned, and save it.

        Commits made since the copy stay: only the learned keys of the schedule are taken over.
        """
        self._tau_hours = trained._tau_hours
        if trained._calib.get("calibrated_at") == self._calib.get("calibrated_at"):
            return  # this training had no calibration
        self._calib = copy.deepcopy(trained._calib)
        self._calib_unread = trained._calib_unread
        with self._schedule_lock:
            if self._schedule_unread:
                self._load_schedule()
            self._schedule.update({key: trained._schedule[key] for key in _LEARNED_SCHEDULE_KEYS})
            try:
                self._save_calibration()
                self._save_schedule()
            except OSError as exc:
                _LOGGER.warning(f"Physics calibration not saved: {exc}")

    def __getstate__(self) -> dict:
        """State for deepcopy and pickle: without the lock, and with a schedule no commit is changing."""
        with self._schedule_lock:
            state = {**self.__dict__, "_schedule": copy.deepcopy(self._schedule)}
        del state["_schedule_lock"]
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._schedule_lock = threading.RLock()

    def _load_calibration(self) -> None:
        try:
            saved = storage.read_json(self._calibration_path, {})
        except storage.StorageUnreadable as exc:
            self._calib_unread = True
            _LOGGER.warning(f"Physics calibration not loaded, defaults are used until it can be read: {exc}")
            return
        self._calib_unread = False
        self._calib = {**self._calib, **saved}

    def _load_schedule(self) -> None:
        """Load the saved schedule, then repeat the commits made while it could not be read."""
        with self._schedule_lock:
            try:
                saved = storage.read_json(self._schedule_path, {})
            except storage.StorageUnreadable as exc:
                log = _LOGGER.debug if self._schedule_unread else _LOGGER.warning
                log(f"DHW schedule not loaded, trying again with the next use: {exc}")
                self._schedule_unread = True
                return
            schedule = {**_default_schedule(), **saved}
            # #94: older schedule files carry a stale dhw_tank_volume_l copy; the config value is the
            # volume of record, so drop it here and the next atomic write cleans the file.
            schedule.pop("dhw_tank_volume_l", None)
            schedule["committed_override"] = self._usable_committed(
                schedule["committed_override"], schedule["T_legionella"]
            )
            for override, committed_at in self._pending_commits:
                self._apply_commit(schedule, override, committed_at)
            self._schedule = schedule
            if self._pending_commits and self._writes_files:
                try:
                    storage.write_json(schedule, self._schedule_path, indent=2)
                except OSError as exc:  # still marked as unread: the next use tries both again
                    _LOGGER.warning(f"DHW schedule not saved, trying again with the next use: {exc}")
                    self._schedule_unread = True
                    return
            self._schedule_unread = False
            self._pending_commits = ()

    def _save_calibration(self) -> None:
        if self._writes_files and not self._calib_unread:
            storage.write_json(self._calib, self._calibration_path, indent=2)

    def _save_schedule(self) -> None:
        if not self._writes_files:
            return
        if self._schedule_unread:
            _LOGGER.warning("DHW schedule not saved: the saved file cannot be read. It is saved with a later change.")
            return
        storage.write_json(self._schedule, self._schedule_path, indent=2)

    @staticmethod
    def _usable_committed(committed: Any, t_legionella: float) -> dict | None:
        """Return the saved override without entries the hourly lookup cannot use.

        Older versions saved them unchecked, and one such entry stops every update.
        """
        if committed is None:
            return None
        if not isinstance(committed, dict):
            _LOGGER.warning(f"physics_schedule.json: committed_override {committed!r} is unusable — ignored")
            return None
        kept = {}
        for kind, value in committed.items():
            if value is None:
                continue
            length = 2 if kind == "legionella" else 3
            if (
                kind in _VALID_OVERRIDE_KINDS
                and isinstance(value, list)
                and len(value) == length
                and _usable_override(value[0], value[1], t_legionella if length == 2 else value[2])
            ):
                kept[kind] = value
            else:
                _LOGGER.warning(f"physics_schedule.json: committed {kind} {value!r} is unusable — ignored")
        return kept or None

    @property
    def schedule(self) -> dict:
        if self._schedule_unread:
            self._load_schedule()
        return self._schedule

    def _initial_t_tank_for_window(self, dhw_df: pd.DataFrame | None, timestamps: pd.DatetimeIndex) -> float:
        """Shared initial-tank-state estimate for a training/forecast window — extracted
        from the former training-series predictor to avoid duplicating this logic at the new
        override-delta call site in model.py."""
        if dhw_df is not None and not dhw_df.empty:
            d = dhw_df.set_index(pd.to_datetime(dhw_df["timestamp"]))["buffer_temp"].reindex(
                timestamps, method="nearest"
            )
            return float(d.iloc[0]) if not d.empty and pd.notna(d.iloc[0]) else self._schedule["T_dhw_upper"]
        return (self._schedule["T_dhw_upper"] + self._schedule["T_dhw_lower"]) / 2

    @property
    def calibration_stale(self) -> bool:
        raw = self._calib.get("calibrated_at")
        if not raw:
            return True
        try:
            calibrated_at = pd.Timestamp(raw)
        except (ValueError, TypeError):
            return True
        age_days = (pd.Timestamp.now() - calibrated_at.tz_localize(None)).total_seconds() / 86400
        return age_days > STALE_AFTER_DAYS

    def _t_flow_c(self, t_outdoor_c: float, live_shift_k: float | None) -> float:
        points = self._config.get("heating_curve_points") or []
        if not points:
            return DEFAULT_T_FLOW_C
        shift = live_shift_k if live_shift_k is not None else 0.0
        xs = [p[0] for p in points]
        ys = [p[1] + shift for p in points]
        return float(np.interp(t_outdoor_c, xs, ys))

    def _cop_formula_value(self, t_outdoor_c: float, live_shift_k: float | None) -> float:
        formula = self._calib.get("cop_formula") or self._config.get("cop_formula", {"a": 2.5, "b": 0.07})
        a, b = formula["a"], formula["b"]
        t_flow_k = self._t_flow_c(t_outdoor_c, live_shift_k) + 273.15
        t_outdoor_k = t_outdoor_c + 273.15
        denom = t_flow_k - t_outdoor_k
        carnot = ETA_CARNOT * t_flow_k / denom if denom > 0 else COP_MIN
        linear = a + b * t_outdoor_c
        return max(COP_MIN, min(carnot, linear))

    def _dhw_override_for_hour(self, ts: pd.Timestamp, override: dict | None) -> float | None:
        """Return an override target temp for *ts* if a committed override (legionella
        or comfort_boost) applies, else None. Same-hour precedence: legionella wins —
        defense in depth for the data model; Goal 5 (EM-side) makes two genuinely
        concurrent same-hour events physically unreachable in practice."""
        if not override:
            return None
        legionella_val = override.get("legionella")
        if legionella_val is not None:
            date_str, hour = legionella_val
            if ts == pd.Timestamp(f"{date_str} {int(hour):02d}:00"):
                return self._schedule["T_legionella"]
        comfort_boost_val = override.get("comfort_boost")
        if comfort_boost_val is not None:
            date_str, hour, target_c = comfort_boost_val
            if ts == pd.Timestamp(f"{date_str} {int(hour):02d}:00"):
                return float(target_c)
        return None

    def _dhw_override_for_hour_from_history(self, ts: pd.Timestamp, history: list[dict]) -> float | None:
        """Training-reconstruction lookup mode (Goal 2): scans override_history for a
        non-cancelled entry matching (kind, date, hour) == ts. Same-hour precedence:
        legionella wins (mirrors _dhw_override_for_hour). Malformed entries are skipped
        with a WARNING, never raised — read-time validation mirrors commit_dhw_schedule's
        write-time contract (R1-#20)."""
        legionella_target: float | None = None
        comfort_boost_target: float | None = None
        for entry in history:
            try:
                if entry.get("cancelled_at") is not None:
                    continue
                kind = entry["kind"]
                date_str = entry["date"]
                hour = entry["hour"]
                target_c = entry["target_c"]
                if kind not in _VALID_OVERRIDE_KINDS or target_c is None:
                    _LOGGER.warning(f"override_history: malformed entry skipped: {entry}")
                    continue
                if ts != pd.Timestamp(f"{date_str} {int(hour):02d}:00"):
                    continue
                if kind == "legionella":
                    legionella_target = float(target_c)
                else:
                    comfort_boost_target = float(target_c)
            except Exception as e:  # noqa: BLE001 — read-time validation contract, R1-#20
                _LOGGER.warning(f"override_history: malformed entry skipped: {entry} ({e})")
                continue
        return legionella_target if legionella_target is not None else comfort_boost_target

    def _dhw_kwh_series(
        self,
        timestamps: pd.DatetimeIndex,
        t_ambient: pd.Series,
        initial_t_tank: float,
        override_lookup: Callable[[pd.Timestamp], float | None] | None = None,
    ) -> tuple[pd.Series, pd.Series, float]:
        """Returns (el_kwh_series, t_tank_series, final_t_tank). override_lookup is a
        per-hour callable returning an override target temp or None; None means
        override-blind (the mandatory mode for the training override-delta — Goal 1).
        Same ODE math as before Phase A — only the override-source abstraction changed,
        from a dict to a callable, so one loop can serve live-dict, history-based, and
        blind lookup modes without duplicating it (R2-#3's "one shared function")."""
        volume_l = self._config["dhw_tank_volume_l"]
        c_dhw = volume_l * WATER_SPECIFIC_HEAT_WH_PER_L_K
        if c_dhw <= 0:
            _LOGGER.warning("DHW tank volume is zero or invalid — skipping DHW component")
            zeros = pd.Series(0.0, index=timestamps)
            return zeros, pd.Series(float(initial_t_tank), index=timestamps), float(initial_t_tank)
        q_dhw_power = self._config["dhw_power_w"]
        heating_rise = q_dhw_power / c_dhw  # K/h, derived each call — not a stored constant

        t_lower = self._schedule["T_dhw_lower"]
        t_upper = self._schedule["T_dhw_upper"]
        t_legionella = self._schedule["T_legionella"]

        q_dhw_daily = self._calib.get("Q_dhw_daily") or 0.0
        draw_rate = (q_dhw_daily * 1000.0 / c_dhw) if c_dhw > 0 else 0.0  # K-equivalent/day, scaled by shape below

        cop_dhw = max(COP_MIN, self._cop_formula_value(t_ambient.iloc[0] if len(t_ambient) else 10.0, None))

        t_tank = float(initial_t_tank)
        el_kwh = np.zeros(len(timestamps))
        t_tank_trajectory = np.zeros(len(timestamps))
        for i, ts in enumerate(timestamps):
            ua_dhw = self._calib.get("UA_dhw") or 15.0
            dT = -ua_dhw * (t_tank - float(t_ambient.iloc[i])) / c_dhw
            hour_of_day = ts.hour
            dT -= _DEFAULT_DRAW_PROFILE[hour_of_day] * draw_rate

            override_target = override_lookup(ts) if override_lookup is not None else None
            if override_target is not None:
                q_el_w = q_dhw_power / cop_dhw
                el_kwh[i] = q_el_w / 1000.0
                t_tank = override_target
                t_tank_trajectory[i] = t_tank
                continue

            if t_tank <= t_lower:
                # A NORMAL reheat cycle targets T_dhw_upper, not T_legionella
                # (final-review #3) — the legionella/comfort_boost ceiling belongs to the
                # override branch above, which sets t_tank directly and never reaches here.
                # The passive branch below deliberately keeps t_legionella as its ceiling:
                # it must let a just-completed override coast DOWN from 60 degC rather than
                # instantly clamping it to 55 and erasing the override's carryover tail.
                new_t_tank = float(np.clip(t_tank + dT + heating_rise, t_lower, t_upper))
                # Bill electricity for the ΔT actually achieved by heating this hour, not a
                # flat full hour at rated power. Without this, hitting the (now lower)
                # T_dhw_upper ceiling mid-hour still billed a full hour — since the
                # T_dhw_lower..T_dhw_upper buffer shrank when the ceiling was corrected from
                # T_legionella to T_dhw_upper, cycles became more frequent and each still cost
                # a full hour, a measured +29% DHW electricity in a 14-day scenario (parked
                # follow-up from the ceiling fix). Clipped to [0, heating_rise] to also bound
                # the symmetric edge case where decay/draw this hour exceeds what full-power
                # heating can offset, which would otherwise bill MORE than a full hour.
                actual_heating_rise = float(np.clip(new_t_tank - (t_tank + dT), 0.0, heating_rise))
                el_kwh[i] = actual_heating_rise * c_dhw / cop_dhw / 1000.0
                t_tank = new_t_tank
            else:
                el_kwh[i] = 0.0
                t_tank = float(np.clip(t_tank + dT, t_lower, t_legionella))
            t_tank_trajectory[i] = t_tank

        return pd.Series(el_kwh, index=timestamps), pd.Series(t_tank_trajectory, index=timestamps), t_tank

    def _override_active_mask(self, tank_diff: pd.Series) -> np.ndarray:
        """Boolean mask of the hours whose raw_delta is a genuine consequence of an
        override, given the per-hour |with_override − baseline| tank-temperature gap.

        A training window can contain MANY independent override episodes (e.g. one
        legionella cycle per week over a 30-day window). The previous implementation
        located only the FIRST divergence → reconvergence pair and then zeroed
        raw_delta from that reconvergence hour to the END of the array, silently
        destroying every later episode's correctly-computed delta (final-review #1).

        Each maximal contiguous run of `tank_diff >= threshold` is one episode; its
        active window runs from the episode's first hour through the first subsequent
        hour where the two trajectories are back within `threshold` (inclusive — that
        hour's reheat decision was still taken from a diverged tank state, so its kWh
        difference is real). Everything outside the union of those windows is zeroed:
        before the first episode, in every gap between episodes, and after the last
        one. With no episode at all the mask is all-False, i.e. an all-zero delta —
        identical to the previous implementation's `raw_delta[:] = 0.0` branch.
        """
        diverged = (tank_diff >= self._OVERRIDE_TAIL_THRESHOLD_C).to_numpy()
        n = len(diverged)
        active = np.zeros(n, dtype=bool)
        i = 0
        while i < n:
            if not diverged[i]:
                i += 1
                continue
            episode_end = i
            while episode_end < n and diverged[episode_end]:
                episode_end += 1
            # episode_end is the reconvergence hour (or n if the window ends mid-episode);
            # the slice bound clips itself at n, so no special-casing is needed.
            active[i : episode_end + 1] = True
            i = episode_end + 1
        return active

    def _compute_override_delta_series(
        self,
        timestamps: pd.DatetimeIndex,
        t_ambient: pd.Series,
        initial_t_tank: float,
        override_lookup: Callable[[pd.Timestamp], float | None],
        baseline_kwh: pd.Series,
        baseline_t_tank: pd.Series,
    ) -> pd.Series:
        """The one shared joint trajectory-diff-and-cutoff function (R2-#3) — called
        identically by both compute_training_override_delta and
        compute_serving_override_delta so the two never resolve an equivalent override
        differently (serving then keeps only the override-hour leg, #122). Computes
        ONE with-overrides trajectory (applying
        every override the given lookup can see, in chronological order — R2-#1, not a
        per-override sum), diffs it against the already-computed baseline, terminates
        the tail at the first hour the two trajectories reconverge within 0.1°C, and
        clips to the sanity bound (R1-#12/R2-#2)."""
        with_overrides_kwh, with_overrides_t_tank, _ = self._dhw_kwh_series(
            timestamps, t_ambient, initial_t_tank, override_lookup=override_lookup
        )
        raw_delta = with_overrides_kwh - baseline_kwh
        tank_diff = (with_overrides_t_tank - baseline_t_tank).abs()

        raw_delta[~self._override_active_mask(tank_diff)] = 0.0

        bound = pd.concat([with_overrides_kwh, baseline_kwh], axis=1).max(axis=1)
        violated = raw_delta.abs() > bound
        if violated.any():
            _LOGGER.warning(f"override_delta_series exceeded sanity bound on {int(violated.sum())} hour(s) — clipping")
        return raw_delta.clip(lower=-bound, upper=bound)

    def compute_training_override_delta(
        self,
        timestamps: pd.DatetimeIndex,
        t_ambient: pd.Series,
        initial_t_tank: float,
        override_history: list[dict],
    ) -> pd.Series:
        """Training-side entry point (Goal 2): replays override_history over the full
        training window, including each override's full multi-hour carryover tail."""
        baseline_kwh, baseline_t_tank, _ = self._dhw_kwh_series(
            timestamps, t_ambient, initial_t_tank, override_lookup=None
        )
        if not override_history:
            return pd.Series(0.0, index=timestamps)

        def lookup(ts: pd.Timestamp) -> float | None:
            return self._dhw_override_for_hour_from_history(ts, override_history)

        return self._compute_override_delta_series(
            timestamps, t_ambient, initial_t_tank, lookup, baseline_kwh, baseline_t_tank
        )

    def compute_serving_override_delta(
        self,
        timestamps: pd.DatetimeIndex,
        t_ambient: pd.Series,
        initial_t_tank: float,
    ) -> pd.Series:
        """Serving-side entry point (Goal 1): the deterministic post-model forecast
        correction. Callers add this UNCONDITIONALLY to the model's already-final
        published forecast — never fed back into the trained model.

        Only the override-hour leg is kept (#122): the modelled carryover tail (a later
        second reheat and negative "natural reheat" legs at drifting hours) made the
        published forecast worse on live captures (3 h-block MAE +0.021 kWh, 45 hours
        floored to exact 0.0, measured 2026-11-23). Training keeps the full tail."""
        baseline_kwh, baseline_t_tank, _ = self._dhw_kwh_series(
            timestamps, t_ambient, initial_t_tank, override_lookup=None
        )
        committed = self.schedule.get("committed_override")
        if not committed:
            return pd.Series(0.0, index=timestamps)

        def lookup(ts: pd.Timestamp) -> float | None:
            return self._dhw_override_for_hour(ts, committed)

        delta = self._compute_override_delta_series(
            timestamps, t_ambient, initial_t_tank, lookup, baseline_kwh, baseline_t_tank
        )
        override_hours = np.array([lookup(ts) is not None for ts in timestamps], dtype=bool)
        return delta.where(override_hours, 0.0)

    def _area_weighted_t_indoor(
        self, climate_data: dict[str, pd.DataFrame], timestamps: pd.DatetimeIndex, room_areas: dict[str, float] | None
    ) -> pd.Series | None:
        if not climate_data:
            return None
        parts, weights = [], []
        for eid, cdf in climate_data.items():
            if cdf.empty:
                continue
            c = cdf.set_index("timestamp")["current_temp"].reindex(timestamps, method="nearest")
            parts.append(c)
            weights.append((room_areas or {}).get(eid, 20.0))
        if not parts:
            return None
        stacked = pd.concat(parts, axis=1)
        w = np.array(weights)
        return pd.Series(np.average(stacked.values, axis=1, weights=w), index=timestamps)

    def _t_indoor_for_window(
        self,
        climate_recent: dict[str, pd.DataFrame] | None,
        timestamps: pd.DatetimeIndex,
        t_outdoor: pd.Series,
        room_areas: dict[str, float] | None = None,
        heating_active_series: pd.Series | None = None,
        setpoint_on: float | None = None,
        setpoint_off: float | None = None,
    ) -> pd.Series:
        """Shared serving-side indoor-temperature derivation for a forecast window —
        used by the deterministic override correction in energy_forecast.py to drive
        _dhw_kwh_series with the indoor ambient series (final-review #2).

        Before this extraction, the correction fed raw OUTDOOR temperature into a DHW
        ODE whose t_ambient argument means "the air surrounding the tank" — i.e. it
        modelled a tank standing outside in winter, inflating standing losses and thus
        the correction itself. Same cross-module-reuse pattern as
        _initial_t_tank_for_window."""
        from .model import _project_indoor_temps  # local import avoids a circular import at module load time

        t_indoor = None
        if climate_recent:
            projected = _project_indoor_temps(
                climate_recent,
                timestamps,
                t_outdoor,
                tau_hours=self._tau_hours,
                heating_active_series=heating_active_series,
                setpoint_on=setpoint_on,
                setpoint_off=setpoint_off,
            )
            t_indoor = self._area_weighted_t_indoor(projected, timestamps, room_areas)

        if t_indoor is None:
            t_indoor = pd.Series(setpoint_on or DEFAULT_AMBIENT_C, index=timestamps)
        return t_indoor

    def _calibrate_base_load(
        self,
        energy_df: pd.DataFrame,
        away_df: pd.DataFrame | None,
        ev_df: pd.DataFrame | None,
        holdout_cutoff: pd.Timestamp,
    ) -> float | None:
        df = energy_df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df[df["timestamp"] < holdout_cutoff]
        df = df[(df["timestamp"].dt.hour >= 1) & (df["timestamp"].dt.hour < 5)]
        df = df[df["timestamp"].dt.month.isin([6, 7, 8])]

        if away_df is not None and not away_df.empty:
            away_ts = set(pd.to_datetime(away_df.loc[away_df["is_away"] > 0, "timestamp"]).dt.floor("1h"))
            df = df[~df["timestamp"].dt.floor("1h").isin(away_ts)]
        if ev_df is not None and not ev_df.empty:
            charging = ev_df[ev_df["gross_kwh"] > EV_MIN_CHARGE_KWH]  # standby is no charging
            ev_ts = set(pd.to_datetime(charging["timestamp"]).dt.floor("1h"))
            df = df[~df["timestamp"].dt.floor("1h").isin(ev_ts)]

        # Drop rows with NaN gross_kwh before counting usable data
        df = df.dropna(subset=["gross_kwh"])

        n_nights = df["timestamp"].dt.date.nunique()
        if n_nights < 14 or len(df) < 14:
            _LOGGER.warning(f"Q_base_el calibration: only {n_nights} summer nights available (need 14) — skipping")
            return None
        result = float(df["gross_kwh"].median())
        if not np.isfinite(result):
            _LOGGER.warning("Q_base_el calibration: median is NaN/inf — skipping")
            return None
        return result

    def _calibrate_dhw_daily(
        self, energy_df: pd.DataFrame, q_base_el: float, holdout_cutoff: pd.Timestamp
    ) -> float | None:
        df = energy_df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df[df["timestamp"] < holdout_cutoff]
        df = df[df["timestamp"].dt.month.isin([6, 7, 8])]
        if df.empty:
            _LOGGER.warning("Q_dhw_daily calibration: no summer data available — skipping")
            return None

        daily = df.set_index("timestamp")["gross_kwh"].resample("1D").sum().dropna()
        if len(daily) < 14:
            _LOGGER.warning(f"Q_dhw_daily calibration: only {len(daily)} summer days available (need 14) — skipping")
            return None

        result = float(daily.mean()) - 24 * q_base_el
        return max(0.0, result)

    def _calibrate_ua_dhw(
        self,
        dhw_df: pd.DataFrame,
        weather_df: pd.DataFrame,
        heating_active_df: pd.DataFrame,
        holdout_cutoff: pd.Timestamp,
    ) -> float | None:
        if dhw_df is None or dhw_df.empty:
            return None

        d = dhw_df.copy()
        d["timestamp"] = pd.to_datetime(d["timestamp"])
        d = d[d["timestamp"] < holdout_cutoff].sort_values("timestamp").reset_index(drop=True)

        ha = heating_active_df.copy() if heating_active_df is not None else pd.DataFrame()
        if not ha.empty:
            ha["timestamp"] = pd.to_datetime(ha["timestamp"])
            hp_off = (
                ha.set_index("timestamp")["heating_active"].reindex(d["timestamp"], method="nearest").fillna(0) == 0
            )
        else:
            hp_off = pd.Series(True, index=d.index)

        d["hp_running"] = ~hp_off.values
        w = weather_df.set_index(pd.to_datetime(weather_df["timestamp"]))
        t_ambient = w["temp_c"].reindex(d["timestamp"], method="nearest").fillna(DEFAULT_AMBIENT_C).values

        # passive decay = tank cooling with no reheat and no rising trend (a draw would also make it fall,
        # so restrict to windows where the temp decline matches a smooth exponential, i.e. no big single-step drops)
        #
        # NOTE: the brief's literal bound was (-1.0, 0.0). That's tighter than this module's own default
        # UA_dhw=15.0 (see _default_calibration()) actually produces: at deltaT=35K (55C tank / 20C
        # ambient) and the default 200L tank, dT/dt = -15*35/(200*1.163) = -2.26 K/h, which falls outside
        # (-1.0, 0.0) and would be filtered out entirely — confirmed via this method's own test fixture
        # (test_passive_decay_regression_recovers_ua_dhw), where every one of the 11 available decay
        # samples (diffs ranging -1.16 to -2.26 K/h) was excluded, leaving 0 rows and forcing an early
        # None return. Widened to (-5.0, 0.0): comfortably covers realistic passive-decay rates (up to
        # ~5 K/h even for a hotter/larger tank or higher UA) while still well below typical single-hour
        # draw-event drops (multiple K from cold-water mixing), so it still discriminates decay from draws.
        d["is_falling_smooth"] = d["buffer_temp"].diff().between(-5.0, 0.0)
        mask = (~d["hp_running"]) & d["is_falling_smooth"].fillna(False)
        sub = d[mask]
        if len(sub) < 6:
            return None

        delta_t = sub["buffer_temp"].values - t_ambient[sub.index]
        dT_dt = -sub["buffer_temp"].diff().fillna(0).values  # K lost per hour, positive
        c_dhw = self._config["dhw_tank_volume_l"] * WATER_SPECIFIC_HEAT_WH_PER_L_K
        # dT/dt = -UA_dhw * deltaT / C_dhw  ->  UA_dhw = (dT/dt * C_dhw) / deltaT
        valid = delta_t > 0.5
        if valid.sum() < 6:
            return None
        ua_dhw_samples = (dT_dt[valid] * c_dhw) / delta_t[valid]
        ua_dhw_samples = ua_dhw_samples[(ua_dhw_samples > 0) & (ua_dhw_samples < 200)]
        if len(ua_dhw_samples) < 3:
            return None
        return float(np.median(ua_dhw_samples))

    def _infer_dhw_schedule(self, dhw_df: pd.DataFrame) -> dict | None:
        if dhw_df is None or dhw_df.empty or len(dhw_df) < 7 * 24:
            _LOGGER.warning("DHW schedule inference: insufficient history (need ≥7 days) — skipping")
            return None

        d = dhw_df.copy()
        d["timestamp"] = pd.to_datetime(d["timestamp"])
        d = d.sort_values("timestamp").reset_index(drop=True)

        # local peaks: value higher than both neighbours
        is_peak = (d["buffer_temp"] > d["buffer_temp"].shift(1)) & (d["buffer_temp"] > d["buffer_temp"].shift(-1))
        peaks = d[is_peak.fillna(False)]
        if peaks.empty:
            _LOGGER.warning("DHW schedule inference: no local peaks found in temperature history — skipping")
            return None

        t_dhw_upper = float(peaks["buffer_temp"].quantile(0.90))
        legionella_peaks = peaks[peaks["buffer_temp"] > t_dhw_upper + 3.0]
        if legionella_peaks.empty:
            _LOGGER.warning(
                "DHW schedule inference: no legionella boost peak found — no peak exceeds threshold — skipping"
            )
            return None

        t_legionella = float(legionella_peaks["buffer_temp"].max())
        legionella_dow = int(legionella_peaks["timestamp"].dt.dayofweek.mode().iloc[0])
        legionella_hour = int(legionella_peaks["timestamp"].dt.hour.mode().iloc[0])

        # cycle-start local minima -> T_dhw_lower
        is_trough = (d["buffer_temp"] < d["buffer_temp"].shift(1)) & (d["buffer_temp"] < d["buffer_temp"].shift(-1))
        troughs = d[is_trough.fillna(False) & (d["buffer_temp"] < t_dhw_upper)]
        t_dhw_lower = float(troughs["buffer_temp"].quantile(0.5)) if not troughs.empty else t_dhw_upper - 10.0

        return {
            "T_dhw_upper": t_dhw_upper,
            "T_legionella": t_legionella,
            "legionella_dow": legionella_dow,
            "legionella_hour": legionella_hour,
            "T_dhw_lower": t_dhw_lower,
        }

    def _check_legionella_stability(self, new_dow: int, new_hour: int) -> bool:
        old_dow = self._schedule.get("legionella_dow")
        old_hour = self._schedule.get("legionella_hour")
        if old_dow is None or old_hour is None:
            return True
        if new_dow != old_dow:
            _LOGGER.warning(
                f"Legionella timing day-of-week shifted ({old_dow} -> {new_dow}) — suspending autonomous learning"
            )
            return False
        if abs(new_hour - old_hour) > 2:
            _LOGGER.warning(
                f"Legionella timing shifted {abs(new_hour - old_hour)}h week-over-week — suspending autonomous learning"
            )
            return False
        return True

    def detect_open_windows(
        self,
        climate_dfs: dict[str, pd.DataFrame],
        weather_df: pd.DataFrame,
        room_areas: dict[str, float] | None,
    ) -> pd.Series:
        """Detect single-hour temperature anomalies consistent with instantaneous window openings.

        Uses a one-step-ahead ODE projection (re-anchored every hour to the previous actual reading,
        not open-loop) to compute each hour's expected indoor temperature, then flags hours where
        the residual (actual - expected) deviates significantly from the median by more than 2× MAD.

        LIMITATION: This is a single-hour-shock detector. It does NOT reliably detect gradual or
        slow multi-hour drift events (e.g., a window left slightly ajar for several hours). Each
        hour's residual is computed relative to the previous hour's *actual* reading, so a slow
        drift "forgives" itself each step — the residual never accumulates into a single-hour
        outlier large enough to clear the median/MAD threshold. Future consumers (e.g., Plan B's
        training-sample weighting via `open_window_hour` flags) should be aware of this distinction
        if they need to handle slower anomalous periods differently.

        Args:
            climate_dfs: Dict mapping room entity IDs to DataFrames with "timestamp" and "current_temp" columns.
            weather_df: DataFrame with "timestamp" and "temp_c" columns (outdoor temperature).
            room_areas: Optional dict mapping room entity IDs to area weights; defaults to 20.0 per room.

        Returns:
            Boolean Series indexed by timestamps, True for hours flagged as anomalous.
        """
        from .model import _find_passive_windows

        if not climate_dfs:
            return pd.Series(dtype=bool)

        timestamps = pd.DatetimeIndex(next(iter(climate_dfs.values()))["timestamp"])
        t_actual = self._area_weighted_t_indoor(climate_dfs, timestamps, room_areas)
        if t_actual is None:
            return pd.Series(False, index=timestamps)

        w = weather_df.set_index(pd.to_datetime(weather_df["timestamp"]))
        t_outdoor = w["temp_c"].reindex(timestamps, method="nearest")

        # One-step-ahead ODE projection: each hour's expected temp is derived from the
        # PREVIOUS hour's actual reading, not compounded forward from the first reading.
        #
        # NOTE: the brief's literal code anchored once at t_actual[0] and simulated the
        # whole window open-loop (t_ode[i] built from t_ode[i-1]). That diverges hard from
        # reality whenever the room is being actively heated (which this ODE has no notion
        # of) — e.g. in test_open_window_flags_large_residual, actual indoor holds near 20C
        # while outdoor sits at 0C; the open-loop projection with tau=8 free-decays toward
        # 0C (17.5 -> 15.3 -> 13.4 -> ... by hour 3), so residual = actual - projection GROWS
        # every hour regardless of any anomaly, hitting 7.8-9.1C by hours 4-5 while the actual
        # open-window drop at hour 3 (-1.4C residual) is comparatively small — the growing
        # baseline drift masks the real event (confirmed: literal code leaves flags.iloc[3]
        # False). The same drift-driven bias blows up over 48h in
        # test_open_window_threshold_from_passive_windows_only (residual pinned near a
        # persistent multi-degree offset with tiny variance around it), so a plain
        # `residual.abs() > 2*std` flags 42/48 hours — confirmed via direct run of the
        # literal code. Re-anchoring every step at the previous actual reading keeps the
        # residual stationary (bounded drift-free noise around a small constant offset)
        # instead of an ever-growing open-loop error, so a real single-hour anomaly stands
        # out from the rest.
        tau = self._tau_hours or 8.0
        t_actual_arr = t_actual.values
        t_out_arr = t_outdoor.values
        t_ode = np.empty(len(timestamps))
        t_ode[0] = t_actual_arr[0]
        for i in range(1, len(timestamps)):
            t_ode[i] = t_actual_arr[i - 1] + (t_out_arr[i - 1] - t_actual_arr[i - 1]) / tau
        t_ode_series = pd.Series(t_ode, index=timestamps)

        residual = t_actual - t_ode_series

        passive_df = pd.DataFrame(
            {
                "timestamp": timestamps,
                "T_outdoor": t_out_arr,
                "T_indoor": t_actual_arr,
                "hp_running": False,
                "dhw_tank_temp": np.nan,
            }
        )
        passive_idx = _find_passive_windows(passive_df, min_delta_t=0.0, min_hp_off_hours=1)
        sample = residual.iloc[passive_idx] if len(passive_idx) >= 5 else residual

        # Robust (median/MAD) spread rather than mean/std: with a single genuine
        # open-window event, that hour's residual IS the outlier a mean/std estimate is
        # not robust to — it inflates the mean and std enough to mask itself, especially
        # in small samples (confirmed: mean/std centering on this same one-step residual
        # still leaves flags.iloc[3] False in test_open_window_flags_large_residual).
        median = float(sample.median()) if len(sample) else 0.0
        mad = float((sample - median).abs().median()) if len(sample) else 0.0
        sigma = 1.4826 * mad

        if sigma <= 1e-9:
            return pd.Series(False, index=timestamps)

        return (residual - median).abs() > 2 * sigma

    def calibrate(
        self,
        energy_df: pd.DataFrame,
        weather_df: pd.DataFrame,
        dhw_df: pd.DataFrame | None,
        holdout_cutoff: pd.Timestamp,
        heating_active_df: pd.DataFrame | None = None,
        ev_df: pd.DataFrame | None = None,
        away_df: pd.DataFrame | None = None,
    ) -> None:
        try:
            if self._calib_unread:
                self._load_calibration()
            q_base_el = self._calibrate_base_load(energy_df, away_df, ev_df, holdout_cutoff)
            if q_base_el is not None:
                self._calib["Q_base_el"] = q_base_el

            q_dhw_daily = self._calibrate_dhw_daily(energy_df, self._calib["Q_base_el"], holdout_cutoff)
            if q_dhw_daily is not None:
                self._calib["Q_dhw_daily"] = q_dhw_daily

            ua_dhw = self._calibrate_ua_dhw(dhw_df, weather_df, heating_active_df, holdout_cutoff)
            if ua_dhw is not None:
                self._calib["UA_dhw"] = ua_dhw

            self._calib["calibrated_at"] = pd.Timestamp.now().isoformat()
            self._save_calibration()

            with self._schedule_lock:
                if self._schedule_unread:
                    self._load_schedule()
                if dhw_df is not None and not dhw_df.empty:
                    inferred = self._infer_dhw_schedule(dhw_df)
                    if inferred is not None:
                        if not self._check_legionella_stability(
                            inferred["legionella_dow"], inferred["legionella_hour"]
                        ):
                            inferred = {k: v for k, v in inferred.items() if not k.startswith("legionella")}
                        self._schedule.update(inferred)
                self._save_schedule()
        except Exception as e:
            _LOGGER.warning(f"Physics calibration failed: {e} — retaining previous/default parameters")

    def commit_dhw_schedule(self, override: dict) -> None:
        """Merge semantics into committed_override + append-only override_history (Goal 4).
        This is net-new code — the previous implementation was a flat replace. Never
        raises: a malformed entry logs a WARNING and is skipped, never corrupting the
        rest of the merge (R1 write-time validation contract)."""
        committed_at = dt.datetime.now(dt.UTC).isoformat()
        with self._schedule_lock:
            if self._schedule_unread:
                self._load_schedule()
            self._apply_commit(self._schedule, override, committed_at)
            if self._schedule_unread:
                self._pending_commits = (*self._pending_commits, (copy.deepcopy(override), committed_at))
            self._save_schedule()
        _LOGGER.info(f"DHW schedule committed: {override}")

    def _apply_commit(self, schedule: dict, override: dict, now_iso: str) -> None:
        """Merge *override* into committed_override and override_history of *schedule*."""
        if schedule.get("committed_override") is None:
            schedule["committed_override"] = {}
        committed = schedule["committed_override"]
        history = schedule.setdefault("override_history", [])

        for kind, value in override.items():
            if value is None:
                prior = committed.pop(kind, None)
                if prior is not None:
                    self._mark_history_cancelled(history, kind, prior[0], prior[1])
                continue
            if kind not in _VALID_OVERRIDE_KINDS:
                _LOGGER.warning(f"commit_dhw_schedule: unknown kind {kind!r} — skipping")
                continue
            if kind == "legionella":
                if not (isinstance(value, list | tuple) and len(value) == 2):
                    _LOGGER.warning(f"commit_dhw_schedule: malformed legionella value {value!r} — skipping")
                    continue
                date_str, hour = value
                target_c = schedule["T_legionella"]
            else:  # comfort_boost
                if not (isinstance(value, list | tuple) and len(value) == 3):
                    _LOGGER.warning(f"commit_dhw_schedule: malformed comfort_boost value {value!r} — skipping")
                    continue
                date_str, hour, target_c = value
                if not isinstance(target_c, int | float):
                    _LOGGER.warning(
                        f"commit_dhw_schedule: comfort_boost target_c {target_c!r} is not numeric — skipping"
                    )
                    continue
            if not _usable_override(date_str, hour, target_c):
                _LOGGER.warning(f"commit_dhw_schedule: unusable date, hour or target in {kind} {value!r} — skipping")
                continue

            committed[kind] = [date_str, hour] if kind == "legionella" else [date_str, hour, target_c]
            self._replace_or_append_history(history, kind, date_str, hour, float(target_c), now_iso)

        if not committed:
            schedule["committed_override"] = None

    @staticmethod
    def _mark_history_cancelled(history: list[dict], kind: str, date_str: str, hour: int) -> None:
        """Genuine remote cancellation (not self-expiry): mark the specific still-pending
        (kind, date, hour) entry cancelled rather than deleting it — keeps history
        append-only/auditable and correctly zero-deltas it in reconstruction (R2 fix)."""
        now_iso = dt.datetime.now(dt.UTC).isoformat()
        for entry in history:
            if (
                entry.get("cancelled_at") is None
                and entry.get("kind") == kind
                and entry.get("date") == date_str
                and entry.get("hour") == hour
            ):
                entry["cancelled_at"] = now_iso
                return

    @staticmethod
    def _replace_or_append_history(
        history: list[dict], kind: str, date_str: str, hour: int, target_c: float, committed_at: str
    ) -> None:
        """Last-write-wins dedup on (kind, date, hour) among non-cancelled entries (R1-#21)."""
        for entry in history:
            if (
                entry.get("cancelled_at") is None
                and entry.get("kind") == kind
                and entry.get("date") == date_str
                and entry.get("hour") == hour
            ):
                entry["target_c"] = target_c
                entry["committed_at"] = committed_at
                return
        history.append(
            {
                "kind": kind,
                "date": date_str,
                "hour": hour,
                "target_c": target_c,
                "committed_at": committed_at,
                "cancelled_at": None,
            }
        )
