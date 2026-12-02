"""#126 simulation: learned per-kind DHW cycle energy vs the physics override-hour leg.

    PYTHONPATH=apps:. <live-env python> -m backtest.experiments.cycle_energy data \
        --captures data/captures/predict --out data/backtest/cycle_energy_126.csv

Plan: docs/superpowers/plans/2026-12-02-126-learned-cycle-energy-simulation.md. Offline only; no app code changes.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

HIGH_TANK_C = 54.5
EV_KWH = 0.05
MIN_NEIGHBOURS = 5

_APPLIANCES = (
    "sub_spulmaschine_energy_consumption.csv",
    "sub_tumbler_energy_consumption.csv",
    "sub_waschmaschine_energy_consumption.csv",
)
_EV = "ev_se_one_ev_charger_192_168_1_128_total_energy.csv"
_TANK = "dhw_em_kermi_bridge_kermi_hot_water_temperature.csv"


def _hourly_csv(path: Path) -> pd.Series:
    df = pd.read_csv(path)
    s = pd.Series(
        pd.to_numeric(df.iloc[:, 1], errors="coerce").to_numpy(),
        index=pd.DatetimeIndex(pd.to_datetime(df.iloc[:, 0], format="mixed")),
    )
    return s[~s.index.duplicated(keep="last")].sort_index()


def load_target(data_dir: Path) -> tuple[pd.Series, pd.Series]:
    """Hourly appliance/EV-free consumption (hef's training target) and the EV-hour mask.

    consumption = import − export + solar + battery_discharge − battery_charge; `gross_kwh` alone is grid import.
    """
    data_dir = Path(data_dir)
    grid = _hourly_csv(data_dir / "energy_history.csv")
    idx = grid.index

    def flow(name: str) -> pd.Series:
        p = data_dir / name
        return _hourly_csv(p).reindex(idx).fillna(0.0) if p.exists() else pd.Series(0.0, index=idx)

    cons = (
        grid
        - flow("grid_export.csv")
        + flow("solar_production.csv")
        - flow("battery_charge.csv")
        + flow("battery_discharge.csv")
    )
    apps = sum((flow(n) for n in _APPLIANCES), pd.Series(0.0, index=idx))
    ev = flow(_EV)
    target = (cons - apps - ev).clip(lower=0.0)
    return target, ev > EV_KWH


def load_tank(data_dir: Path) -> pd.DataFrame:
    s = _hourly_csv(Path(data_dir) / _TANK)
    return pd.DataFrame({"timestamp": s.index, "buffer_temp": s.to_numpy()})


def high_days(tank: pd.DataFrame, extra: Iterable[pd.Timestamp] = ()) -> set[pd.Timestamp]:
    """Dates with a tank reading ≥ 54.5 °C (natural high reheats and overrides) plus `extra` dates."""
    ts = pd.to_datetime(tank["timestamp"])
    days = set(ts[tank["buffer_temp"].to_numpy() >= HIGH_TANK_C].dt.normalize())
    days.update(pd.Timestamp(t).normalize() for t in extra)
    return days


def excess(
    target: pd.Series,
    hours: pd.DatetimeIndex,
    excluded: set,
    ev: pd.Series,
    *,
    causal: bool,
    days: int = 10,
    asof: pd.Timestamp | None = None,
) -> pd.Series:
    """target[h] minus the median of the same hour on neighbouring days (±1..days, causal: −1..−days only).

    Neighbours on `excluded` dates, EV hours or missing target are skipped; NaN when fewer than 5 remain or
    target[h] itself is missing/an EV hour.
    """
    ks = range(-days, 0) if causal else [k for k in range(-days, days + 1) if k != 0]
    out = []
    for h in hours:
        y = target.get(h, np.nan)
        if pd.isna(y) or bool(ev.get(h, False)):
            out.append(np.nan)
            continue
        vals = []
        for k in ks:
            c = h + pd.Timedelta(days=k)
            if c.normalize() in excluded or bool(ev.get(c, False)):
                continue
            if asof is not None and c.normalize() + pd.Timedelta(days=1) > asof:
                continue  # neighbour day not complete before the predicting commit
            v = target.get(c, np.nan)
            if not pd.isna(v):
                vals.append(v)
        out.append(y - float(np.median(vals)) if len(vals) >= MIN_NEIGHBOURS else np.nan)
    return pd.Series(out, index=hours, dtype=float)


# --- commit episodes and walk-forward learner (Task 2) ------------------------------------------------------------

LOCAL_TZ = "Europe/Zurich"
OFFSETS = (0, 1, 2, 3)
SCORE_OFFSETS = (-1, 0, 1, 2, 3, 4)
MIN_CYCLES = 3
RECENT = 5
SHAPE_MIN_KWH = 0.3
_X = [f"x{k}" for k in OFFSETS]


def _local_to_utc(ts: pd.Timestamp) -> pd.Timestamp:
    return ts.tz_localize(LOCAL_TZ, ambiguous=True, nonexistent="shift_forward").tz_convert("UTC")


def _utc_to_local(ts: pd.Timestamp) -> pd.Timestamp:
    return ts.tz_convert(LOCAL_TZ).tz_localize(None)


def commit_table(history: list[dict], tank: pd.DataFrame) -> pd.DataFrame:
    """One row per well-formed, uncancelled override_history entry, in input order.

    final = last commit per (kind, date); verified = final and kept by ``verify_override_history`` with usable tank
    data (None = no tank data for the window); learn_kind = kind, or None for the lower-target partner of a
    same-window final pair of the other kind (one physical reheat, learned as the higher-target kind).
    """
    from energy_forecast.physics import _is_well_formed_override, _parse_committed_at, verify_override_history

    ver = verify_override_history(history, tank)
    kept = {(e["kind"], str(e["date"]), int(e["hour"]), str(e["committed_at"])) for e in ver.entries}
    t = pd.Series(tank["buffer_temp"].to_numpy(dtype=float), index=pd.DatetimeIndex(pd.to_datetime(tank["timestamp"])))
    t = t[~t.index.duplicated(keep="last")].sort_index()

    rows = []
    for e in history:
        if not isinstance(e, dict) or e.get("cancelled_at") is not None or not _is_well_formed_override(e):
            continue
        start = pd.Timestamp(f"{e['date']} {int(e['hour']):02d}:00")
        win = t.loc[start : start + pd.Timedelta(hours=3)].dropna()
        pre = t.get(start - pd.Timedelta(hours=1))
        usable = pre is not None and not pd.isna(pre) and len(win) >= 4
        rows.append(
            dict(
                kind=e["kind"],
                date=str(e["date"]),
                hour=int(e["hour"]),
                target_c=float(e["target_c"]),
                committed_at=_parse_committed_at(e),
                start=start,
                window_end_utc=_local_to_utc(start + pd.Timedelta(hours=len(OFFSETS))),
                key=(e["kind"], str(e["date"]), int(e["hour"]), str(e["committed_at"])),
                peak_c=float(win.max()) if len(win) else np.nan,
                tank_usable=usable,
            )
        )
    ct = pd.DataFrame(rows)
    if ct.empty:
        return ct
    last = ct.groupby(["kind", "date"]).committed_at.transform("max")
    ct["final"] = ct.committed_at == last
    ct["verified"] = [
        (bool(k in kept) if u else None) if f else None
        for k, u, f in zip(ct.key, ct.tank_usable, ct.final, strict=True)
    ]
    ct["learn_kind"] = ct.kind.astype(object)
    fin = ct[ct.final]
    for i, r in fin.iterrows():
        other = fin[
            (fin.kind != r.kind) & (fin.date == r.date) & ((fin.start - r.start).abs() <= pd.Timedelta(hours=3))
        ]
        if len(other) and other.target_c.max() > r.target_c:
            ct.at[i, "learn_kind"] = None
    return ct.drop(columns=["key", "tank_usable"])


def learn_profile(samples: pd.DataFrame, *, recent: int | None = None, one_hour: bool = False) -> np.ndarray | None:
    """total × shape: total = median of window sums (≥ 0), shape = mean of per-sample profiles (clipped ≥ 0,
    normalised) over samples above 0.3 kWh, else all at offset 0. None below MIN_CYCLES samples."""
    x = samples[_X].dropna()
    if recent is not None:
        x = x.tail(recent)
    if len(x) < MIN_CYCLES:
        return None
    total = max(0.0, float(np.median(x.sum(axis=1))))
    shape = np.zeros(len(OFFSETS))
    shape[0] = 1.0
    if not one_hour:
        pos = x.clip(lower=0.0)
        pos = pos[x.sum(axis=1) > SHAPE_MIN_KWH]
        pos = pos[pos.sum(axis=1) > 0]
        if len(pos):
            shape = (pos.div(pos.sum(axis=1), axis=0)).mean().to_numpy()
    return total * shape


def sample_excess(row, target: pd.Series, ev: pd.Series, excluded: set, asof_local: pd.Timestamp) -> np.ndarray:
    hours = pd.DatetimeIndex([row.start + pd.Timedelta(hours=k) for k in OFFSETS])
    return excess(target, hours, excluded, ev, causal=False, asof=asof_local).to_numpy()


_SAMPLE_CACHE: dict = {}


def arm_corrections(row, commits: pd.DataFrame, target, ev, excluded: set, physics_kwh: float) -> dict[str, np.ndarray]:
    """The six arms of the plan's Arms table for one commit, learned only from samples known at row.committed_at."""
    phys = np.array([physics_kwh, 0.0, 0.0, 0.0])
    out = {"none": np.zeros(len(OFFSETS)), "physics": phys}
    pool = commits[
        commits.final & (commits.learn_kind == row.kind) & (commits.window_end_utc < row.committed_at)
    ].sort_values("committed_at")
    asof = _utc_to_local(row.committed_at)
    xs = []
    for r in pool.itertuples():
        key = (r.kind, r.date, r.hour, r.committed_at, asof, id(target))
        if key not in _SAMPLE_CACHE:
            _SAMPLE_CACHE[key] = sample_excess(r, target, ev, excluded, asof)
        xs.append(_SAMPLE_CACHE[key])
    x = pd.DataFrame(xs, columns=_X) if xs else pd.DataFrame(columns=_X, dtype=float)
    x["verified"] = pool.verified.to_numpy() if len(pool) else []
    ver = x[x.verified.eq(True)]
    known = x[x.verified.notna()]
    for name, src, kw in (
        ("learned", ver, {}),
        ("learned_recent", ver, {"recent": RECENT}),
        ("learned_1h", ver, {"one_hour": True}),
        ("learned_commit", known, {}),
    ):
        p = learn_profile(src, **kw)
        out[name] = phys.copy() if p is None else p
    return out


def combine_corrections(pending: list[tuple[float, pd.Timestamp, np.ndarray]]) -> pd.Series:
    """One correction per hour: where windows of pending commits overlap, the higher-target commit's value wins."""
    best: dict[pd.Timestamp, tuple[float, float]] = {}
    for target_c, start, corr in pending:
        for k, v in zip(OFFSETS, corr, strict=True):
            h = start + pd.Timedelta(hours=k)
            if h not in best or target_c > best[h][0]:
                best[h] = (target_c, float(v))
    return pd.Series({h: v for h, (_, v) in best.items()}, dtype=float).sort_index()
