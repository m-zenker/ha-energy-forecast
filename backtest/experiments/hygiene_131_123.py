"""Overnight simulation 2026-12-02: #131 battery-discharge cache repair and #123 training-data hygiene (items 1, 2).

Walk-forward on a retrain capture (``backtest.walkforward``) with extra arms, one process per arm:

    PYTHONPATH=apps:. /home/jovyan/my_envs/ha-energy-forecast-live/bin/python -m backtest.experiments.hygiene_131_123 \\
        data/captures --capture-id <id> --start 2026-10-01 --end 2026-12-01 --arms repair131 --out data/backtest/hyg

Arms (reference ``base``, noise floor ``jit``):

- ``repair131``  training target + the battery discharge the cache missed (HA hourly statistics minus cache where the
  difference is > 0.2 kWh, before 2026-10-17 — the #131 proposal). Needs ``data/correction_stats_131.csv``.
- ``keeplag``    #123 item 1: ``train()``'s final ``dropna`` ignores lag / rolling columns (LightGBM takes the NaN).
- ``keepall``    #123 item 1, wider: only the target must be present.
- ``base_live``  serve with live's 3-day weather tail (daily retrain): does the frozen-tail row shift matter at the
  live cadence?
- ``weekly`` / ``weekly_gap`` (from walkforward) and ``weekly_gapfix``: retrains stalled for a week, contiguous
  weather / live 3-day tail / live tail with time-based look-backs (weather reindexed to a full hourly range so
  row shifts are time shifts; the gap becomes NaN and is median-filled). ``weekly_gapfix`` patches
  ``_engineer_features`` process-wide, so run it in its own process.

Offline only: no HA contact, nothing deployed (``scripts/deploy.py`` does not upload ``backtest/``).
"""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from .. import walkforward as wf
from ..env import DATA_DIR, lgbm_seed

REPAIR_BEFORE = pd.Timestamp("2026-10-17")  # reset-aware counter fix deployed 2026-10-16 (alpha-25)
REPAIR_MIN_KWH = 0.2
STATS_CSV = "correction_stats_131.csv"
_LAG_MARKERS = ("lag_", "rolling_")


def discharge_repair(data_dir: Path = DATA_DIR) -> pd.Series:
    """kWh to add per hour: HA statistics minus cached battery discharge, > 0.2 kWh and before 2026-10-17."""
    st = pd.read_csv(data_dir / STATS_CSV, parse_dates=["timestamp"]).set_index("timestamp")["battery_discharge"]
    c = pd.read_csv(data_dir / "battery_discharge.csv")
    c["timestamp"] = pd.to_datetime(c["timestamp"], format="mixed")
    cache = c.groupby("timestamp")["kwh"].last()
    idx = st.index.union(cache.index)
    d = st.reindex(idx).fillna(0.0) - cache.reindex(idx).fillna(0.0)
    d = d[(d.abs() > REPAIR_MIN_KWH) & (d.index < REPAIR_BEFORE)]
    return d.rename("delta")


def apply_repair(energy_df: pd.DataFrame, delta: pd.Series) -> pd.DataFrame:
    """*energy_df* with *delta* added on matching hours (the correction is additive; clipped at 0 like live)."""
    out = energy_df.copy()
    add = pd.DatetimeIndex(pd.to_datetime(out["timestamp"])).map(delta).to_numpy(dtype=float, na_value=0.0)
    out["gross_kwh"] = (out["gross_kwh"] + add).clip(lower=0.0)
    return out


def repaired_actuals(actuals: pd.Series, delta: pd.Series) -> pd.Series:
    """Scoring truth with the repair applied (only Oct days before 10-17 change)."""
    return (actuals + delta.reindex(actuals.index).fillna(0.0)).clip(lower=0.0)


DROP_LOG: list[tuple[int, int]] = []  # (rows before, rows after) of train()'s final dropna, per retrain


@contextlib.contextmanager
def relaxed_dropna(keep: str):
    """During ``train()``: the final ``dropna(subset=feature_cols + ["gross_kwh"])`` ignores lag columns
    (``keep="lag"``) or every feature (``keep="all"``). Other ``dropna`` calls are untouched."""
    orig = pd.DataFrame.dropna

    def _dropna(self, *args, **kwargs):
        subset = kwargs.get("subset")
        if isinstance(subset, list) and "gross_kwh" in subset and len(subset) > 1:
            if keep == "all":
                kwargs["subset"] = ["gross_kwh"]
            else:
                kwargs["subset"] = [c for c in subset if not any(m in c for m in _LAG_MARKERS)]
            out = orig(self, *args, **kwargs)
            DROP_LOG.append((len(orig(self, subset=subset)), len(out)))
            return out
        return orig(self, *args, **kwargs)

    pd.DataFrame.dropna = _dropna
    try:
        yield
    finally:
        pd.DataFrame.dropna = orig


HEAD_HOURS = 336  # longest lag: the first 336 h of any history have NaN lag_336h


@contextlib.contextmanager
def split_dropna(part: str):
    """Decomposition of ``relaxed_dropna("lag")``: keep the extra NaN-lag rows only in the first
    ``HEAD_HOURS`` of the history (``part="head"``) or only outside it (``part="gap"``)."""
    orig = pd.DataFrame.dropna

    def _dropna(self, *args, **kwargs):
        subset = kwargs.get("subset")
        if isinstance(subset, list) and "gross_kwh" in subset and len(subset) > 1:
            strict = orig(self, *args, **kwargs)
            relaxed_kw = dict(kwargs, subset=[c for c in subset if not any(m in c for m in _LAG_MARKERS)])
            relaxed = orig(self, *args, **relaxed_kw)
            ts = pd.to_datetime(relaxed["timestamp"])
            head = ts < pd.to_datetime(self["timestamp"]).min() + pd.Timedelta(hours=HEAD_HOURS)
            extra = ~relaxed.index.isin(strict.index) & (head if part == "head" else ~head).to_numpy()
            out = relaxed[relaxed.index.isin(strict.index) | extra]
            DROP_LOG.append((len(strict), len(out)))
            return out
        return orig(self, *args, **kwargs)

    pd.DataFrame.dropna = _dropna
    try:
        yield
    finally:
        pd.DataFrame.dropna = orig


@contextlib.contextmanager
def strict_dropna_log():
    """Reference arm helper: record how many rows the live ``dropna`` keeps (no behaviour change)."""
    orig = pd.DataFrame.dropna

    def _dropna(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)
        subset = kwargs.get("subset")
        if isinstance(subset, list) and "gross_kwh" in subset and len(subset) > 1:
            DROP_LOG.append((len(self), len(out)))
        return out

    pd.DataFrame.dropna = _dropna
    try:
        yield
    finally:
        pd.DataFrame.dropna = orig


def install_time_based_lookbacks() -> None:
    """Process-wide: ``_engineer_features`` sees weather on a full hourly range (gaps -> NaN rows)."""
    from energy_forecast import model as m

    orig = m._engineer_features

    def _ef(df, weather_df, *args, **kwargs):
        w = weather_df.copy()
        w["timestamp"] = pd.to_datetime(w["timestamp"]).dt.floor("1h")
        w = w.drop_duplicates("timestamp", keep="last").set_index("timestamp").sort_index()
        full = pd.date_range(w.index.min(), w.index.max(), freq="h")
        w = w.reindex(full).rename_axis("timestamp").reset_index()
        return orig(df, w, *args, **kwargs)

    m._engineer_features = _ef


def register(data_dir: Path = DATA_DIR) -> None:
    cache: dict[str, pd.Series] = {}

    def delta() -> pd.Series:  # lazy: only the repair131 arm needs the statistics file
        if "d" not in cache:
            cache["d"] = discharge_repair(data_dir)
        return cache["d"]

    wf.ARMS.update(
        {
            "base_log": wf.WfArm("base_log", patch=strict_dropna_log),
            "repair131": wf.WfArm("repair131", energy_transform=lambda kw: apply_repair(kw["energy_df"], delta())),
            "keeplag": wf.WfArm("keeplag", patch=lambda: relaxed_dropna("lag")),
            "keepall": wf.WfArm("keepall", patch=lambda: relaxed_dropna("all")),
            "keeplag_head": wf.WfArm("keeplag_head", patch=lambda: split_dropna("head")),
            "keeplag_gap": wf.WfArm("keeplag_gap", patch=lambda: split_dropna("gap")),
            "s1": wf.WfArm("s1", patch=lambda: lgbm_seed(1)),
            "base_live": wf.WfArm("base_live", live_frame=True),
            "weekly_gapfix": wf.WfArm("weekly_gapfix", every_days=7, live_frame=True),
        }
    )
    wf.ARMS.update({a.name: a for a in cadence_arms()})


CADENCES = (2, 3, 4, 7)


def cadence_arms() -> list[wf.WfArm]:
    """``cad{N}p{K}``: retrain every N days, first periodic retrain K days after the initial one (K < N)."""
    return [wf.WfArm(f"cad{n}p{k}", every_days=n) for n in CADENCES for k in range(n)]


def phased_retrain_days(phase: int):
    """``walkforward.retrain_days`` with a phase: the initial retrain (day before *start*), then every N days from
    day ``start - 1 + phase``."""

    def _days(start: pd.Timestamp, end: pd.Timestamp, every_days: int) -> list[pd.Timestamp]:
        first = pd.Timestamp(start).normalize() - pd.Timedelta(days=1)
        days = pd.date_range(first, pd.Timestamp(end).normalize(), freq="D")
        return [d for i, d in enumerate(days) if i == 0 or (i >= phase and (i - phase) % every_days == 0)]

    return _days


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    data_dir = DATA_DIR
    if "--data-dir" in argv:  # ours, not walkforward's: lets the train worktree read the main tree's data/
        i = argv.index("--data-dir")
        data_dir = Path(argv[i + 1])
        del argv[i : i + 2]
    register(data_dir)
    if "weekly_gapfix" in argv:
        arms = argv[argv.index("--arms") + 1 :] if "--arms" in argv else []
        arms = arms[: next((i for i, a in enumerate(arms) if a.startswith("--")), len(arms))]
        if arms != ["weekly_gapfix"]:
            raise SystemExit("weekly_gapfix patches _engineer_features process-wide: run it alone")
        install_time_based_lookbacks()
    cad = [a for a in argv if a.startswith("cad") and "p" in a]
    if cad:
        if len(cad) != 1:
            raise SystemExit("cadence arms patch walkforward.retrain_days process-wide: run one per process")
        wf.retrain_days = phased_retrain_days(int(cad[0].split("p")[1]))
    rc = wf.main(argv)
    if DROP_LOG:
        before, after = zip(*DROP_LOG, strict=True)
        print(
            f"dropna rows: live rule keeps {sum(before)}, this arm keeps {sum(after)} over {len(DROP_LOG)} "
            f"retrains (last retrain {before[-1]} vs {after[-1]})"
        )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
