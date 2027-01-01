"""Claims table behind the published findings: every number in a post is recomputed here from saved rows.

    PYTHONPATH=apps:. <live-env python> -m backtest.claims data/backtest data/blog/pretrained-ai

Reads finished walk-forward rows, never runs a model. Both arms are scored on the same (origin, target hour)
pairs. Rules for the wording and labels: docs/superpowers/specs/2026-12-23-findings-blog-design.md.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import em_score as es
from backtest import wf_score as ws
from backtest.experiments.chronos_baseline import ensemble

MIN_BLOCKS_CLEAR = 10
METRICS = ("mae3", "abs_bias", "bias", "mae")
N_BOOT, SEED = 20000, 1

_JAN = ("Jan-Apr 2026", "chronos/wf_chronos2_0107_0402.csv", "2026-01-15")
_NOV = ("Nov-Dec 2026", "chronos/wf_chronos2_1108_1215.csv", "2026-11-16")
# (window, chronos rows, first scored day), version, hef rows
COMPARISONS = (
    (_JAN, "before fix", "origin_known_fills_noharm/off/wf_base_0108_0331.pkl"),
    (_JAN, "after fix", "origin_known_fills_noharm/on/wf_base_0108_0331.pkl"),
    (_NOV, "before fix", "origin_known_fills_gate/off/wf_base_1110_1208.pkl"),
    (_NOV, "after fix", "origin_known_fills_gate/on/wf_base_1110_1208.pkl"),
)
# the pre-registered test of 2026-12-17: hef rows, noise-arm rows
REGISTERED = (
    (
        _JAN,
        "rescore_on_fills_0108_0331/base/wf_base_0108_0331.pkl",
        "rescore_on_fills_0108_0331/s1/wf_s1_0108_0331.pkl",
    ),
    (_NOV, "wf_two_tier_holdoutA/wf_base_1109_1213.pkl", "wf_two_tier_holdoutA/wf_jit_1109_1213.pkl"),
)


def wording(lo: float, hi: float, blocks: int) -> str:
    """How a post may describe a 95 % interval; few week blocks never earn "clear"."""
    if lo <= 0 <= hi:
        return "no clear difference"
    return "clear" if blocks >= MIN_BLOCKS_CLEAR else "suggestive"


def common_rows(base: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """Both arms, restricted to the (origin, target hour) pairs they share."""
    keys = base[["origin", "ts"]].merge(other[["origin", "ts"]], on=["origin", "ts"])
    return pd.concat([x.merge(keys, on=["origin", "ts"]) for x in (base, other)], ignore_index=True)


def registered_arms(base: pd.DataFrame, chronos2: pd.DataFrame, bolt: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The pre-registered challengers, each paired with *base*; ``ens`` is the hourly mean of base and chronos2."""
    arms = {"chronos2": chronos2, "bolt": bolt, "ens": ensemble(base, chronos2, "ens")}
    return {name: common_rows(base, rows) for name, rows in arms.items()}


def compare(
    rows: pd.DataFrame, actual: pd.Series, daily_temp: pd.Series, since: pd.Timestamp, arm: str = "chronos2"
) -> pd.DataFrame:
    """One row per metric: mean kWh of base, *arm* and naive, and *arm*'s change against base (positive = worse).

    ``days_dropped`` counts unscored days between the first and the last scored day.
    """
    scored = ws.attach_actuals(rows, actual, daily_temp)
    scored = scored[scored["day"] >= pd.Timestamp(since)]
    table = ws.day_table(ws.add_naive(ws.day_ahead(scored)))
    days = table.xs("base", level="arm").index.intersection(table.xs(arm, level="arm").index)
    span = (days.max() - days.min()).days + 1
    blocks = len({tuple(d.isocalendar())[:2] for d in days})

    def mean(name: str, metric: str) -> float:
        if name not in table.index.get_level_values("arm"):
            return np.nan
        t = table.xs(name, level="arm").reindex(days)
        # skipna=False: a day without a baseline must show as NaN, not shorten the mean
        return float((t["bias"].abs() if metric == "abs_bias" else t[metric]).mean(skipna=False))

    out = []
    for metric in METRICS:
        row = dict(metric=metric, days=len(days), days_dropped=span - len(days), blocks=blocks)
        row |= dict(base=mean("base", metric), arm=mean(arm, metric), naive=mean("naive", metric))
        if metric != "bias":
            p = ws.paired(table, arm, metric=metric, n_boot=N_BOOT, seed=SEED)
            row |= dict(pct=p["pct"], lo=p["lo"], hi=p["hi"], wording=wording(p["lo"], p["hi"], blocks))
        out.append(row)
    return pd.DataFrame(out)


def _read(path: Path, arm: str) -> pd.DataFrame:
    rows = pd.read_pickle(path) if path.suffix == ".pkl" else pd.read_csv(path, parse_dates=["ts", "origin", "cutoff"])
    return rows.assign(arm=arm)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m backtest.claims", description=__doc__.splitlines()[0])
    ap.add_argument("data", type=Path, help="data/backtest")
    ap.add_argument("out", type=Path)
    args = ap.parse_args(argv)
    inputs = pd.read_csv(args.data / "chronos/inputs.csv", parse_dates=["timestamp"]).set_index("timestamp")
    actual, daily_temp = inputs["target"], inputs["temp_c"].groupby(inputs.index.normalize()).mean()

    def table(rows: pd.DataFrame, since: str, arm: str, window: str, version: str, source: str) -> pd.DataFrame:
        t = compare(rows, actual, daily_temp, pd.Timestamp(since), arm)
        t.insert(0, "window", window)
        t.insert(1, "version", version)
        t.insert(2, "challenger", arm)
        return t.assign(label="exploratory", source=source)

    tables, verdicts = [], {}
    for (window, chronos, since), version, path in COMPARISONS:
        rows = common_rows(_read(args.data / path, "base"), _read(args.data / chronos, "chronos2"))
        tables.append(table(rows, since, "chronos2", window, version, f"{path} vs {chronos}"))
    for (window, chronos, since), path, noise in REGISTERED:
        base, c2 = _read(args.data / path, "base"), _read(args.data / chronos, "chronos2")
        bolt = _read(args.data / chronos.replace("chronos2", "bolt"), "bolt")
        arms = registered_arms(base, c2, bolt)
        tables += [table(r, since, a, window, "registered", f"{path} vs {a}") for a, r in arms.items()]
        everything = [base, _read(args.data / noise, "noise"), *(r[r["arm"] == a] for a, r in arms.items())]
        rows = pd.concat(everything, ignore_index=True)
        res = es.em_score_rows(rows, actual, daily_temp, pd.Timestamp(since), noise="noise")
        verdicts[window] = {v["arm"]: v["verdict"] for v in res["verdicts"]} or res["reason"]

    args.out.mkdir(parents=True, exist_ok=True)
    claims = pd.concat(tables, ignore_index=True)
    claims.to_csv(args.out / "claims.csv", index=False, float_format="%.4f")
    (args.out / "em_verdicts.json").write_text(json.dumps(verdicts, indent=1))
    print(claims.drop(columns=["source", "label"]).round(2).to_string(index=False))
    print(verdicts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
