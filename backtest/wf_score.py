"""Score walk-forward rows on the metrics the consumer cares about: 3 h blocks, daily totals, intervals, swing.

Hourly MAE is reported but is not the primary number: it rewards under-forecasting (scaling a forecast by 0.8
improved hourly MAE by 6 % while pushing daily bias to -2.5 kWh/day in the 2026-11-13 audit), and
ha-energy-manager consumes 3 h block energy with block P10/P90.

Typical use::

    rows = pd.concat(pd.read_pickle(p) for p in Path("data/backtest/wf").glob("wf_*.pkl"))
    rows = attach_actuals(rows, frame.actuals(), daily_temp)
    table = day_table(add_naive(day_ahead(rows)))
    print(summarize(table)); print(paired(table, "droptp"))

Count an effect only when its CI excludes 0 *and* it is larger than the ``jit`` arm's distance from ``base``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

COLD_C = 10.0
MIN_DAY_HOURS = 22
NAIVE_DAYS = range(2, 9)  # same hour on days -2..-8: causal for a forecast issued a day ahead


def naive_same_hour_mean(actual: pd.Series) -> pd.Series:
    """Mean of the same hour on days -2..-8 (NaN-skipping), on *actual*'s own index."""
    grid = actual.reindex(pd.date_range(actual.index.min(), actual.index.max(), freq="h"))
    stacked = pd.concat([grid.shift(24 * k) for k in NAIVE_DAYS], axis=1)
    return stacked.mean(axis=1).reindex(actual.index)


def attach_actuals(rows: pd.DataFrame, actual: pd.Series, daily_temp: pd.Series | None = None) -> pd.DataFrame:
    """Add ``y``, ``naive``, ``day`` and, with *daily_temp* (indexed by day), ``cold``."""
    out = rows.copy()
    out["y"] = actual.reindex(out["ts"]).to_numpy()
    out["naive"] = naive_same_hour_mean(actual).reindex(out["ts"]).to_numpy()
    out["day"] = out["ts"].dt.normalize()
    out["cold"] = out["day"].map(daily_temp) <= COLD_C if daily_temp is not None else False
    return out


def day_ahead(rows: pd.DataFrame, min_lead: int = 24) -> pd.DataFrame:
    """Per (arm, target hour) the newest forecast with at least *min_lead* hours of lead."""
    x = rows[rows["lead"] >= min_lead].sort_values("lead")
    return x.drop_duplicates(["arm", "ts"], keep="first")


def add_naive(rows: pd.DataFrame, ref: str = "base") -> pd.DataFrame:
    """Append a ``naive`` pseudo-arm on the reference arm's target hours."""
    n = rows[rows["arm"] == ref].copy()
    n["p50"], n["arm"] = n["naive"], "naive"
    for col in ("lo", "hi"):
        if col in n:
            n[col] = np.nan
    return pd.concat([rows, n], ignore_index=True)


def _block_mae(x: pd.DataFrame, hours: int) -> pd.Series:
    block = x["ts"].dt.floor(f"{hours}h")
    g = x.groupby(["arm", "day", block])["e"].agg(["sum", "size"])
    return g[g["size"] == hours]["sum"].abs().groupby(level=[0, 1]).mean()


def day_table(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per (arm, day) with at least ``MIN_DAY_HOURS`` scored hours.

    ``mae`` kWh/h, ``mae3`` / ``mae6`` mean abs error of complete 3 h / 6 h block totals (kWh), ``bias`` signed
    daily error (kWh), ``cover`` share of hours inside lo..hi, ``width`` mean hi - lo.
    """
    x = rows.dropna(subset=["y", "p50"]).copy()
    x["e"] = x["p50"] - x["y"]
    g = x.groupby(["arm", "day"])
    out = g.agg(n=("e", "size"), mae=("e", lambda s: s.abs().mean()), bias=("e", "sum"), y=("y", "sum"))
    out["cold"] = g["cold"].first() if "cold" in x else False
    out["mae3"] = _block_mae(x, 3)
    out["mae6"] = _block_mae(x, 6)
    if "lo" in x and x["lo"].notna().any():
        x["inside"] = (x["y"] >= x["lo"]) & (x["y"] <= x["hi"])
        has = x["lo"].notna()
        out["cover"] = x[has].groupby(["arm", "day"])["inside"].mean()
        out["width"] = (x["hi"] - x["lo"])[has].groupby([x["arm"], x["day"]]).mean()
    return out[out["n"] >= MIN_DAY_HOURS]


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    """Per arm: days, hourly / 3 h / 6 h MAE, mean abs daily error, bias, cold-day bias (kWh and % of load)."""
    g = table.groupby(level="arm")
    out = g.agg(
        days=("mae", "size"),
        mae=("mae", "mean"),
        mae3=("mae3", "mean"),
        mae6=("mae6", "mean"),
        daily_abs=("bias", lambda v: v.abs().mean()),
        bias=("bias", "mean"),
    )
    for col in ("cover", "width"):
        if col in table:
            out[col] = g[col].mean()
    cold = table[table["cold"].astype(bool)]
    cg = cold.groupby(level="arm")
    out["cold_days"] = cg["bias"].size()
    out["cold_bias"] = cg["bias"].mean()
    out["cold_bias_pct"] = 100 * cg["bias"].sum() / cg["y"].sum()
    return out


def cold_gate(summary_row: pd.Series, low_pct: float = -12.0, high_pct: float = 6.0, min_days: int = 14) -> str:
    """ROADMAP #118: PASS / FAIL on the pooled cold-day bias in % of load; INCONCLUSIVE below *min_days*."""
    days = summary_row.get("cold_days")
    if pd.isna(days) or days < min_days:
        return "INCONCLUSIVE"
    return "PASS" if low_pct <= summary_row["cold_bias_pct"] <= high_pct else "FAIL"


def paired(table: pd.DataFrame, arm: str, ref: str = "base", metric: str = "mae", n_boot: int = 2000, seed: int = 0):
    """Relative change of *metric* for *arm* against *ref* in %, with an ISO-week block-bootstrap 95 % CI.

    ``metric`` may be any ``day_table`` column or ``abs_bias``. Negative is better. Returns None without overlap.
    """

    def values(name):
        t = table.xs(name, level="arm")
        return t["bias"].abs() if metric == "abs_bias" else t[metric]

    j = pd.concat([values(arm).rename("a"), values(ref).rename("b")], axis=1).dropna()
    if j.empty:
        return None
    diff = j["a"] - j["b"]
    week = [f"{d.isocalendar()[0]}-{d.isocalendar()[1]}" for d in j.index]
    d_sum, b_sum = diff.groupby(week).sum().to_numpy(), j["b"].groupby(week).sum().to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(d_sum), (n_boot, len(d_sum)))
    rel = 100 * d_sum[idx].sum(axis=1) / b_sum[idx].sum(axis=1)
    return dict(
        arm=arm,
        metric=metric,
        days=len(diff),
        pct=float(100 * diff.sum() / j["b"].sum()),
        lo=float(np.percentile(rel, 2.5)),
        hi=float(np.percentile(rel, 97.5)),
        worse_days=int((diff > 0).sum()),
    )


def shadow_verdict(
    table: pd.DataFrame,
    swing: pd.DataFrame,
    arm: str,
    ref: str = "base",
    ni_pct: float = 2.0,
    swing_drop_pct: float = 25.0,
) -> dict:
    """ROADMAP #120 shadow criteria for *arm* against *ref* (``cold_bias`` compares absolute values).

    PASS needs hourly and 3 h MAE non-inferior at *ni_pct* %, the next-day swing (``range``) at least
    *swing_drop_pct* % lower, and a cold-day bias no larger in magnitude. A check that cannot be computed
    (no overlap, no cold days, missing arm) is None and makes the verdict INCONCLUSIVE.
    """

    def _pct(metric: str) -> float | None:
        try:
            res = paired(table, arm, ref, metric)
        except KeyError:
            return None
        return None if res is None else res["pct"]

    mae_pct, mae3_pct = _pct("mae"), _pct("mae3")
    swing_pct = None
    if arm in swing.index and ref in swing.index and swing.loc[ref, "range"]:
        swing_pct = float(100 * (swing.loc[arm, "range"] / swing.loc[ref, "range"] - 1))
    summary = summarize(table)
    cold_arm = cold_ref = None
    if arm in summary.index and ref in summary.index:
        a, r = summary.loc[arm, "cold_bias"], summary.loc[ref, "cold_bias"]
        if not (pd.isna(a) or pd.isna(r)):
            cold_arm, cold_ref = float(a), float(r)
    checks = {
        "mae": None if mae_pct is None else mae_pct <= ni_pct,
        "mae3": None if mae3_pct is None else mae3_pct <= ni_pct,
        "swing": None if swing_pct is None else swing_pct <= -swing_drop_pct,
        "cold_bias": None if cold_arm is None else abs(cold_arm) <= abs(cold_ref),
    }
    if any(v is None for v in checks.values()):
        verdict = "INCONCLUSIVE"
    else:
        verdict = "PASS" if all(checks.values()) else "FAIL"
    return dict(
        mae_pct=mae_pct,
        mae3_pct=mae3_pct,
        swing_pct=swing_pct,
        cold_bias_arm=cold_arm,
        cold_bias_ref=cold_ref,
        checks=checks,
        verdict=verdict,
    )


def candidate_verdict(
    table: pd.DataFrame, swing: pd.DataFrame, daily_temp: pd.Series, arm: str, ref: str = "base"
) -> dict:
    """Pre-registered cold-bias criteria for *arm* against *ref* (2026-11-25, owner-approved; do not tune).

    Over the days both arms scored: |mean bias| on days <= 6 degC at least 30 % lower, on days 6-10 degC at most
    0.5 kWh/day higher, 3 h-block MAE at most 2 % worse, next-day swing (``range``) at most 10 % higher. Fewer than
    14 days or 5 days <= 6 degC, or a check that cannot be computed, is INCONCLUSIVE. The caller filters the dates.
    """
    eps = 1e-9
    out: dict = dict(days=0, n_le6=0, bias6_pct=None, bias610_delta=None, mae3_pct=None, swing_pct=None)
    arms = table.index.get_level_values("arm")
    if arm in arms and ref in arms:
        a, r = table.xs(arm, level="arm"), table.xs(ref, level="arm")
        common = a.index.intersection(r.index)
        a, r = a.loc[common], r.loc[common]
        temp = daily_temp.reindex(common).to_numpy()
        le6, mid = temp <= 6, (temp > 6) & (temp <= 10)
        out["days"], out["n_le6"] = len(common), int(le6.sum())
        if le6.any() and r["bias"][le6].mean() != 0:
            out["bias6_pct"] = float(100 * (abs(a["bias"][le6].mean()) / abs(r["bias"][le6].mean()) - 1))
        if mid.any():
            out["bias610_delta"] = float(abs(a["bias"][mid].mean()) - abs(r["bias"][mid].mean()))
        res = paired(table, arm, ref, "mae3")
        out["mae3_pct"] = None if res is None else float(res["pct"])
    if arm in swing.index and ref in swing.index and swing.loc[ref, "range"]:
        out["swing_pct"] = float(100 * (swing.loc[arm, "range"] / swing.loc[ref, "range"] - 1))
    limits = {"bias6": ("bias6_pct", -30.0), "bias610": ("bias610_delta", 0.5), "mae3": ("mae3_pct", 2.0)}
    limits["swing"] = ("swing_pct", 10.0)
    checks = {name: None if out[key] is None else out[key] <= limit + eps for name, (key, limit) in limits.items()}
    if out["days"] < 14 or out["n_le6"] < 5 or any(v is None for v in checks.values()):
        verdict = "INCONCLUSIVE"
    else:
        verdict = "PASS" if all(checks.values()) else "FAIL"
    return dict(**out, checks=checks, verdict=verdict)


def next_day_swing(rows: pd.DataFrame) -> pd.DataFrame:
    """Per arm: how much the next-day total moves across the previous day's origins (kWh).

    ``step`` = mean abs change between consecutive origins, ``range`` = mean max - min, ``range_p90`` its 90th
    percentile. Only origins that cover all 24 hours of the next day count.
    """
    x = rows[rows["ts"].dt.normalize() == rows["origin"].dt.normalize() + pd.Timedelta(days=1)]
    tot = x.groupby(["arm", x["ts"].dt.normalize().rename("day"), "origin"])["p50"].agg(["sum", "size"])
    tot = tot[tot["size"] == 24]["sum"]
    per_day = tot.groupby(level=["arm", "day"])
    step = per_day.apply(lambda s: s.diff().abs().mean())
    rng = per_day.apply(lambda s: s.max() - s.min())
    return pd.DataFrame(
        {
            "step": step.groupby(level="arm").mean(),
            "range": rng.groupby(level="arm").mean(),
            "range_p90": rng.groupby(level="arm").quantile(0.9),
        }
    )


def coverage_by_lead(rows: pd.DataFrame, arm: str = "base", edges=(-1, 0, 2, 5, 11, 23, 35, 47)) -> pd.DataFrame:
    """Hourly MAE, bias and lo..hi coverage of one arm by lead bucket."""
    x = rows[(rows["arm"] == arm)].dropna(subset=["y", "lo", "hi"]).copy()
    x["e"] = x["p50"] - x["y"]
    x["inside"], x["below"], x["above"] = (x["y"] >= x["lo"]) & (x["y"] <= x["hi"]), x["y"] < x["lo"], x["y"] > x["hi"]
    bucket = pd.cut(x["lead"], list(edges))
    return x.groupby(bucket, observed=True).agg(
        n=("e", "size"),
        mae=("e", lambda s: s.abs().mean()),
        bias=("e", "mean"),
        cover=("inside", "mean"),
        below=("below", "mean"),
        above=("above", "mean"),
    )


# ── EM decision rule (owner-approved 2026-12-01) ────────────────────────────────────────────────────────────────
# ha-energy-manager reads hef only as 3 h blocks (price timing splits a block evenly into hours; next_1h is only
# logged), and its decisions add errors up over two windows: the daytime solar surplus (price-timing dawn plan,
# EV planner, appliance scheduler, balancing window, peak-shave guard) and the night drain to sunrise (balancing
# deferral headroom, backup reserve). A forecast whose daily total is right because the day is under and the night
# over misleads both. So arms are judged on window errors of the two runs EM decides on, not on hourly MAE or daily
# bias; daily bias stays as the #118 guardrail.

EM_DAY = (9, 18)  # daytime surplus window [09, 18) local; the night window is [18, 09)
EM_CONTEXTS = {6: "today@06", 18: "tomorrow@18"}  # origin hour -> decision: dawn plan / evening deferral
EM_METRICS = ("day_abs", "night_abs", "mae3")


def _next_at(origin: pd.Timestamp, hour: int) -> pd.Timestamp:
    at = origin.normalize() + pd.Timedelta(hours=hour)
    return at if at >= origin else at + pd.Timedelta(days=1)


def em_windows(rows: pd.DataFrame, contexts: dict[int, str] = EM_CONTEXTS) -> pd.DataFrame:
    """One row per (arm, origin) of a decision run: signed error of the next full day and night window (kWh),
    3 h-block MAE over both, and the share of those blocks whose actual exceeds the summed hourly ``hi``.

    The 06 h run is scored on today 09-18 h and the night after it, the 18 h run on tonight 18-09 h and tomorrow
    09-18 h. Windows with a missing actual or forecast hour are dropped. The block P90 is the sum of hourly upper
    bounds, an approximation of the block band hef publishes. Needs ``attach_actuals`` first.
    """
    d0, d1 = EM_DAY
    x = rows.dropna(subset=["y", "p50"])
    x = x[x["origin"].dt.hour.isin(list(contexts)) & (x["origin"] == x["origin"].dt.floor("h"))]
    out = []
    for (arm, origin), g in x.groupby(["arm", "origin"], sort=False):
        day = pd.date_range(_next_at(origin, d0), periods=d1 - d0, freq="h")
        night = pd.date_range(_next_at(origin, d1), periods=24 - (d1 - d0), freq="h")
        s = g.drop_duplicates("ts").set_index("ts")
        hours = day.union(night)
        if not hours.isin(s.index).all():
            continue
        s = s.loc[hours]
        e = s["p50"] - s["y"]
        block = s.index.floor("3h")
        b_err = e.groupby(block).sum()
        p90 = np.nan
        if "hi" in s and s["hi"].notna().all():
            p90 = float((s["y"].groupby(block).sum() > s["hi"].groupby(block).sum()).mean())
        out.append(
            dict(
                context=contexts[origin.hour],
                arm=arm,
                origin=origin,
                day=origin.normalize(),
                day_start=day[0],
                night_start=night[0],
                day_err=float(e.loc[day].sum()),
                night_err=float(e.loc[night].sum()),
                mae3=float(b_err.abs().mean()),
                p90_exceed=p90,
            )
        )
    cols = ["context", "arm", "origin", "day", "day_start", "night_start", "day_err", "night_err", "mae3"]
    win = pd.DataFrame(out, columns=[*cols, "p90_exceed"])
    win["day_abs"], win["night_abs"] = win["day_err"].abs(), win["night_err"].abs()
    return win


def em_summary(win: pd.DataFrame) -> pd.DataFrame:
    """Per (context, arm): windows, signed and absolute day / night error (kWh), 3 h MAE, block P90 exceedance."""
    return win.groupby(["context", "arm"]).agg(
        n=("mae3", "size"),
        day_bias=("day_err", "mean"),
        day_abs=("day_abs", "mean"),
        night_bias=("night_err", "mean"),
        night_abs=("night_abs", "mean"),
        mae3=("mae3", "mean"),
        p90_exceed=("p90_exceed", "mean"),
    )


def _gate_distance(pct: float, low: float, high: float) -> float:
    return max(low - pct, pct - high, 0.0)


def em_verdict(
    win: pd.DataFrame,
    table: pd.DataFrame,
    swing: pd.DataFrame,
    arm: str,
    ref: str = "base",
    noise: str = "s1",
    ni_pct: float = 3.0,
    ni_abs: float = 0.2,
    p90_max: float = 0.15,
    min_days: int = 14,
    gate: tuple[float, float] = (-12.0, 6.0),
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """EM decision rule for *arm* against *ref* (owner-approved 2026-12-01; do not tune after seeing results).

    Per context (``today@06``, ``tomorrow@18``) and metric (day-window |error|, night-window |error|, 3 h MAE), on
    the windows *arm*, *ref* and *noise* all scored:

    - non-inferior: mean(arm) - mean(ref) <= max(*ni_pct* % of mean(ref), *ni_abs* kWh, |mean(noise) - mean(ref)|),
      so the seed noise counts in both directions (amended 2026-12-01, before the 14-day reading);
    - better: the difference is negative, larger than |mean(noise) - mean(ref)| and its day-bootstrap 95 % CI
      lies below 0.

    PASS needs every metric non-inferior, at least one better, and the guardrails: block P90 exceedance <= *p90_max*
    in each context; the #118 bias inside *gate* or at most half of *ref*'s distance from it (pooled over cold days
    when there are >= 5, else over all days); next-day swing ``range`` not above *ref*'s. Fewer than *min_days*
    origin days in a context, a missing noise arm, or a check that cannot be computed is INCONCLUSIVE. ``score`` is
    the arm's mean day + night |error| summed over contexts: the kWh the battery plan gets wrong, for ranking.
    """
    checks: dict[str, bool | None] = {}
    metrics: dict[str, dict] = {}
    days: dict[str, int] = {}
    score = 0.0
    rng = np.random.default_rng(seed)
    for context, w in win.groupby("context"):
        w = w.set_index(["arm", "origin"])
        present = set(w.index.get_level_values("arm"))
        if arm not in present or ref not in present:
            days[context] = 0
            continue
        a_all, r_all = w.xs(arm, level="arm"), w.xs(ref, level="arm")
        common = a_all.index.intersection(r_all.index)
        n_all = w.xs(noise, level="arm") if noise in present else None
        if n_all is not None:
            common = common.intersection(n_all.index)
        days[context] = int(common.normalize().nunique())
        a, r = a_all.loc[common], r_all.loc[common]
        nz = None if n_all is None else n_all.loc[common]
        score += float((a["day_abs"] + a["night_abs"]).mean()) if len(a) else np.nan
        for m in EM_METRICS:
            diff = (a[m] - r[m]).groupby(common.normalize()).mean()
            if diff.empty:
                checks[f"{context}:{m}:noninf"] = checks[f"{context}:{m}:better"] = None
                continue
            d, ref_mean = float(diff.mean()), float(r[m].mean())
            idx = rng.integers(0, len(diff), (n_boot, len(diff)))
            ci_hi = float(np.percentile(diff.to_numpy()[idx].mean(axis=1), 97.5))
            noise_d = None if nz is None else abs(float(nz[m].mean()) - ref_mean)
            margin = max(ni_pct / 100 * ref_mean, ni_abs, noise_d or 0.0)
            checks[f"{context}:{m}:noninf"] = d <= margin + 1e-9
            checks[f"{context}:{m}:better"] = None if noise_d is None else bool(d < 0 and -d > noise_d and ci_hi < 0)
            metrics[f"{context}:{m}"] = dict(
                arm=float(a[m].mean()), ref=ref_mean, diff=d, ci_hi=ci_hi, noise=noise_d, margin=margin
            )
        p90 = a["p90_exceed"].mean()
        checks[f"{context}:p90"] = None if pd.isna(p90) else bool(p90 <= p90_max)

    summary = summarize(table)
    gate_pct = {}
    for name in (arm, ref):
        if name not in summary.index:
            continue
        row = summary.loc[name]
        cold = not pd.isna(row["cold_days"]) and row["cold_days"] >= 5
        if cold:
            gate_pct[name] = float(row["cold_bias_pct"])
        else:
            t = table.xs(name, level="arm")
            gate_pct[name] = float(100 * t["bias"].sum() / t["y"].sum())
    if arm in gate_pct and ref in gate_pct:
        da, dr = (_gate_distance(gate_pct[n], *gate) for n in (arm, ref))
        checks["cold_gate"] = bool(da == 0 or da <= 0.5 * dr)
    else:
        checks["cold_gate"] = None
    if arm in swing.index and ref in swing.index:
        checks["swing"] = bool(swing.loc[arm, "range"] <= swing.loc[ref, "range"] + 1e-9)
    else:
        checks["swing"] = None

    noninf = [v for k, v in checks.items() if k.endswith(":noninf")]
    better = [v for k, v in checks.items() if k.endswith(":better")]
    guards = [v for k, v in checks.items() if not k.endswith((":noninf", ":better"))]
    if not days or min(days.values()) < min_days or not noninf or any(v is None for v in (*noninf, *better, *guards)):
        verdict = "INCONCLUSIVE"
    else:
        verdict = "PASS" if all(noninf) and any(better) and all(guards) else "FAIL"
    return dict(arm=arm, days=days, score=score, gate_pct=gate_pct, metrics=metrics, checks=checks, verdict=verdict)
