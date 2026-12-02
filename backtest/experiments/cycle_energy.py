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
                peak_off=int((win.idxmax() - start) / pd.Timedelta(hours=1)) if len(win) else -1,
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


# --- scoring, capture era and report (Task 3) ---------------------------------------------------------------------

FIX_UTC = pd.Timestamp("2026-11-19T00:00:00+00:00")  # EM/hef `clear` fix (hef alpha-44): phantom commits cancelled
PHYSICS_KWH = 1.03
PRIMARY = "learned"
MIN_EPISODES = 8
ARMS = ("none", "physics", "learned", "learned_recent", "learned_1h", "learned_commit")


def _corr_series(start: pd.Timestamp, corr: np.ndarray) -> pd.Series:
    return pd.Series(np.asarray(corr, dtype=float), index=[start + pd.Timedelta(hours=k) for k in OFFSETS])


def score_window(start: pd.Timestamp, truth: pd.Series, corr: pd.Series) -> dict:
    """Errors of `truth − corr` around a commit: 3 h clock blocks touching offsets −1..+4 (primary), the window sum
    and hourly MAE over offsets −1..+4. NaN when truth is missing at any of offsets 0..3."""
    nan = {"block_mae": np.nan, "sum_abs": np.nan, "hourly_mae": np.nan}
    core = [start + pd.Timedelta(hours=k) for k in OFFSETS]
    if any(pd.isna(truth.get(h, np.nan)) for h in core):
        return nan
    win = [start + pd.Timedelta(hours=k) for k in SCORE_OFFSETS]

    def err(h):
        y = truth.get(h, np.nan)
        return np.nan if pd.isna(y) else float(y) - float(corr.get(h, 0.0))

    e_win = np.array([err(h) for h in win])
    blocks = sorted({h.floor("D") + pd.Timedelta(hours=3 * (h.hour // 3)) for h in win})
    b_err = [np.nansum([err(b + pd.Timedelta(hours=k)) for k in range(3)]) for b in blocks]
    return {
        "block_mae": float(np.mean(np.abs(b_err))),
        "sum_abs": float(abs(np.nansum(e_win))),
        "hourly_mae": float(np.nanmean(np.abs(e_win))),
    }


def sign_test(diffs: np.ndarray) -> float:
    """Exact one-sided binomial p-value for 'negative more often than chance' (ties dropped)."""
    from math import comb

    d = np.asarray(diffs, dtype=float)
    d = d[~np.isnan(d) & (d != 0)]
    n, k = len(d), int((d < 0).sum())
    if n == 0:
        return 1.0
    return sum(comb(n, j) for j in range(k, n + 1)) / 2**n


def paired_bootstrap(diff: pd.Series, groups: pd.Series, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of `diff` and a 95 % percentile CI resampling whole `groups` (episodes) with replacement."""
    d = pd.DataFrame({"d": np.asarray(diff, dtype=float), "g": np.asarray(groups)}).dropna()
    if d.empty:
        return np.nan, np.nan, np.nan
    by = {g: v.to_numpy() for g, v in d.groupby("g").d}
    keys = list(by)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n):
        pick = rng.integers(0, len(keys), len(keys))
        means.append(np.concatenate([by[keys[i]] for i in pick]).mean())
    return float(d.d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _block_hours(start: pd.Timestamp) -> pd.DatetimeIndex:
    lo = start - pd.Timedelta(hours=1)
    lo = lo.floor("D") + pd.Timedelta(hours=3 * (lo.hour // 3))
    hi = start + pd.Timedelta(hours=4)
    hi = hi.floor("D") + pd.Timedelta(hours=3 * (hi.hour // 3) + 2)
    return pd.date_range(lo, hi, freq="h")


def _excluded(ct: pd.DataFrame, tank: pd.DataFrame) -> set:
    ran = ct[ct.verified.eq(True)].start if len(ct) else []
    return high_days(tank, ran)


def run_proxy(
    history: list[dict], target: pd.Series, ev: pd.Series, tank: pd.DataFrame, physics_kwh: float = PHYSICS_KWH
):
    """Score every commit (pair partners excepted) for every arm against the symmetric neighbour-day excess."""
    ct = commit_table(history, tank)
    excluded = _excluded(ct, tank)
    rows = []
    for r in ct.itertuples():
        if r.learn_kind is None:
            continue
        truth = excess(target, _block_hours(r.start), excluded, ev, causal=False)
        arms = arm_corrections(r, ct, target, ev, excluded, physics_kwh)
        in_e = bool((r.final and r.verified is True) or r.committed_at >= FIX_UTC)
        for arm in ARMS:
            sc = score_window(r.start, truth, _corr_series(r.start, arms[arm]))
            rows.append(
                dict(
                    kind=r.kind,
                    date=r.date,
                    hour=r.hour,
                    target_c=r.target_c,
                    committed_at=r.committed_at,
                    final=r.final,
                    verified=r.verified,
                    peak_c=r.peak_c,
                    peak_off=r.peak_off,
                    in_E=in_e,
                    post_fix=r.committed_at >= FIX_UTC,
                    arm=arm,
                    corr_sum=float(np.sum(arms[arm])),
                    **sc,
                )
            )
    return pd.DataFrame(rows)


def capture_rows(captures_dir: Path, actuals: pd.Series, history: list[dict], target, ev, tank) -> pd.DataFrame:
    """Capture era: arm forecast = captured model output + arm correction (one per hour, higher target wins);
    `physics` = the captured live correction at the committed hour (#122 trim = live behaviour)."""
    import gzip
    import pickle

    ct = commit_table(history, tank)
    excluded = _excluded(ct, tank)
    out = []
    for p in sorted(Path(captures_dir).glob("*.pkl.gz")):
        try:
            d = pickle.load(gzip.open(p))
        except Exception:  # noqa: BLE001
            continue
        pm, mp, pp = d.get("physics_model"), d.get("model_predictions"), d.get("published_predictions")
        if pm is None or mp is None or pp is None:
            continue
        ts = pd.DatetimeIndex(pd.to_datetime(pp["timestamp"])).tz_localize(None)
        model = pd.Series(mp["predicted_kwh"].to_numpy(dtype=float), index=ts)
        live_delta = pd.Series(pp["predicted_kwh"].to_numpy(dtype=float), index=ts) - model
        cap_utc = pd.Timestamp(d["now_local"])
        cap_utc = cap_utc.tz_convert("UTC") if cap_utc.tzinfo else _local_to_utc(cap_utc)
        committed = pm._schedule.get("committed_override") or {}
        pending = []
        for kind in ("legionella", "comfort_boost"):
            v = committed.get(kind)
            if not v:
                continue
            start = pd.Timestamp(f"{v[0]} {int(v[1]):02d}:00")
            if start < ts[0] or start > ts[-1]:
                continue
            m = ct[(ct.kind == kind) & (ct.date == str(v[0])) & (ct.hour == int(v[1])) & (ct.committed_at <= cap_utc)]
            if len(m):
                pending.append(m.sort_values("committed_at").iloc[-1])
        if not pending:
            continue
        truth = actuals.reindex(_block_hours(min(r.start for r in pending)).union(ts)) - model
        truth = truth[truth.index >= ts[0]]
        arms = {id(r): arm_corrections(r, ct, target, ev, excluded, PHYSICS_KWH) for r in pending}
        for r in pending:
            if r.learn_kind is None and any(o.kind != r.kind for o in pending):
                continue  # scored once, as the higher-target partner
            for arm in ARMS:
                if arm == "physics":
                    corr = live_delta.reindex([q.start for q in pending]).fillna(0.0)
                else:
                    corr = combine_corrections([(q.target_c, q.start, arms[id(q)][arm]) for q in pending])
                sc = score_window(r.start, truth, corr)
                out.append(
                    dict(
                        cap=p.name[:16],
                        kind=r.kind,
                        date=r.date,
                        hour=r.hour,
                        final=r.final,
                        verified=r.verified,
                        arm=arm,
                        **sc,
                    )
                )
    return pd.DataFrame(out)


def _episode_diff(rows: pd.DataFrame, metric: str, arm: str, ref: str = "physics") -> pd.DataFrame:
    w = rows.pivot_table(index=["kind", "date", "hour", "committed_at"], columns="arm", values=metric).reset_index()
    w["diff"] = w[arm] - w[ref]
    w["ep"] = w.kind + "|" + w.date
    return w


def verdict(rows: pd.DataFrame, cap: pd.DataFrame | None, kind: str) -> tuple[str, dict]:
    e = rows[(rows.kind == kind) & rows.in_E].dropna(subset=["block_mae"])
    info: dict = {"n_episodes": int(e[["date"]].drop_duplicates().shape[0])}
    if info["n_episodes"] < MIN_EPISODES:
        return "insufficient data", info
    wb = _episode_diff(e, "block_mae", PRIMARY)
    wh = _episode_diff(e, "hourly_mae", PRIMARY)
    info["block"] = paired_bootstrap(wb["diff"], wb.ep)
    info["hourly"] = paired_bootstrap(wh["diff"], wh.ep)
    info["sign_p"] = sign_test(wb.groupby("ep")["diff"].mean().to_numpy())
    ok = info["hourly"][2] <= 0.05
    if kind == "legionella":
        ok &= info["block"][2] < 0 and info["sign_p"] < 0.05
        if cap is not None and len(cap):
            c = cap[(cap.kind == kind) & cap.verified.eq(True)].dropna(subset=["block_mae"])
            ep = c.pivot_table(index="date", columns="arm", values="block_mae")
            info["capture_eps"] = ep[[PRIMARY, "physics"]].round(3).to_dict("index") if len(ep) else {}
            ok &= bool(len(ep)) and bool((ep[PRIMARY] < ep["physics"]).all())
        else:
            ok = False
            info["capture_eps"] = "missing"
    else:
        ok &= info["block"][2] <= 0
    return ("RECOMMEND" if ok else "do not recommend"), info


def break_even(rows: pd.DataFrame, kind: str = "legionella") -> dict:
    """Phantom-rate break-even on block error: p* = gain_per_run / (gain_per_run + loss_per_phantom)."""
    k = rows[rows.kind == kind].dropna(subset=["block_mae"])
    runs = _episode_diff(k[k.in_E & k.verified.eq(True)], "block_mae", PRIMARY)
    ph = _episode_diff(k[~k.in_E], "block_mae", PRIMARY)
    gain = -float(runs["diff"].mean()) if len(runs) else np.nan
    loss = float(ph["diff"].mean()) if len(ph) else np.nan
    p = gain / (gain + loss) if gain > 0 and loss > 0 else np.nan
    return {"gain_per_run": gain, "loss_per_phantom": loss, "n_runs": len(runs), "n_phantom": len(ph), "p_star": p}


def report(rows: pd.DataFrame, cap: pd.DataFrame | None) -> None:
    pd.set_option("display.width", 220)
    for kind in ("legionella", "comfort_boost"):
        k = rows[rows.kind == kind]
        print(f"\n===== {kind} =====")
        subsets = {
            "E (final verified + post-fix)": k[k.in_E],
            "final verified": k[k.final & k.verified.eq(True)],
            "pre-fix not in E (superseded / not run)": k[~k.in_E],
            "post-fix": k[k.post_fix],
        }
        for name, sub in subsets.items():
            sub = sub.dropna(subset=["block_mae"])
            if sub.empty:
                print(f"-- {name}: n=0")
                continue
            t = sub.groupby("arm")[["block_mae", "sum_abs", "hourly_mae", "corr_sum"]].mean().reindex(ARMS)
            print(f"-- {name}: n={sub.date.nunique()} episodes, {len(sub) // len(ARMS)} commits")
            print(t.round(3).to_string())
        e = k[k.in_E].dropna(subset=["block_mae"])
        print("-- E, Δ vs physics (block_mae; mean [95 % CI], sign p):")
        for arm in ARMS[2:]:
            w = _episode_diff(e, "block_mae", arm)
            m, lo, hi = paired_bootstrap(w["diff"], w.ep)
            p = sign_test(w.groupby("ep")["diff"].mean().to_numpy())
            print(f"   {arm:15s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  p={p:.3f}")
        fv = k[k.final & k.verified.eq(True) & (k.arm == "physics")]
        if kind == "legionella" and len(fv):
            print(f"-- capped runs (peak < 57.5 °C): {int((fv.peak_c < 57.5).sum())} of {len(fv)}")
        if kind == "comfort_boost" and len(fv):
            print(
                f"-- target bands: <54 °C {int((fv.target_c < 54).sum())}, ≥54 °C {int((fv.target_c >= 54).sum())}; "
                f"late/natural (tank peak at offset ≥ 3): {int((fv.peak_off >= 3).sum())}"
            )
            for band, sub in (("<54", e[e.target_c < 54]), (">=54", e[e.target_c >= 54])):
                if len(sub):
                    t = sub.groupby("arm").block_mae.mean()
                    print(
                        f"   band {band}: physics {t['physics']:.3f} learned {t[PRIMARY]:.3f} (n={sub.date.nunique()})"
                    )
        if cap is not None and len(cap):
            c = cap[cap.kind == kind].dropna(subset=["block_mae"])
            if len(c):
                print("-- capture era (real model output), mean block_mae per episode:")
                c = c.assign(verified=c.verified.map({True: "ran", False: "not run"}).fillna("superseded"))
                print(
                    c.pivot_table(index=["date", "verified"], columns="arm", values="block_mae")
                    .reindex(columns=list(ARMS))
                    .round(3)
                    .to_string()
                )
        v, info = verdict(rows, cap, kind)
        print(f"-- VERDICT ({PRIMARY}): {v}  {info}")
    print(
        "\nbreak-even phantom rate (legionella):",
        {k: round(v, 3) if isinstance(v, float) else v for k, v in break_even(rows).items()},
    )


def _history_from_captures(captures_dir: Path) -> list[dict]:
    import gzip
    import pickle

    for p in sorted(Path(captures_dir).glob("*.pkl.gz"), reverse=True):
        try:
            pm = pickle.load(gzip.open(p)).get("physics_model")
        except Exception:  # noqa: BLE001
            continue
        if pm is not None:
            return list(pm._schedule.get("override_history") or [])
    raise SystemExit(f"no readable predict capture with a physics_model in {captures_dir}")


def main(argv: list[str] | None = None) -> None:
    import argparse
    import json

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--captures", type=Path, required=True, help="predict captures dir (override_history source)")
    ap.add_argument("--no-capture-era", action="store_true")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--keep-ev", action="store_true", help="score EV hours too (target already subtracts the EV meter)")
    a = ap.parse_args(argv)
    target, ev = load_target(a.data_dir)
    if a.keep_ev:
        ev = pd.Series(False, index=ev.index)
    tank = load_tank(a.data_dir)
    history = _history_from_captures(a.captures)
    rows = run_proxy(history, target, ev, tank)
    cap = None
    if not a.no_capture_era:
        raw = json.loads((a.data_dir / "pred_history.json").read_text())
        act = pd.Series(raw["actuals"], dtype=float)
        act.index = pd.DatetimeIndex(pd.to_datetime(list(raw["actuals"])))
        cap = capture_rows(a.captures, act.sort_index(), history, target, ev, tank)
    report(rows, cap)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        rows.to_csv(a.out, index=False)
        if cap is not None:
            cap.to_csv(a.out.with_name(a.out.stem + "_captures.csv"), index=False)


if __name__ == "__main__":
    main()
