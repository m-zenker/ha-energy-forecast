"""Holdout B of the two-tier programme: C finalists on the shadow runner's live ``base`` forecasts, with the *served*
weather forecast for the target day (pre-registration ``backtest/experiments/two_tier_prereg_B.md``).

    PYTHONPATH=apps:. /home/jovyan/my_envs/ha-energy-forecast-live/bin/python -m backtest.two_tier_shadow \\
        data/captures --shadow data/backtest/shadow --out data/analysis/two-tier-sim/ \\
        --deploys 2026-12-11=v0.12.2-alpha-4,...      # deployed tags, oldest first

``--pilot`` scores the pre-window days 2026-11-26 → 2026-12-15 only (pipeline check, never a look).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .daily_anchor import daily_table, fit_daily, reconcile
from .env import REPO
from .two_tier_holdout import FINALISTS, window_table

WINDOW_START = pd.Timestamp("2026-12-16")
PILOT = (pd.Timestamp("2026-11-26"), pd.Timestamp("2026-12-15"))
LOOKS = ((28, -2.80), (56, -1.98))
MIN_COLD = 14
NEWEST_MIN_DAYS = 14
NW_LAG = 3
TOL = {"cold_abs_bias": 2.6, "bias_day": 10.2, "bias_night": 2.0, "mae3_newest": 2.1}
C_FILES = ("backtest/daily_anchor.py", "backtest/two_tier_holdout.py", "backtest/two_tier_shadow.py")
FORECAST_FILES = tuple(
    f"apps/energy_forecast/{f}.py"
    for f in ("model", "physics", "clustering", "heating_season", "energy_forecast", "ha_data", "weather")
)
PREREG = REPO / "backtest" / "experiments" / "two_tier_prereg_B.md"


# ── inputs ──────────────────────────────────────────────────────────────────
def served_weather(captures_dir: Path, capture_id: str) -> pd.DataFrame | None:
    """``timestamp, temp_c, sunshine_min`` of the forecast frame live served with this predict capture."""
    from energy_forecast import capture

    try:
        payload, _ = capture.load_capture(captures_dir, "predict", capture_id)
        fd = payload["predict_kwargs"]["forecast_df"]
        cols = [c for c in ("timestamp", "temp_c", "sunshine_min") if c in fd]
        return fd[cols].drop_duplicates("timestamp").reset_index(drop=True)
    except Exception:  # noqa: BLE001 — a missing/unreadable capture drops the origin for all arms
        return None


def load_shadow_rows(shadow_dir: Path, arms: Sequence[str]) -> pd.DataFrame:
    parts = []
    for p in sorted((shadow_dir / "rows").glob("*.pkl")):
        r = pd.read_pickle(p)
        r = r[r["arm"].isin(arms)].copy()
        r["capture_id"] = p.stem
        parts.append(r)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def paired_origins(rows: pd.DataFrame, arms: Sequence[str], served: Mapping[str, object]) -> pd.DataFrame:
    """Rows of *arms* for origins where base parity is PASS, served weather exists and every arm has rows."""
    r = rows[rows["arm"].isin(arms)]
    ok = set(r.loc[(r["arm"] == "base") & (r["parity"] == "PASS"), "origin"])
    ok &= set(r.loc[r["capture_id"].isin([k for k, v in served.items() if v is not None]), "origin"])
    for a in arms:
        ok &= set(r.loc[r["arm"] == a, "origin"])
    return r[r["origin"].isin(ok)].reset_index(drop=True)


# ── C on served weather ─────────────────────────────────────────────────────
def apply_c_served(
    rows: pd.DataFrame,
    served: Mapping[str, pd.DataFrame | None],
    actual: pd.Series,
    obs_weather: pd.DataFrame,
    holidays: Iterable[date] = (),
    arms: Mapping[str, tuple[str, str]] = FINALISTS,
    src: str = "base",
    suffix: str = "",
) -> pd.DataFrame:
    """*rows* plus C copies of the *src* rows (named ``<arm><suffix>``) with column ``c_changed``.

    The daily model trains on observed data before each row's ``cutoff``; the target day's temperature (hdh,
    heating-day rule, ``heat`` shape) and sunshine come from the served forecast of the row's capture. A day the
    served frame does not cover for all 24 hours stays unchanged.
    """
    energy = pd.DataFrame({"timestamp": actual.index, "gross_kwh": actual.to_numpy()})
    table = daily_table(energy, obs_weather, holidays)
    base = rows[rows["arm"] == src].sort_values(["origin", "ts"]).reset_index(drop=True)
    out = [rows]
    models: dict[tuple, object] = {}
    for name, (weighting, mode) in arms.items():
        c = base.copy()
        c["arm"] = f"{name}{suffix}"
        c["c_changed"] = False
        for (cutoff, cap), g in c.groupby(["cutoff", "capture_id"], sort=False):
            sw = served.get(cap)
            if sw is None:
                continue
            key = (cutoff, weighting)
            if key not in models:
                models[key] = fit_daily(table, pd.Timestamp(cutoff), weighting)
            m = models[key]
            if m is None:
                continue
            swi = sw.set_index("timestamp")
            for d, gd in g.groupby(g["ts"].dt.normalize()):
                if len(gd) != 24 or gd["ts"].min() != d or d not in table.index:
                    continue
                temps = swi["temp_c"].reindex(gd["ts"]).to_numpy(dtype=float)
                if not np.isfinite(temps).all():
                    continue
                row = table.loc[d].copy()
                if "sunshine_min" in swi:
                    row["sun"] = float(swi["sunshine_min"].reindex(gd["ts"]).sum())
                p = gd["p50"].to_numpy(dtype=float)
                new = reconcile(p, temps, m.predict(row, temps), 0.5, mode)
                if np.allclose(new, p):
                    continue
                ratio = np.divide(new, p, out=np.ones_like(new), where=p > 0)
                c.loc[gd.index, "p50"] = new
                c.loc[gd.index, "c_changed"] = True
                for col in ("lo", "hi"):
                    if col in c:
                        c.loc[gd.index, col] = gd[col].to_numpy(dtype=float) * ratio
        out.append(c)
    return pd.concat(out, ignore_index=True)


# ── statistics and rules ────────────────────────────────────────────────────
def diff_stats(diff: pd.Series, base_sum: float) -> dict:
    """Mean per-day kWh difference with iid and Newey–West (Bartlett, lag 3) SE; z uses the larger SE."""
    x = diff.dropna().to_numpy(dtype=float)
    n = len(x)
    if n < 2:
        return {"mean": np.nan, "se_iid": np.nan, "se_nw": np.nan, "z": np.nan, "n": n, "pct": np.nan}
    mean = float(x.mean())
    e = x - mean
    g0 = float(e @ e / n)
    lrv = g0 + 2 * sum((1 - k / (NW_LAG + 1)) * float(e[k:] @ e[:-k] / n) for k in range(1, min(NW_LAG, n - 1) + 1))
    se_iid = float(x.std(ddof=1) / np.sqrt(n))
    se_nw = float(np.sqrt(max(lrv, 0.0) / n))
    z = mean / max(se_iid, se_nw) if max(se_iid, se_nw) > 0 else np.nan
    return {
        "mean": mean,
        "se_iid": se_iid,
        "se_nw": se_nw,
        "z": float(z),
        "n": n,
        "pct": float(100 * x.sum() / base_sum) if base_sum else np.nan,
    }


def look_verdict(pooled: dict, newest: dict, guard: dict, n_cold: int) -> dict:
    """Pre-registered two-look rule (28 / 56 population days, z ≤ −2.80 / −1.98)."""
    n = pooled["n"]
    if n < LOOKS[0][0] or n_cold < MIN_COLD:
        return {"state": "INCONCLUSIVE", "look": 0, "bound": None}
    look, bound = (1, LOOKS[0][1]) if n < LOOKS[1][0] else (2, LOOKS[1][1])
    newest_ok = newest["n"] >= NEWEST_MIN_DAYS and newest["mean"] < 0
    passed = pooled["z"] <= bound and newest_ok and guard["pass"]
    if passed:
        state = "PASS"
    elif look == 1:
        state = "FUTILE" if pooled["mean"] >= 0 else "CONTINUE"
    else:
        state = "FAIL"
    return {"state": state, "look": look, "bound": bound, "newest_ok": bool(newest_ok)}


def guardrails(table: pd.DataFrame, win: pd.DataFrame, arm: str, days: Sequence, newest_days: Sequence) -> dict:
    """Fixed-tolerance guardrails on the population days (pre-registration B)."""

    def rel(a: pd.Series, b: pd.Series) -> float:
        return float(100 * (a.mean() / b.mean() - 1)) if len(b) and b.mean() else np.nan

    t = table[table.index.get_level_values("day").isin(days)]
    a, b = t.xs(arm, level="arm"), t.xs("base", level="arm")
    cold = a["cold"].astype(bool)
    out = {"cold_abs_bias": rel(a.loc[cold, "bias"].abs(), b.loc[b["cold"].astype(bool), "bias"].abs())}
    w = win[win.index.get_level_values("day").isin(t.index.get_level_values("day"))]
    wa, wb = w.xs(arm, level="arm"), w.xs("base", level="arm")
    out["bias_day"] = rel(wa["bias_day"].abs(), wb["bias_day"].abs())
    out["bias_night"] = rel(wa["bias_night"].abs(), wb["bias_night"].abs())
    sa, sb = wa.mean(), wb.mean()
    out["new_trade"] = bool(
        np.sign(sa["bias_day"]) * np.sign(sa["bias_night"]) < 0 <= np.sign(sb["bias_day"]) * np.sign(sb["bias_night"])
    )
    tn = t[t.index.get_level_values("day").isin(newest_days)]
    out["mae3_newest"] = rel(tn.xs(arm, level="arm")["mae3"], tn.xs("base", level="arm")["mae3"]) if len(tn) else np.nan
    checks = [out[k] <= TOL[k] for k in TOL if np.isfinite(out[k])]
    out["pass"] = bool(all(checks))  # new_trade is report-only (amendment B, owner 2026-12-15)
    return out


def select_days(days: pd.Series, pilot: bool) -> pd.Series:
    d = pd.to_datetime(days)
    if pilot:
        return d[(d >= PILOT[0]) & (d <= PILOT[1])]
    return d[d >= WINDOW_START]


def code_hash(repo: Path = REPO) -> str:
    h = hashlib.sha256()
    for f in C_FILES:
        h.update((repo / f).read_bytes())
    return h.hexdigest()[:16]


def frozen_ok(prereg: Path) -> bool:
    if not Path(prereg).exists():
        return False
    m = re.search(r"code_hash:\s*([0-9a-f]+)", Path(prereg).read_text())
    return bool(m) and m.group(1) == code_hash()


def _touches_forecast(prev_tag: str, tag: str) -> bool:
    r = subprocess.run(["git", "-C", str(REPO), "diff", "--quiet", prev_tag, tag, "--", *FORECAST_FILES], check=False)
    return r.returncode != 0


def epochs(deploys: Sequence[tuple[pd.Timestamp, str]]) -> list[pd.Timestamp]:
    """Epoch starts: deploy dates whose tag changes a forecast file versus the previously deployed tag."""
    return [d for (_, prev), (d, tag) in zip(deploys, deploys[1:], strict=False) if _touches_forecast(prev, tag)]


# ── CLI ─────────────────────────────────────────────────────────────────────
def _evaluate(table, win, arm, ref, pop_days, epoch_starts) -> dict:
    pop = sorted(pop_days)
    n_all = len(pop)
    n_eval = LOOKS[0][0] if n_all < LOOKS[1][0] else LOOKS[1][0]
    first = pop[: min(n_all, LOOKS[0][0])]

    def stats(days):
        t = table[table.index.get_level_values("day").isin(days)]
        a, b = t.xs(arm, level="arm")["mae3"], t.xs(ref, level="arm")["mae3"]
        j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna().sort_index()
        return diff_stats(j["a"] - j["b"], float(j["b"].sum()))

    def run(days):
        start = max([e for e in epoch_starts if e <= max(days)], default=min(days)) if days else None
        newest = [d for d in days if start is None or d >= start]
        t = table[table.index.get_level_values("day").isin(days)]
        n_cold = int(t.xs(ref, level="arm")["cold"].astype(bool).sum())
        g = guardrails(table, win, arm, days, newest)
        pooled, nst = stats(days), stats(newest)
        return {
            "pooled": pooled,
            "newest": nst,
            "newest_start": str(start),
            "guardrails": g,
            "n_cold": n_cold,
            "verdict": look_verdict(pooled, nst, g, n_cold),
        }

    res = {"n_population_days": n_all}
    if n_all < LOOKS[0][0]:
        res["look"] = run(pop)
        return res
    look1 = run(first)
    res["look1"] = look1
    if n_all >= LOOKS[1][0] and look1["verdict"]["state"] == "CONTINUE":
        res["look2"] = run(pop[:n_eval])
    return res


def main(argv: Sequence[str] | None = None) -> int:
    import holidays as hd

    from . import wf_score as ws
    from .capture_frame import CaptureFrame
    from .data import load_config, train_defaults

    ap = argparse.ArgumentParser(prog="python -m backtest.two_tier_shadow")
    ap.add_argument("captures_dir", type=Path)
    ap.add_argument("--shadow", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--deploys", default="", help="deployed tags oldest first: 2026-12-11=v0.12.2-alpha-4,...")
    ap.add_argument(
        "--extra-epoch", nargs="*", default=[], help="epoch starts from forecast-relevant apps.yaml changes"
    )
    args = ap.parse_args(argv)

    frozen = frozen_ok(PREREG)
    deploys = [(pd.Timestamp(x.split("=")[0]), x.split("=")[1]) for x in args.deploys.split(",") if x]
    starts = sorted(epochs(deploys) + [pd.Timestamp(x) for x in args.extra_epoch])
    frame = CaptureFrame.from_capture(args.captures_dir)
    actual, obs = frame.actuals(), frame.weather
    dfl = train_defaults(load_config())
    try:
        cal = hd.country_holidays(dfl["country"], subdiv=dfl["canton"], years=range(2025, 2028))
    except Exception:  # noqa: BLE001
        cal = hd.country_holidays(dfl["country"], years=range(2025, 2028))
    arms = ("base", "s1", "droptp_nb")
    rows = load_shadow_rows(args.shadow, arms)
    served = {cid: served_weather(args.captures_dir, cid) for cid in rows["capture_id"].unique()}
    rows = paired_origins(rows, arms, served)
    out = apply_c_served(rows, served, actual, obs, set(cal.keys()))
    nb = apply_c_served(
        rows[rows["arm"] == "droptp_nb"], served, actual, obs, set(cal.keys()), src="droptp_nb", suffix="|droptp_nb"
    )
    out = pd.concat([out, nb[nb["arm"].str.contains(r"\|droptp_nb")]], ignore_index=True)
    t = obs.set_index("timestamp")["temp_c"]
    x = ws.day_ahead(ws.attach_actuals(out, actual, t.groupby(t.index.normalize()).mean()))
    x = x[x["day"].isin(select_days(pd.Series(x["day"].unique()), args.pilot))]
    table = ws.day_table(x)
    win = window_table(x.dropna(subset=["y", "p50"]))
    changed = x[x["arm"] == "C-live-prop"].groupby("day")["c_changed"].any()
    days_ok = set(table.xs("base", level="arm").index) & set(table.xs("C-live-prop", level="arm").index)
    pop = [d for d, v in changed.items() if v and d in days_ok]
    res = {
        "mode": "pilot" if args.pilot else "holdout_b",
        "code_hash": code_hash(),
        "frozen_ok": frozen,
        "epoch_starts": [str(s) for s in starts],
        "days": [str(min(pop)), str(max(pop))] if pop else [],
    }
    for arm in FINALISTS:
        res[arm] = _evaluate(table, win, arm, "base", pop, starts)
    for arm, ref in (("s1", "base"), ("C-live-prop|droptp_nb", "droptp_nb")):
        if arm in set(x["arm"]) and ref in set(x["arm"]):
            j = pd.concat(
                [table.xs(arm, level="arm")["mae3"], table.xs(ref, level="arm")["mae3"]], axis=1, keys=["a", "b"]
            ).dropna()
            j = j[j.index.isin(pop)]
            res[f"report:{arm}_vs_{ref}"] = diff_stats(j["a"] - j["b"], float(j["b"].sum()))
    if not frozen and not args.pilot:
        for arm in FINALISTS:
            for k in ("look", "look1", "look2"):
                if k in res[arm]:
                    res[arm][k]["verdict"] = {"state": "INCONCLUSIVE", "reason": "code hash != pre-registration"}
    args.out.mkdir(parents=True, exist_ok=True)
    name = "two_tier_shadow_pilot.json" if args.pilot else f"two_tier_holdoutB_{pd.Timestamp.now():%Y%m%d}.json"
    (args.out / name).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
