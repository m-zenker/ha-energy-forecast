"""#133 replay: morning room-setpoint step vs the 48 h thermal-pressure projection (backtest only).

Plan ``docs/superpowers/plans/2026-12-04-133-morning-setpoint-replay.md``. Arms (frozen, do not tune):

- ``base``      — live code, no patch (must reproduce the published forecast).
- ``spprofile`` — (A) on-hour setpoint from the room's 7-day hour-of-day profile, steady deficit per setpoint level.
- ``tpcap``     — (B) thermal-pressure columns of the prediction X clipped at the served model's training q99.
- ``noss``      — diagnostic: steady deficit forced to 0 (``DEFICIT_STEADY_MIN_ROWS`` → 10**9).

Every arm forecasts with the served model (``capture_replay.reference_dir_for``); only predict-time code changes.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from energy_forecast import model as model_mod

from backtest import capture_replay as cr
from backtest import shadow as sh
from backtest.walkforward import _DROP_TP

PROFILE_DAYS = 7
PROFILE_MIN_VALUES = 5
TPCAP_Q = 0.99
NOSS_MIN_ROWS = 10**9
ARM_NAMES = ("base", "spprofile", "tpcap", "noss")


def exp_code() -> str:
    """Hash of this file: stamped on every row and cache file so rows from different arm code never mix."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def setpoint_profile(
    cdf: pd.DataFrame, now: pd.Timestamp, days: int = PROFILE_DAYS, min_values: int = PROFILE_MIN_VALUES
) -> dict[int, float]:
    """Median valid setpoint per local hour-of-day over ``[now − days·24 h, now)``; sparse hours omitted."""
    d = cdf.dropna(subset=["setpoint"])
    ts = pd.to_datetime(d["timestamp"])
    d = d[(ts >= now - pd.Timedelta(days=days)) & (ts < now)]
    if d.empty:
        return {}
    hours = pd.to_datetime(d["timestamp"]).dt.hour
    g = d["setpoint"].astype(float).groupby(hours.to_numpy())
    counts, medians = g.size(), g.median()
    return {int(h): float(medians[h]) for h in counts.index if counts[h] >= min_values}


def _steady_deficit(window: pd.DataFrame, setpoint: float, min_rows: int) -> float:
    same = window[(window["setpoint"] - setpoint).abs() < 0.05]
    if len(same) < min_rows:
        return 0.0
    return float(np.median(np.maximum(0.0, same["setpoint"] - same["current_temp"])))


def project_indoor_temps_profile(
    climate_recent: dict[str, pd.DataFrame],
    future_timestamps: pd.DatetimeIndex,
    outdoor_temp_series: pd.Series,
    tau_hours: float | None = None,
    heating_active_series: pd.Series | None = None,
    setpoint_on: float | None = None,
    setpoint_off: float | None = None,
) -> dict[str, pd.DataFrame]:
    """``model._project_indoor_temps`` (copied from commit a70bf47) with arm A's setpoint profile.

    Differences, only when heating is on at hour 0 and the room observation is fresh: on-hours from
    ``SENSOR_FULL_TRUST_HOURS`` on use the room's hour-of-day profile (live setpoint where the profile has no value),
    and the floor deficit is ``d_ss(setpoint[i]) + (d0 − d_ss(live setpoint))·decay[i]``. Constants are read from the
    ``model`` module at call time so the live module's values (and any patch of them) apply to both arms.
    """
    m = model_mod
    tau = tau_hours if (tau_hours and tau_hours > 0) else m.DEFAULT_TAU
    now = future_timestamps[0]
    stale_threshold = pd.Timedelta(hours=2)
    result: dict[str, pd.DataFrame] = {}

    for eid, cdf in climate_recent.items():
        if cdf.empty:
            continue
        cdf = cdf.copy()
        cdf["timestamp"] = pd.to_datetime(cdf["timestamp"])
        cdf = cdf.dropna(subset=["current_temp", "setpoint"]).sort_values("timestamp")
        if cdf.empty:
            nan_col = np.full(len(future_timestamps), np.nan)
            result[eid] = pd.DataFrame(
                {"timestamp": future_timestamps, "current_temp": nan_col, "setpoint": nan_col, "deficit": nan_col}
            )
            continue
        latest = cdf.iloc[-1]
        room_setpoint = float(latest["setpoint"])
        age = now - latest["timestamp"]
        fresh = age <= stale_threshold
        window = cdf[cdf["timestamp"] > latest["timestamp"] - pd.Timedelta(hours=m.DEFICIT_STEADY_WINDOW_H)]
        if fresh:
            t_in_start = float(latest["current_temp"])
            steady_deficit = _steady_deficit(window, room_setpoint, m.DEFICIT_STEADY_MIN_ROWS)
        else:
            t_in_start = room_setpoint
            steady_deficit = 0.0

        t_out_arr = outdoor_temp_series.reindex(future_timestamps, method="nearest").values.astype(float)
        n = len(future_timestamps)
        if heating_active_series is not None and setpoint_on is not None and setpoint_off is not None:
            on_arr = heating_active_series.reindex(future_timestamps, method="nearest").fillna(0).values.astype(bool)
            on_setpoint = room_setpoint if on_arr[0] else setpoint_on
            setpoint_arr = np.where(on_arr, on_setpoint, setpoint_off).astype(float)
        else:
            on_arr = np.ones(n, dtype=bool)
            setpoint_arr = np.full(n, room_setpoint)

        if on_arr[0]:
            initial_deficit = max(0.0, room_setpoint - t_in_start)
            decay = np.exp(-np.arange(n, dtype=float) / m.DEFICIT_RECOVERY_TAU_H)
            ss_arr = np.full(n, steady_deficit)
            if fresh:  # arm A: profile setpoint and per-level steady deficit
                prof = setpoint_profile(cdf, now)
                hours = pd.DatetimeIndex(future_timestamps).hour
                levels: dict[float, float] = {room_setpoint: steady_deficit}
                for i in range(m.SENSOR_FULL_TRUST_HOURS, n):
                    if on_arr[i]:
                        setpoint_arr[i] = prof.get(int(hours[i]), room_setpoint)
                        lvl = float(setpoint_arr[i])
                        if lvl not in levels:
                            levels[lvl] = _steady_deficit(window, lvl, m.DEFICIT_STEADY_MIN_ROWS)
                        ss_arr[i] = levels[lvl]
            floor_deficit = ss_arr + (initial_deficit - steady_deficit) * decay
        else:
            floor_deficit = np.zeros(n)
        t_in_arr = np.empty(n)
        t_in_arr[0] = t_in_start
        for i in range(1, n):
            free = t_in_arr[i - 1] + (t_out_arr[i - 1] - t_in_arr[i - 1]) / tau
            t_in_arr[i] = max(free, setpoint_arr[i] - floor_deficit[i]) if on_arr[i] else free

        live_deficit_arr = np.maximum(0.0, room_setpoint - t_in_arr)
        hyst_deficit_arr = np.maximum(0.0, setpoint_arr - t_in_arr)
        hours_ahead = np.arange(n, dtype=float)
        blend_span = max(m.SENSOR_BLEND_HOURS - m.SENSOR_FULL_TRUST_HOURS, 1)
        alpha = np.clip((hours_ahead - m.SENSOR_FULL_TRUST_HOURS) / blend_span, 0.0, 1.0)
        deficit_arr = live_deficit_arr * (1.0 - alpha) + hyst_deficit_arr * alpha
        result[eid] = pd.DataFrame(
            {"timestamp": future_timestamps, "current_temp": t_in_arr, "setpoint": setpoint_arr, "deficit": deficit_arr}
        )
    return result


def _training_frame(root: Path, retrain_id: str) -> tuple[pd.DataFrame, list[str]]:
    """Engineered training frame (the frame ``train()`` builds before its final dropna) and the trained
    ``feature_cols`` of retrain capture *retrain_id*; the replayed model is written to a scratch dir and deleted."""
    seen: list[pd.DataFrame] = []
    real = model_mod._engineer_features

    def spy(*args, **kwargs):
        df = real(*args, **kwargs)
        seen.append(df)
        return df

    tmp = Path(tempfile.mkdtemp(prefix="sp133_caps_"))
    try:
        with mock.patch.object(model_mod, "_engineer_features", spy):
            cr.replay_train(Path(root), retrain_id, tmp, allow_unseeded=True)  # only the feature frame is used
        import joblib

        cols = list(joblib.load(tmp / "meta.pkl")["feature_cols"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if not seen:
        raise RuntimeError(f"train() built no feature frame for retrain {retrain_id}")
    return max(seen, key=len), cols


def training_caps(root: Path, retrain_id: str, q: float = TPCAP_Q) -> dict[str, dict]:
    """``{feature: {"q", "max", "share_pos"}}`` for each thermal-pressure column the model was trained with."""
    frame, cols = _training_frame(root, retrain_id)
    out: dict[str, dict] = {}
    for c in (c for c in _DROP_TP if c in cols and c in frame):
        v = frame[c].dropna().astype(float)
        out[c] = {"q": float(np.quantile(v, q)), "max": float(v.max()), "share_pos": float((v > 0).mean())}
    return out


def caps_for(root: Path, sidecar: dict, cache_dir: Path) -> dict[str, float]:
    """Cap values for the model that served *sidecar*, cached as ``caps_<retrain_id>.json`` in *cache_dir*."""
    ref = cr.reference_dir_for(Path(root), sidecar)
    if ref is None:
        raise LookupError(f"no reference model for capture {sidecar.get('capture_id')}")
    rid = Path(ref).name.removesuffix(".ref")
    path = Path(cache_dir) / f"caps_{rid}_{exp_code()}.json"
    if path.exists():
        caps = json.loads(path.read_text())
    else:
        caps = training_caps(root, rid)
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(caps, indent=1, sort_keys=True))
    return {k: v["q"] for k, v in caps.items()}


@contextlib.contextmanager
def arm_patch(name: str, caps: dict[str, float] | None = None) -> Iterator[None]:
    """Predict-time patch for arm *name*. ``physics.py`` imports ``_project_indoor_temps`` from ``model`` at call
    time, so patching the ``model`` attribute covers both callers."""
    if name == "base":
        yield
    elif name == "spprofile":
        with mock.patch.object(model_mod, "_project_indoor_temps", project_indoor_temps_profile):
            yield
    elif name == "tpcap":
        if caps is None:
            raise ValueError("tpcap needs caps")
        real = model_mod.EnergyForecastModel._prepare_prediction_X

        def clipped(self, **kwargs):
            fh, X = real(self, **kwargs)
            X = X.copy()
            for col, cap in caps.items():
                if col in X:
                    X[col] = X[col].clip(upper=cap)
            return fh, X

        with mock.patch.object(model_mod.EnergyForecastModel, "_prepare_prediction_X", clipped):
            yield
    elif name == "noss":
        with mock.patch.object(model_mod, "DEFICIT_STEADY_MIN_ROWS", NOSS_MIN_ROWS):
            yield
    else:
        raise ValueError(f"unknown arm {name!r}")


# ── runner ────────────────────────────────────────────────────────────────────

STEP_MIN_K = 0.5
STEP_MAX_AGE = pd.Timedelta(hours=2)


def sp_step_flag(climate_recent: dict | None, origin: pd.Timestamp) -> bool:
    """True when any room's latest valid row is ≥ origin − 2 h and its setpoint is ≥ 0.5 K above the row before."""
    for cdf in (climate_recent or {}).values():
        if cdf is None or cdf.empty:
            continue
        d = cdf.dropna(subset=["setpoint"]).copy()
        d["timestamp"] = pd.to_datetime(d["timestamp"])
        d = d.sort_values("timestamp")
        if len(d) < 2 or d["timestamp"].iloc[-1] < origin - STEP_MAX_AGE:
            continue
        if float(d["setpoint"].iloc[-1]) - float(d["setpoint"].iloc[-2]) >= STEP_MIN_K:
            return True
    return False


def _in_window(sc: dict, since: pd.Timestamp | None, until: pd.Timestamp | None) -> bool:
    local = sh._naive_local(sc["ts_utc"])
    if since is not None and local < since:
        return False
    return not (until is not None and local >= until + pd.Timedelta(days=1))


def run(
    root: Path,
    out: Path,
    arms: tuple[str, ...] = ARM_NAMES,
    since: pd.Timestamp | None = None,
    until: pd.Timestamp | None = None,
) -> dict:
    """Write ``rows_<capture_id>.pkl`` (shadow row format + ``parity``, ``sp_step``) for every predict capture in
    [since, until] (local dates); existing files are skipped. Returns the counts."""
    from energy_forecast import capture

    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    code, app, exp = sh.code_hash(), sh.app_hash(), exp_code()
    status = dict(processed=0, skipped_existing=0, skipped_no_ref=0, skipped_retrain=0, parity_fail=0, errors=0)
    for sc in capture.list_captures(root, "predict"):
        if not _in_window(sc, since, until):
            continue
        path = out / f"rows_{sc['capture_id']}.pkl"
        if path.exists():
            old = pd.read_pickle(path)
            if "exp_code" in old and (old["exp_code"] == exp).all():
                status["skipped_existing"] += 1
                continue
        if sc.get("retrain_in_progress"):
            status["skipped_retrain"] += 1
            continue
        ref = cr.reference_dir_for(root, sc)
        if ref is None:
            status["skipped_no_ref"] += 1
            continue
        payload, _ = capture.load_capture(root, "predict", sc["capture_id"])
        init = cr._model_init_for(root, sc.get("last_trained"))
        origin = sh._naive_local(payload["now_local"]).floor("h")
        live = payload["model_predictions"]["predicted_kwh"].to_numpy(dtype=float)
        parts, parity = [], "n/a"
        try:
            for name in arms:
                caps = caps_for(root, sc, out / "caps") if name == "tpcap" else None
                with arm_patch(name, caps=caps):
                    rows = sh._forecast(Path(ref), payload, init)
                if name == "base":
                    ok = len(rows) == len(live) and abs(rows["p50"].to_numpy() - live).max() <= sh.PARITY_TOL_KWH
                    parity = "PASS" if ok else "FAIL"
                rows.insert(0, "arm", name)
                parts.append(rows)
        except Exception as exc:  # one broken capture must not stop the run; counted and printed
            status["errors"] += 1
            print(f"ERROR {sc['capture_id']}: {type(exc).__name__}: {exc}")
            continue
        df = pd.concat(parts, ignore_index=True)
        df["origin"], df["cutoff"] = origin, sh._naive_local(Path(ref).name.removesuffix(".ref")[:15] + "Z").floor("h")
        df["lead"] = ((df["ts"] - origin) / pd.Timedelta(hours=1)).astype(int)
        df["logged_at"], df["blind"] = pd.Timestamp.now(), False  # replay of the past: never blind
        df["code"], df["app_code"], df["exp_code"] = code, app, exp
        df["parity"] = parity
        df["sp_step"] = sp_step_flag(payload["predict_kwargs"].get("climate_recent"), origin)
        sh._write(df, path)
        status["processed"] += 1
        status["parity_fail"] += parity == "FAIL"
    return status


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="python -m backtest.experiments.setpoint_133", description=__doc__.splitlines()[0])
    p.add_argument("captures", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--since", type=pd.Timestamp)
    p.add_argument("--until", type=pd.Timestamp)
    p.add_argument("--arms", default=",".join(ARM_NAMES))
    a = p.parse_args(argv)
    arms = tuple(x.strip() for x in a.arms.split(",") if x.strip())
    if "base" not in arms:
        p.error("--arms must include base (parity)")
    st = run(a.captures, a.out, arms, a.since, a.until)
    print(", ".join(f"{k} {v}" for k, v in st.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
