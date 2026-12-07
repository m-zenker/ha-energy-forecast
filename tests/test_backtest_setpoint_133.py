"""#133 replay arms: spprofile projection, noss patch, tpcap caps, runner helpers (backtest only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from energy_forecast import model as model_mod

from backtest.experiments import setpoint_133 as sp

NOW = pd.Timestamp("2026-12-04 04:00")  # first forecast hour (naive local), like the 03:01Z update


def _room_history(
    now: pd.Timestamp = NOW,
    days: int = 7,
    comfort=(3, 4, 5, 6, 7),
    skip_hour_days=None,
    live_sp: float = 21.0,
    live_temp: float = 19.5,
) -> pd.DataFrame:
    """Hourly rows for *days* before *now*: setpoint 21 at *comfort* hours, else 19; room 0.5 K below 21, at 19.5 else.

    The last row (now − 1 h) carries *live_sp* / *live_temp*. ``skip_hour_days`` = (hour, n): drop that hour on n days.
    """
    ts = pd.date_range(now - pd.Timedelta(days=days), now - pd.Timedelta(hours=1), freq="h")
    spt = np.where(ts.hour.isin(comfort), 21.0, 19.0)
    cur = np.where(spt == 21.0, 20.0, 19.5)
    df = pd.DataFrame({"timestamp": ts, "current_temp": cur, "setpoint": spt, "heating_power_request": 0.0})
    df.loc[df.index[-1], ["setpoint", "current_temp"]] = [live_sp, live_temp]
    if skip_hour_days:
        hour, n = skip_hour_days
        idx = df.index[df["timestamp"].dt.hour == hour][:n]
        df = df.drop(idx)
    return df.reset_index(drop=True)


def _future(now: pd.Timestamp = NOW, n: int = 48) -> pd.DatetimeIndex:
    return pd.date_range(now, periods=n, freq="h")


def _outdoor(fut: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(1.0, index=fut)


def _heating(fut: pd.DatetimeIndex, on: bool = True) -> pd.Series:
    return pd.Series(1 if on else 0, index=fut)


def _call(fn, climate, fut, heating_on=True, live_sp=21.0):
    return fn(
        climate,
        fut,
        _outdoor(fut),
        tau_hours=40.0,
        heating_active_series=_heating(fut, heating_on),
        setpoint_on=live_sp,
        setpoint_off=12.0,
    )


# ── setpoint_profile ──────────────────────────────────────────────────────────


def test_profile_median_per_hour():
    prof = sp.setpoint_profile(_room_history(), NOW)
    assert prof[4] == 21.0
    assert prof[23] == 19.0


def test_profile_skips_sparse_hours():
    prof = sp.setpoint_profile(_room_history(skip_hour_days=(12, 3)), NOW)  # hour 12 on only 4 of 7 days
    assert 12 not in prof


# ── project_indoor_temps_profile ──────────────────────────────────────────────


def test_spprofile_returns_to_night_setpoint():
    fut = _future()
    out = _call(sp.project_indoor_temps_profile, {"climate.wohnzimmer": _room_history()}, fut)["climate.wohnzimmer"]
    out = out.set_index("timestamp")
    for h in (5, 6, 7):  # comfort hours after the live-trust window keep 21
        assert out.loc[pd.Timestamp("2026-12-04") + pd.Timedelta(hours=h), "setpoint"] == 21.0
    t23 = pd.Timestamp("2026-12-04 23:00")
    assert out.loc[t23, "setpoint"] == 19.0
    # steady deficit at 19 in the history is 0 (room at 19.5 > 19): the night deficit must not exceed it
    assert out.loc[t23, "deficit"] <= 1e-3  # only the faded hour-0 excess remains (~4e-5)


def test_spprofile_sparse_hour_falls_back_to_live():
    fut = _future()
    hist = _room_history(skip_hour_days=(23, 3))
    out = _call(sp.project_indoor_temps_profile, {"climate.wohnzimmer": hist}, fut)["climate.wohnzimmer"]
    val = out.set_index("timestamp").loc[pd.Timestamp("2026-12-04 23:00"), "setpoint"]
    assert val == 21.0 and not np.isnan(val)


def test_spprofile_all_nan_room_stays_nan():
    fut = _future()
    hist = _room_history()
    hist[["current_temp", "setpoint"]] = np.nan
    out = _call(sp.project_indoor_temps_profile, {"climate.x": hist}, fut)["climate.x"]
    assert list(out.columns) == ["timestamp", "current_temp", "setpoint", "deficit"]
    assert out[["current_temp", "setpoint", "deficit"]].isna().all().all()


def test_spprofile_equals_base_when_heating_off_at_h0():
    fut = _future()
    climate = {"climate.a": _room_history(), "climate.b": _room_history(live_sp=20.0, live_temp=19.0)}
    base = _call(model_mod._project_indoor_temps, climate, fut, heating_on=False)
    arm = _call(sp.project_indoor_temps_profile, climate, fut, heating_on=False)
    for k in base:
        pd.testing.assert_frame_equal(arm[k], base[k])


def test_spprofile_equals_base_for_flat_profile():
    fut = _future()
    hist = _room_history(comfort=tuple(range(24)))  # setpoint 21 at every hour
    base = _call(model_mod._project_indoor_temps, {"r": hist}, fut)["r"]
    arm = _call(sp.project_indoor_temps_profile, {"r": hist}, fut)["r"]
    pd.testing.assert_frame_equal(arm, base, atol=1e-12, rtol=0)


def test_noss_patch_zeroes_steady_deficit():
    fut = _future()
    climate = {"climate.wohnzimmer": _room_history()}
    h24 = fut[24]
    plain = _call(model_mod._project_indoor_temps, climate, fut)["climate.wohnzimmer"].set_index("timestamp")
    assert plain.loc[h24, "deficit"] > 0
    with sp.arm_patch("noss"):
        patched = _call(model_mod._project_indoor_temps, climate, fut)["climate.wohnzimmer"].set_index("timestamp")
    assert patched.loc[h24, "deficit"] == pytest.approx(0.0, abs=1e-4)  # only d0·exp(-24/2) ≈ 9e-6 remains


# ── tpcap (Task 2) ────────────────────────────────────────────────────────────


def _fake_prepare(self, **kwargs):
    fh = pd.date_range(NOW, periods=2, freq="h")
    return fh, pd.DataFrame({"thermal_pressure_max": [1.5, 0.2], "temp_c": [30.0, 30.0]})


def test_tpcap_clips_only_thermal_columns(monkeypatch):
    from energy_forecast.model import EnergyForecastModel

    monkeypatch.setattr(EnergyForecastModel, "_prepare_prediction_X", _fake_prepare)
    with sp.arm_patch("tpcap", caps={"thermal_pressure_max": 0.72}):
        _, X = EnergyForecastModel._prepare_prediction_X(None)
    assert X["thermal_pressure_max"].tolist() == [0.72, 0.2]
    assert X["temp_c"].tolist() == [30.0, 30.0]


def test_tpcap_skips_columns_absent_from_model(monkeypatch):
    from energy_forecast.model import EnergyForecastModel

    monkeypatch.setattr(EnergyForecastModel, "_prepare_prediction_X", _fake_prepare)
    with sp.arm_patch("tpcap", caps={"thermal_pressure_cop": 0.1}):
        _, X = EnergyForecastModel._prepare_prediction_X(None)
    assert X["thermal_pressure_max"].tolist() == [1.5, 0.2]


def test_training_caps_quantile(monkeypatch):
    frame = pd.DataFrame({"thermal_pressure": [0.0] * 98 + [0.5, 1.0], "temp_c": np.arange(100.0)})
    monkeypatch.setattr(sp, "_training_frame", lambda root, rid: (frame, ["thermal_pressure", "temp_c"]))
    caps = sp.training_caps("root", "rid")
    assert set(caps) == {"thermal_pressure"}
    assert caps["thermal_pressure"]["q"] == pytest.approx(np.quantile(frame["thermal_pressure"], 0.99))
    assert caps["thermal_pressure"]["max"] == 1.0
    assert caps["thermal_pressure"]["share_pos"] == pytest.approx(0.02)


def test_caps_for_uses_cache(monkeypatch, tmp_path):
    from pathlib import Path

    calls = []

    def fake_caps(root, rid, q=sp.TPCAP_Q):
        calls.append(rid)
        return {"thermal_pressure": {"q": 0.4, "max": 1.0, "share_pos": 0.1}}

    monkeypatch.setattr(sp, "training_caps", fake_caps)
    monkeypatch.setattr(sp.cr, "reference_dir_for", lambda root, sc: Path("/x/retrain/20261203T203743Z.ref"))
    a = sp.caps_for("root", {"capture_id": "p1"}, tmp_path)
    b = sp.caps_for("root", {"capture_id": "p2"}, tmp_path)
    assert a == b == {"thermal_pressure": 0.4}
    assert calls == ["20261203T203743Z"]


# ── runner (Task 3) ───────────────────────────────────────────────────────────

SHADOW_COLS = {"arm", "ts", "p50", "lo", "hi", "origin", "cutoff", "lead", "logged_at", "blind", "code", "app_code"}


@pytest.fixture(scope="module")
def synth_captures(tmp_path_factory):
    from tests.test_backtest_capture_replay import _make_captures

    return _make_captures(tmp_path_factory.mktemp("sp133caps"), with_physics=True, pre_state="before")


def test_patch_reaches_physics_path():
    with sp.arm_patch("spprofile"):
        from energy_forecast.model import _project_indoor_temps as resolved  # what physics.py imports at call time

        assert resolved is sp.project_indoor_temps_profile
    from energy_forecast.model import _project_indoor_temps as after

    assert after is not sp.project_indoor_temps_profile


def test_base_rows_match_live_on_fixture_capture(synth_captures, tmp_path):
    from energy_forecast import capture

    status = sp.run(synth_captures, tmp_path / "out", arms=("base", "spprofile"))
    (sc,) = capture.list_captures(synth_captures, "predict")
    payload, _ = capture.load_capture(synth_captures, "predict", sc["capture_id"])
    rows = pd.read_pickle(tmp_path / "out" / f"rows_{sc['capture_id']}.pkl")
    base = rows[rows["arm"] == "base"]
    assert base["p50"].to_numpy() == pytest.approx(payload["model_predictions"]["predicted_kwh"].to_numpy(), abs=1e-6)
    assert (SHADOW_COLS | {"parity", "sp_step"}) <= set(rows)
    assert rows["parity"].eq("PASS").all()
    assert set(rows["arm"]) == {"base", "spprofile"}
    assert status["processed"] == 1 and status["parity_fail"] == 0 and status["skipped_no_ref"] == 0


def test_sp_step_flag():
    origin = pd.Timestamp("2026-12-04 04:00")

    def room(step_at, size=2.0):
        ts = pd.date_range(origin - pd.Timedelta(hours=10), origin - pd.Timedelta(hours=1), freq="h")
        spt = np.where(ts >= step_at, 19.0 + size, 19.0)
        return pd.DataFrame({"timestamp": ts, "current_temp": 19.0, "setpoint": spt})

    assert sp.sp_step_flag({"r": room(origin - pd.Timedelta(hours=1))}, origin) is True
    assert sp.sp_step_flag({"r": room(origin - pd.Timedelta(hours=5))}, origin) is False
    assert sp.sp_step_flag({"r": room(origin - pd.Timedelta(hours=1), size=0.3)}, origin) is False
    assert sp.sp_step_flag({}, origin) is False


def test_runner_is_incremental(synth_captures, tmp_path):
    out = tmp_path / "out"
    sp.run(synth_captures, out, arms=("base",))
    files = sorted(out.glob("rows_*.pkl"))
    mtimes = [f.stat().st_mtime_ns for f in files]
    status = sp.run(synth_captures, out, arms=("base",))
    assert [f.stat().st_mtime_ns for f in sorted(out.glob("rows_*.pkl"))] == mtimes
    assert status["processed"] == 0 and status["skipped_existing"] == 1


def test_training_frame_allows_unseeded(monkeypatch):
    seen = {}

    def fake_replay(root, rid, scratch, **kw):
        seen.update(kw)
        raise RuntimeError("stop here")

    monkeypatch.setattr(sp.cr, "replay_train", fake_replay)
    with pytest.raises(RuntimeError, match="stop here"):
        sp._training_frame("root", "rid")
    assert seen.get("allow_unseeded") is True


def test_one_failing_capture_does_not_stop_the_run(synth_captures, tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("caps failed")

    monkeypatch.setattr(sp, "caps_for", boom)
    status = sp.run(synth_captures, tmp_path / "out", arms=("base", "tpcap"))
    assert status["errors"] == 1 and status["processed"] == 0


def test_runner_reprocesses_when_arm_code_changes(synth_captures, tmp_path, monkeypatch):
    out = tmp_path / "out"
    sp.run(synth_captures, out, arms=("base",))
    (f,) = out.glob("rows_*.pkl")
    assert pd.read_pickle(f)["exp_code"].iloc[0] == sp.exp_code()
    monkeypatch.setattr(sp, "exp_code", lambda: "changed")
    status = sp.run(synth_captures, out, arms=("base",))
    assert status["processed"] == 1 and status["skipped_existing"] == 0
    assert pd.read_pickle(f)["exp_code"].iloc[0] == "changed"


def test_caps_cache_is_keyed_by_arm_code(monkeypatch, tmp_path):
    from pathlib import Path

    calls = []
    monkeypatch.setattr(
        sp,
        "training_caps",
        lambda r, rid, q=sp.TPCAP_Q: calls.append(rid) or {"thermal_pressure": {"q": 0.4, "max": 1, "share_pos": 0}},
    )
    monkeypatch.setattr(sp.cr, "reference_dir_for", lambda root, sc: Path("/x/retrain/R1.ref"))
    sp.caps_for("root", {}, tmp_path)
    monkeypatch.setattr(sp, "exp_code", lambda: "changed")
    sp.caps_for("root", {}, tmp_path)
    assert calls == ["R1", "R1"]
