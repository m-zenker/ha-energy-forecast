"""Corrections to the local review fixes (second review, R1 to R9)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from energy_forecast import ha_data
from energy_forecast import model as model_mod
from energy_forecast.energy_forecast import EnergyForecast
from energy_forecast.model import EnergyForecastModel, _compute_likely_ev_hours
from energy_forecast.physics import ThermalPhysicsModel

from tests.test_energy_forecast import (
    TestFifteenMinCache as _RetrainDeps,
)
from tests.test_energy_forecast import (
    TestUpdateSensorsExcludedRanges as _UpdateDeps,
)
from tests.test_energy_forecast import (
    _FakeRetrain,
    _FakeSelf,
    _FakeUpdateSensors,
)
from tests.test_local_review_06_model_train import _forecast, _frames

TODAY = pd.Timestamp("2026-01-15")


# ── R1: an idle wallbox reports nothing, but has charged nothing either ──────


def _idle_day() -> tuple[pd.DataFrame, pd.DataFrame]:
    """1 kWh per hour until 16:00, 7.5 kWh at 15:00; last wallbox row at 10:00."""
    energy = pd.DataFrame({"timestamp": pd.date_range(TODAY, periods=16, freq="1h"), "gross_kwh": 1.0})
    energy.loc[15, "gross_kwh"] = 7.5
    wallbox = pd.DataFrame({"timestamp": pd.date_range(TODAY, periods=11, freq="1h"), "kwh": 0.0})
    return energy, wallbox


def test_idle_wallbox_heavy_hour_is_household():
    energy, wallbox = _idle_day()
    baseline, ev = ha_data.split_ev_charging_hybrid(energy, wallbox, 7.0, covered_until=TODAY + pd.Timedelta(hours=16))
    assert baseline["gross_kwh"].iloc[15] == pytest.approx(7.5)
    assert ev.empty


def test_unavailable_wallbox_uses_threshold():
    energy, wallbox = _idle_day()
    _, ev = ha_data.split_ev_charging_hybrid(energy, wallbox, 7.0, covered_until=None)
    assert ev["ev_source"].tolist() == ["threshold"]


def test_coverage_ends_at_the_later_of_row_and_covered_until():
    _, wallbox = _idle_day()
    last = TODAY + pd.Timedelta(hours=10)
    assert ha_data.ev_sensor_coverage(wallbox, covered_until=last + pd.Timedelta(hours=5))[1] == last + pd.Timedelta(
        hours=5
    )
    assert ha_data.ev_sensor_coverage(wallbox, covered_until=last - pd.Timedelta(hours=5))[1] == last


def _wallbox_app(state):
    return SimpleNamespace(
        _ev_charging_sensor="sensor.wallbox", _ev_last_known_hour=None, get_state=lambda entity: state["value"]
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("123.4", TODAY + pd.Timedelta(hours=14)),
        ("unavailable", None),
        ("unknown", None),
        ("nan", None),
        (None, None),
    ],
)
def test_ev_covered_until(value, expected):
    app = _wallbox_app({"value": value})
    assert EnergyForecast._ev_covered_until(app, TODAY + pd.Timedelta(hours=14, minutes=20)) == expected


def test_short_dropout_keeps_known_idle_hours():
    state = {"value": "123.4"}
    app = _wallbox_app(state)
    EnergyForecast._ev_covered_until(app, TODAY + pd.Timedelta(hours=14, minutes=1))
    state["value"] = "unavailable"
    later = EnergyForecast._ev_covered_until(app, TODAY + pd.Timedelta(hours=15, minutes=1))
    assert later == TODAY + pd.Timedelta(hours=14)


def test_aggregate_idle_wallbox():
    app = _FakeSelf()
    app._ev_threshold = 7.0
    app._ev_charger_kw = 9.0
    energy, wallbox = _idle_day()
    preds = pd.DataFrame({"timestamp": pd.date_range(TODAY, periods=48, freq="1h"), "predicted_kwh": np.ones(48)})
    now = TODAY + pd.Timedelta(hours=16)
    with patch("pandas.Timestamp.now") as mock_now:
        mock_now.return_value = now.tz_localize("Europe/Zurich")
        result = EnergyForecast._aggregate(
            app, preds, energy, live_temp=None, ev_actuals_df=wallbox, ev_covered_until=now
        )
    assert result["today"] == pytest.approx(15 * 1.0 + 7.5 + 8 * 1.0)
    assert result["ev_today"] == pytest.approx(0.0)


def test_standby_does_not_block_base_load_calibration():
    ts = pd.date_range("2026-06-01", periods=24 * 30, freq="1h")
    energy = pd.DataFrame({"timestamp": ts, "gross_kwh": 0.4})
    night = ts[(ts.hour >= 1) & (ts.hour < 5)]
    standby = pd.DataFrame({"timestamp": night, "gross_kwh": 0.01, "ev_source": "sensor"})
    cutoff = pd.Timestamp("2026-08-01")
    assert ThermalPhysicsModel._calibrate_base_load(None, energy, None, standby, cutoff) == pytest.approx(0.4)


def test_real_charging_still_leaves_base_load_calibration():
    ts = pd.date_range("2026-06-01", periods=24 * 30, freq="1h")
    energy = pd.DataFrame({"timestamp": ts, "gross_kwh": 0.4})
    night = ts[(ts.hour >= 1) & (ts.hour < 5)]
    charging = pd.DataFrame({"timestamp": night, "gross_kwh": 3.0, "ev_source": "sensor"})
    assert ThermalPhysicsModel._calibrate_base_load(None, energy, None, charging, pd.Timestamp("2026-08-01")) is None


def test_standby_is_subtracted_but_not_a_likely_charging_hour():
    ts = pd.date_range("2026-01-05", periods=24 * 56, freq="1h")
    energy = pd.DataFrame({"timestamp": ts, "gross_kwh": 0.4})
    wallbox = pd.DataFrame({"timestamp": ts, "kwh": np.where((ts.dayofweek == 0) & (ts.hour == 3), 0.01, 0.0)})
    baseline, ev = ha_data.split_ev_charging_hybrid(energy, wallbox, 7.0)
    assert baseline["gross_kwh"].iloc[3] == pytest.approx(0.39)
    assert _compute_likely_ev_hours(baseline, ev) == set()


# ── R2: one room without readings must not empty the indoor average ──────────


def _climate_app(*attributes: dict):
    """Fake app: one state per given attribute set, one hour apart, the last one an hour ago."""
    now = pd.Timestamp.now(tz="Europe/Zurich").floor("1h")
    states = [
        {
            "last_updated": (now - pd.Timedelta(hours=len(attributes) - i)).isoformat(),
            "state": "heat",
            "attributes": attrs,
        }
        for i, attrs in enumerate(attributes)
    ]
    return SimpleNamespace(get_history=lambda **kwargs: [states])


def _room_cache(tmp_path):
    path = tmp_path / "climate_room.csv"
    ts = pd.Timestamp.now(tz="Europe/Zurich").tz_localize(None).floor("1h") - pd.to_timedelta([2, 1, 0], unit="h")
    pd.DataFrame({"timestamp": ts, "current_temp": [20.0, 20.1, 20.2], "setpoint": 21.0}).to_csv(path, index=False)
    return path


READERS = [ha_data.fetch_climate_history, ha_data.fetch_recent_climate]


@pytest.mark.parametrize("reader", READERS)
@pytest.mark.parametrize("attrs", [{"friendly_name": "Room"}, {"temperature": 21.0}])
def test_room_without_temperature_keeps_cache(tmp_path, reader, attrs):
    path = _room_cache(tmp_path)
    before = path.read_text()
    result = reader(_climate_app(attrs, attrs), "climate.room", path)
    assert result["current_temp"].tolist() == [20.0, 20.1, 20.2]
    assert path.read_text() == before


@pytest.mark.parametrize("reader", READERS)
def test_room_never_read_is_empty(tmp_path, reader):
    path = tmp_path / "climate_room.csv"
    assert reader(_climate_app({"temperature": 21.0}), "climate.room", path).empty
    assert not path.exists()


@pytest.mark.parametrize("reader", READERS)
def test_partly_unavailable_room_is_kept(tmp_path, reader):
    app = _climate_app({"current_temperature": 20.0, "temperature": 21.0}, {"friendly_name": "Room"})
    result = reader(app, "climate.room", tmp_path / "climate_room.csv")
    assert result["current_temp"].tolist() == [20.0, 20.0]  # a missing hour carries the last reading


# ── R3: older AppDaemon versions return no result for a notification ─────────


def _daily_checks(monkeypatch, result, days: int) -> int:
    monkeypatch.setattr("energy_forecast.energy_forecast.__version__", "0.12.1")
    saved: dict = {}
    calls: list = []

    def call_service(service, **kwargs):
        calls.append(service)
        return result

    def save(state):
        saved.clear()
        saved.update(state)

    app = SimpleNamespace(
        call_service=call_service, _load_update_check_state=lambda: dict(saved), _save_update_check_state=save
    )
    response = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"tag_name": "v0.13.0"})
    with patch("requests.get", return_value=response):
        for _ in range(days):
            EnergyForecast._check_for_update_cb(app, {})
    return len(calls)


def test_update_without_result_is_sent_twice_then_silent(monkeypatch):
    assert _daily_checks(monkeypatch, None, 4) == 2


def test_update_failure_retries_every_time(monkeypatch):
    assert _daily_checks(monkeypatch, {"success": False}, 3) == 3


def test_update_success_is_sent_once(monkeypatch):
    assert _daily_checks(monkeypatch, {"success": True}, 3) == 1


def _health_app(result, problems: list[str]):
    app = _FakeSelf()
    calls: list = []

    def call_service(service, **kwargs):
        calls.append(service)
        return result

    app.call_service = call_service
    app._ml_model.health_problems.side_effect = lambda: list(problems)
    return app, calls


def test_health_without_result_is_sent_twice_then_silent():
    app, calls = _health_app(None, ["no bands"])
    for _ in range(4):
        EnergyForecast._report_model_health(app)
    assert len(calls) == 2


def test_health_new_problem_is_sent_again():
    problems = ["no bands"]
    app, calls = _health_app(None, problems)
    for _ in range(3):
        EnergyForecast._report_model_health(app)
    problems.append("no day types")
    for _ in range(3):
        EnergyForecast._report_model_health(app)
    assert len(calls) == 4


def test_health_failure_retries_every_time():
    app, calls = _health_app({"success": False}, ["no bands"])
    for _ in range(3):
        EnergyForecast._report_model_health(app)
    assert len(calls) == 3


# ── R4: the 70 % humidity default belongs to the training only ───────────────


def test_missing_humidity_uses_trained_median_when_forecasting(tmp_path):
    energy, weather = _frames()
    weather["humidity"] = 55.0
    m = EnergyForecastModel(tmp_path)
    m.train(energy, weather, None, weight_halflife_days=0)
    future = _forecast(weather)
    future["humidity"] = np.nan
    X = m._prepare_prediction_X(future, None, None)[1]
    assert set(X["humidity"]) == {55.0}


def test_training_without_humidity_leaves_no_invented_values(tmp_path):
    energy, weather = _frames()
    weather["humidity"] = np.nan
    m = EnergyForecastModel(tmp_path)
    m.train(energy, weather, None, weight_halflife_days=0)
    assert m.model is not None
    assert m._feature_medians["humidity"] == 70.0
    assert weather["humidity"].isna().all()
    assert m._weather_tail["humidity"].isna().all()


# ── R5: a retrain that yields no model must not change the one in use ────────

_IN_USE = (
    "model",
    "_clusterer",
    "_regime_model",
    "_enable_regimes",
    "_regime_count",
    "_regime_mode",
    "_regime_oof_acc",
    "_regime_oof_majority",
    "_likely_ev_hours",
    "_feature_medians",
    "_feature_medians_by_how",
)


def _trained_with_regimes(tmp_path):
    energy, weather = _frames()
    m = EnergyForecastModel(tmp_path)
    m.train(energy, weather, None, enable_regimes=True, regime_count=2, weight_halflife_days=0)
    assert m._regime_model is not None
    return m, energy, weather


def _in_use(m) -> dict:
    return {name: getattr(m, name) for name in _IN_USE}


def test_skipped_retrain_keeps_regime_model(tmp_path, monkeypatch):
    m, energy, weather = _trained_with_regimes(tmp_path)
    before = _in_use(m)
    monkeypatch.setattr(model_mod, "MIN_TRAINING_ROWS", 10_000)
    m.train(energy, weather, None, enable_regimes=True, regime_count=3, weight_halflife_days=0)
    assert all(getattr(m, name) is value for name, value in before.items())


def test_failed_fit_keeps_regime_model(tmp_path, monkeypatch):
    m, energy, weather = _trained_with_regimes(tmp_path)
    before = _in_use(m)

    def broken(*args, **kwargs):
        raise RuntimeError("fit failed")

    monkeypatch.setattr(model_mod, "_build_model", broken)
    with pytest.raises(RuntimeError):
        m.train(energy, weather, None, enable_regimes=True, regime_count=3, weight_halflife_days=0)
    assert all(getattr(m, name) is value for name, value in before.items())


def test_retrain_without_regimes_keeps_the_stored_objects(tmp_path):
    m, energy, weather = _trained_with_regimes(tmp_path)
    clusterer, regime_model = m._clusterer, m._regime_model
    m.train(energy, weather, None, enable_regimes=False, weight_halflife_days=0)
    assert m._enable_regimes is False
    assert m._clusterer is clusterer
    assert m._regime_model is regime_model


# ── R6: a rollback must not lose the current model when copying fails ────────


def _model_files(folder) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()}


def _two_trainings(tmp_path):
    energy, weather = _frames()
    m = EnergyForecastModel(tmp_path)
    m.train(energy, weather, None, weight_halflife_days=0)
    m.train(energy, weather, None, enable_regimes=True, regime_count=2, weight_halflife_days=0)
    return m


def test_rollback_copy_error_keeps_current_model(tmp_path, monkeypatch):
    m = _two_trainings(tmp_path)
    before, model = _model_files(tmp_path), m.model
    real_copy, copied = model_mod.shutil.copy2, []

    def disk_full(src, dst):
        if copied:
            raise OSError("No space left on device")
        copied.append(src)
        return real_copy(src, dst)

    monkeypatch.setattr(model_mod.shutil, "copy2", disk_full)
    assert m.rollback_model() is False
    assert _model_files(tmp_path) == before
    assert m.model is model
    assert not (tmp_path / ".rollback").exists()


def test_rollback_still_removes_files_of_the_replaced_model(tmp_path):
    m = _two_trainings(tmp_path)
    assert (tmp_path / "regime_model.pkl").exists()
    (tmp_path / ".rollback").mkdir()  # left over from a crash
    (tmp_path / ".rollback" / "old.pkl").write_bytes(b"x")
    assert m.rollback_model() is True
    assert not (tmp_path / "regime_model.pkl").exists()
    assert not (tmp_path / "old.pkl").exists()
    assert not (tmp_path / ".rollback").exists()
    assert m.health_problems() == []


# ── R7: commas in the reason of any excluded range ───────────────────────────


def _ranges(tmp_path, text: str | bytes, caplog=None):
    import logging

    path = tmp_path / "excluded_ranges.csv"
    path.write_bytes(text if isinstance(text, bytes) else text.encode())
    return ha_data.load_excluded_ranges(path, "Europe/Zurich", logging.getLogger("energy_forecast"))


def test_comma_in_second_reason(tmp_path):
    ranges = _ranges(
        tmp_path, "start,end,reason\n2026-01-01,2026-01-02,frost\n2026-02-01,2026-02-02,meter fault, replaced\n"
    )
    assert [r[2] for r in ranges] == ["frost", "meter fault, replaced"]
    assert ranges[1][0] == pd.Timestamp("2026-02-01")


def test_quoted_reason(tmp_path):
    ranges = _ranges(tmp_path, 'start,end,reason\n2026-01-01,2026-01-02,"meter fault, replaced"\n')
    assert ranges[0][2] == "meter fault, replaced"


def test_short_row(tmp_path):
    ranges = _ranges(tmp_path, "start,end,reason\n2026-01-01,2026-01-02\n")
    assert [r[2] for r in ranges] == [""]


def test_byte_order_mark(tmp_path):
    assert len(_ranges(tmp_path, b"\xef\xbb\xbfstart,end,reason\n2026-01-01,2026-01-02,frost\n")) == 1


def test_blank_line(tmp_path, caplog):
    assert len(_ranges(tmp_path, "start,end,reason\n\n2026-01-01,2026-01-02,frost\n\n")) == 1
    assert not caplog.records


def test_surplus_field_without_reason_column(tmp_path):
    assert len(_ranges(tmp_path, "start,end\n2026-01-01,2026-01-02,frost, hail\n")) == 1


def test_unreadable_csv_is_no_exclusion(tmp_path, monkeypatch, caplog):
    import csv

    def broken(*args, **kwargs):
        raise csv.Error("line contains NUL")

    monkeypatch.setattr(csv, "reader", broken)
    assert _ranges(tmp_path, "start,end,reason\n2026-01-01,2026-01-02,frost\n") == []
    assert "unreadable" in caplog.text


# ── R9: a hot-water schedule saved by an older version ───────────────────────


def _physics(tmp_path, committed) -> ThermalPhysicsModel:
    import json

    (tmp_path / "physics_schedule.json").write_text(json.dumps({"committed_override": committed}))
    return ThermalPhysicsModel(tmp_path, {})


@pytest.mark.parametrize(
    "committed",
    [
        {"comfort_boost": ["2026-01-15", 99, 55.0]},
        {"comfort_boost": ["x", 5, 55.0]},
        {"comfort_boost": ["2026-01-15", 5, None]},
        {"comfort_boost": ["2026-01-15", 5, "hot"]},
        {"comfort_boost": ["2026-01-15", float("inf"), 55.0]},
        {"comfort_boost": "abc"},
        {"legionella": ["2026-01-15"]},
        {"legionella": ["2026-01-15", 99]},
        "abc",
        ["comfort_boost"],
    ],
)
def test_bad_saved_override_is_dropped(tmp_path, caplog, committed):
    assert _physics(tmp_path, committed).schedule["committed_override"] is None
    assert len([r for r in caplog.records if r.levelname == "WARNING"]) == 1


def test_good_saved_override_is_kept_next_to_a_bad_one(tmp_path):
    good = ["2026-01-15", 5]
    pm = _physics(tmp_path, {"legionella": good, "comfort_boost": ["2026-01-15", 5, "hot"]})
    assert pm.schedule["committed_override"] == {"legionella": good}


def test_commit_with_an_infinite_hour_is_skipped(tmp_path):
    pm = _physics(tmp_path, None)
    pm.commit_dhw_schedule({"legionella": ("2026-01-15", float("inf"))})
    assert pm.schedule["committed_override"] is None


# ── Branch review: the wallbox rule through the whole update and retrain ─────


def _idle_wallbox_history():
    """Thirty days; the wallbox reported last ten days ago; one heavy household hour three hours ago."""
    now = pd.Timestamp.now(tz="Europe/Zurich").tz_localize(None).floor("1h")
    ts = pd.date_range(now - pd.Timedelta(days=30), now - pd.Timedelta(hours=1), freq="1h")
    energy = pd.DataFrame({"timestamp": ts, "gross_kwh": 1.0})
    energy.loc[len(energy) - 3, "gross_kwh"] = 7.5
    wallbox = pd.DataFrame({"timestamp": ts[: 20 * 24], "kwh": 0.01})  # standby power only
    return now, energy, wallbox


def _with_real_wallbox_rule(stub, state="123.4"):
    stub._ev_charging_sensor = "sensor.wallbox"
    stub._ev_last_known_hour = None
    stub.get_state = lambda entity_id, **kwargs: state if entity_id == "sensor.wallbox" else None
    stub._ev_charging_cache_path = lambda: stub._cache_path.parent / "ev.csv"
    stub._ev_covered_until = lambda *args, **kwargs: EnergyForecast._ev_covered_until(stub, *args, **kwargs)
    return stub


def _heavy_hours(df) -> list[float]:
    return df.loc[df["gross_kwh"] > 2, "gross_kwh"].tolist()


def test_retrain_keeps_heavy_household_hour(tmp_path, monkeypatch, caplog):
    now, energy, wallbox = _idle_wallbox_history()
    split = ha_data.split_ev_charging
    _RetrainDeps()._patch_retrain_deps(monkeypatch)
    monkeypatch.setattr(ha_data, "split_ev_charging", split)
    monkeypatch.setattr(ha_data, "fetch_energy_history", lambda *a, **k: energy.copy())
    monkeypatch.setattr(ha_data, "fetch_sub_sensor_history", lambda *a, **k: wallbox.copy())
    recent = energy[["timestamp"]].assign(temp_c=5.0)
    monkeypatch.setattr("energy_forecast.weather.fetch_open_meteo", lambda *a, **k: recent)
    stub = _with_real_wallbox_rule(_FakeRetrain(tmp_path / "energy_history.csv"))
    caplog.set_level("INFO")
    EnergyForecast._retrain(stub)
    kwargs = stub._ml_model.train.call_args.kwargs
    assert _heavy_hours(kwargs["energy_df"]) == [7.5]
    assert len(kwargs["energy_df"]) == len(energy)  # no neighbours of an inferred charging hour dropped
    assert set(kwargs["ev_df"]["ev_source"]) == {"sensor"}
    assert "EV filter: 0 charging hours" in caplog.text


@pytest.mark.parametrize(("failed", "expected"), [(False, [7.5]), (True, [])])
def test_update_keeps_heavy_household_hour(tmp_path, monkeypatch, failed, expected):
    """Only if the wallbox request worked: without an answer, nobody knows whether the car was charging."""
    now, energy, wallbox = _idle_wallbox_history()
    wallbox.attrs["request_failed"] = failed
    split = ha_data.split_ev_charging
    _UpdateDeps()._patch_update_sensors_deps(monkeypatch, energy, tmp_path)
    monkeypatch.setattr(ha_data, "split_ev_charging", split)
    monkeypatch.setattr(ha_data, "fetch_recent_sub_sensor", lambda *a, **k: wallbox)
    stub = _with_real_wallbox_rule(_FakeUpdateSensors(tmp_path / "energy_history.csv"))
    seen = {}
    real = stub._aggregate

    def aggregate(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    stub._aggregate = aggregate
    EnergyForecast._update_sensors(stub)
    assert _heavy_hours(stub._cached_recent_actuals) == expected
    assert seen["ev_covered_until"] == (None if failed else now)


def test_retrain_log_describes_weather_errors(tmp_path, monkeypatch, caplog):
    import requests
    from energy_forecast import weather

    _RetrainDeps()._patch_retrain_deps(monkeypatch)

    def failed(*args, **kwargs):
        raise requests.ConnectionError("for url: https://weather.example/?latitude=12.3456")

    monkeypatch.setattr(weather, "fetch_historical_weather", failed)
    EnergyForecast._retrain(_FakeRetrain(tmp_path / "energy_history.csv"))
    assert "Historical weather fetch failed" in caplog.text
    assert "12.3456" not in caplog.text


@pytest.mark.parametrize("fetch", [ha_data.fetch_sub_sensor_history, ha_data.fetch_recent_sub_sensor])
@pytest.mark.parametrize(("answer", "failed"), [(TimeoutError(), True), ([[]], False)])
def test_failed_request_differs_from_no_new_values(tmp_path, fetch, answer, failed):
    path = tmp_path / "ev.csv"
    pd.DataFrame({"timestamp": ["2026-01-01 10:00:00"], "kwh": [0.5]}).to_csv(path, index=False)

    def get_history(**kwargs):
        if isinstance(answer, Exception):
            raise answer
        return answer

    df = fetch(SimpleNamespace(get_history=get_history), "sensor.wallbox", path)
    assert len(df) == 1
    assert df.attrs["request_failed"] is failed


# ── Branch review: health notification without a result ──────────────────────


def test_short_problem_is_dismissed_without_result():
    problems: list[str] = []
    app, calls = _health_app(None, problems)
    for state in ([], [], ["no bands"], [], [], []):
        problems[:] = state
        EnergyForecast._report_model_health(app)
    assert calls[-1] == "persistent_notification/dismiss"
    n = len(calls)
    EnergyForecast._report_model_health(app)
    assert len(calls) == n


def test_short_recovery_does_not_hide_the_problem():
    problems: list[str] = []
    app, calls = _health_app(None, problems)
    for state in (["no bands"], ["no bands"], [], ["no bands"], ["no bands"]):
        problems[:] = state
        EnergyForecast._report_model_health(app)
    assert calls[-1] == "persistent_notification/create"


# ── Branch review: excluded ranges and coordinates ───────────────────────────


def test_unclosed_quote_does_not_swallow_the_next_ranges(tmp_path):
    ranges = _ranges(
        tmp_path,
        'start,end,reason\n2026-01-01,2026-01-02,"frost\n2026-02-01,2026-02-02,"a" b, c\n2026-03-01,2026-03-02,x\n',
    )
    assert [r[0].month for r in ranges] == [1, 2, 3]


def test_line_with_only_spaces_is_skipped(tmp_path, caplog):
    assert len(_ranges(tmp_path, "start,end,reason\n   \n2026-01-01,2026-01-02,frost\n")) == 1
    assert not caplog.records
