"""Histories that older versions stored in the unit of the sensor are converted once (p11)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest
from energy_forecast import ha_data, history_units, storage, weather
from energy_forecast.energy_forecast import EnergyForecast, RetrainResult
from energy_forecast.history_units import History, settle

from tests.test_backfill import _import_from_database
from tests.test_energy_forecast import _FakeRetrain
from tests.test_units import KWH, UnitApp
from tests.test_units import App as SensorApp

TZ = "Europe/Zurich"
NOW = datetime(2026, 12, 23, 12, 0, tzinfo=UTC)
TIMES = pd.date_range("2026-12-01", periods=3, freq="1h")


@pytest.fixture(autouse=True)
def _nothing_held():
    yield
    storage.hold_only({})


def _write(path, values, column="gross_kwh", **more):
    storage.write_csv(pd.DataFrame({"timestamp": TIMES, column: values, **more}), path)
    return path


def _main(folder, name="energy_history.csv"):
    return History(folder / name, "sensor.grid", "energy", ("gross_kwh",), limit=50.0)


def _tank(folder):
    return History(folder / "dhw_tank.csv", "sensor.tank", "temperature", ("buffer_temp",))


def _settle(folder, histories, unit, now=NOW):
    return settle(histories, folder / "units.json", lambda history: unit, TZ, now)


def _state(folder):
    return json.loads((folder / "units.json").read_text())


def _values(path, column="gross_kwh"):
    return pd.read_csv(path)[column].tolist()


@pytest.mark.parametrize("unit", ["kWh", ""])
def test_kwh_file_is_not_touched(tmp_path, unit):
    path = _write(tmp_path / "energy_history.csv", [1.0, 2.0, 3.0])
    before = path.read_bytes()
    assert _settle(tmp_path, [_main(tmp_path)], unit) == ([], False)
    assert path.read_bytes() == before and _state(tmp_path)["pending"] == []
    assert sorted(p.name for p in tmp_path.iterdir()) == ["energy_history.csv", "units.json"]


def test_mwh_file_is_converted_and_the_limit_applied(tmp_path):
    path = _write(tmp_path / "energy_history.csv", [0.001, 0.06, 0.002])
    old = path.read_bytes()
    assert len(_settle(tmp_path, [_main(tmp_path)], "MWh")[0]) == 1
    assert _values(path) == pytest.approx([1.0, 2.0])  # 60 kWh in one hour is a spike
    assert (tmp_path / "energy_history.csv.before-units").read_bytes() == old


def test_wh_file_is_set_aside(tmp_path):
    """Values from 50 Wh were dropped when they were stored, so the rest cannot be used."""
    path = _write(tmp_path / "energy_history.csv", [10.0, 20.0, 30.0])
    old = path.read_bytes()
    assert len(_settle(tmp_path, [_main(tmp_path)], "Wh")[0]) == 1
    assert not path.exists()
    assert (tmp_path / "energy_history.csv.before-units").read_bytes() == old


def test_fahrenheit_file_is_converted(tmp_path):
    path = _write(tmp_path / "dhw_tank.csv", [122.0, 50.0, None], "buffer_temp")
    _settle(tmp_path, [_tank(tmp_path)], "°F")
    assert _values(path, "buffer_temp")[:2] == pytest.approx([50.0, 10.0])


def test_climate_and_program_columns_survive(tmp_path):
    climate = _write(
        tmp_path / "climate_a.csv", [68.0] * 3, "current_temp", setpoint=[71.6] * 3, heating_power_request=[40] * 3
    )
    washer = _write(tmp_path / "sub_washer.csv", [0.001] * 3, "kwh", program=["Eco", "", "Eco"])
    history = History(
        climate, "climate.a", "temperature", ("current_temp", "setpoint"), optional_cols=("heating_power_request",)
    )
    _settle(tmp_path, [history], "°F")
    row = pd.read_csv(climate).iloc[0]
    assert [row["current_temp"], row["setpoint"], row["heating_power_request"]] == pytest.approx([20.0, 22.0, 40.0])
    (tmp_path / "units.json").unlink()
    _settle(tmp_path, [History(washer, "sensor.washer", "energy", ("kwh",), 50.0, text_cols=("program",))], "MWh")
    assert pd.read_csv(washer)["program"].fillna("").tolist() == ["Eco", "", "Eco"]


def test_second_start_changes_nothing(tmp_path):
    path = _write(tmp_path / "energy_history.csv", [0.001, 0.002, 0.003])
    _settle(tmp_path, [_main(tmp_path)], "MWh")
    once = path.read_bytes()
    assert _settle(tmp_path, [_main(tmp_path)], "MWh") == ([], False)
    (tmp_path / "units.json").unlink()  # not saved, for example because the disk was full
    assert _settle(tmp_path, [_main(tmp_path)], "MWh") == ([], False)
    assert path.read_bytes() == once


def test_interrupted_conversion_is_finished(tmp_path):
    """The copy was made, but the file itself was not converted yet."""
    path = _write(tmp_path / "energy_history.csv", [0.001, 0.002, 0.003])
    (tmp_path / "energy_history.csv.before-units").write_bytes(path.read_bytes())
    _settle(tmp_path, [_main(tmp_path)], "MWh")
    assert _values(path) == pytest.approx([1.0, 2.0, 3.0])


@pytest.mark.parametrize("name", ["energy_history.csv", "solar_production.csv"])
def test_later_unit_change_keeps_file(tmp_path, name):
    """After the first start every file is in kWh, whatever the sensor (or a new one) reports."""
    _settle(tmp_path, [], "kWh")
    path = _write(tmp_path / name, [1.0, 2.0, 3.0])
    assert _settle(tmp_path, [_main(tmp_path, name)], "Wh") == ([], False)
    assert _values(path) == [1.0, 2.0, 3.0]


@pytest.mark.parametrize("content", ["{", "[]", '{"pending": 5}', ""])
def test_damaged_units_file_sets_nothing_aside(tmp_path, content):
    path = _write(tmp_path / "energy_history.csv", [1.0, 2.0, 3.0])
    (tmp_path / "units.json").write_text(content)
    assert _settle(tmp_path, [_main(tmp_path)], "Wh") == ([], False)
    assert path.exists() and _state(tmp_path)["pending"] == []


@pytest.mark.parametrize("unit", [None, "kW"])
def test_file_with_an_unknown_unit_is_read_but_not_written(tmp_path, unit):
    """For a sensor in kWh nothing changes; for another one, old and new values must not mix in the file."""
    path = _write(tmp_path / "energy_history.csv", [0.001, 0.002, 0.003])
    before = path.read_bytes()
    assert _settle(tmp_path, [_main(tmp_path)], unit) == ([], True)
    assert _state(tmp_path)["pending"] == ["energy_history.csv"]
    rows = ha_data.fetch_energy_history(SensorApp(KWH, "kWh"), "sensor.grid", path)
    assert len(rows) == 3 + 4  # stored and new ones; the counter restart gives none
    assert path.read_bytes() == before

    changed, waiting = _settle(tmp_path, [_main(tmp_path)], "MWh")
    assert len(changed) == 1 and not waiting and _state(tmp_path)["pending"] == []
    ha_data.fetch_energy_history(SensorApp(KWH, "kWh"), "sensor.grid", path)
    assert len(_values(path)) == 3 + 4


def test_file_is_written_again_after_a_day(tmp_path):
    """The unit may never become known."""
    _write(tmp_path / "energy_history.csv", [1.0, 2.0, 3.0])
    assert _settle(tmp_path, [_main(tmp_path)], None) == ([], True)
    assert _settle(tmp_path, [_main(tmp_path)], None, NOW + timedelta(hours=23)) == ([], True)
    assert _settle(tmp_path, [_main(tmp_path)], None, NOW + timedelta(hours=25)) == ([], False)
    assert not storage.held(tmp_path / "energy_history.csv")


def test_waiting_survives_a_failed_save(tmp_path, monkeypatch):
    _write(tmp_path / "energy_history.csv", [1.0, 2.0, 3.0])
    monkeypatch.setattr(storage, "write_json", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    assert _settle(tmp_path, [_main(tmp_path)], None) == ([], True)


def test_crash_after_a_conversion_still_forces_the_retrain(tmp_path, monkeypatch):
    _write(tmp_path / "dhw_tank.csv", [122.0] * 3, "buffer_temp")
    real = storage.write_csv

    def crash(df, path):
        real(df, path)
        raise KeyboardInterrupt

    with monkeypatch.context() as mp, pytest.raises(KeyboardInterrupt):
        mp.setattr(storage, "write_csv", crash)
        _settle(tmp_path, [_tank(tmp_path)], "°F")
    _settle(tmp_path, [_tank(tmp_path)], "°F")
    assert history_units.retrain_needed(tmp_path / "units.json")
    assert _values(tmp_path / "dhw_tank.csv", "buffer_temp") == pytest.approx([50.0] * 3)


def test_new_installation_keeps_an_import(tmp_path):
    """The import tool can be faster than the first start of the app; its rows are in kWh already."""
    path = _import_from_database(tmp_path, "Wh")
    assert _settle(tmp_path, [_main(tmp_path)], "Wh") == ([], False)
    assert _values(path) == pytest.approx([2.0, 3.0])


def test_import_waits_until_an_old_file_is_converted(tmp_path):
    path = _write(tmp_path / "energy_history.csv", [0.001, 0.002, 0.003])
    before = path.read_bytes()
    with pytest.raises(RuntimeError, match="energy_forecast"):
        _import_from_database(tmp_path, "MWh")
    assert path.read_bytes() == before
    (tmp_path / "ha.db").unlink()
    _settle(tmp_path, [_main(tmp_path)], "MWh")
    _import_from_database(tmp_path, "MWh")


def test_import_waits_while_the_unit_of_its_file_is_unknown(tmp_path):
    path = _write(tmp_path / "energy_history.csv", [0.001, 0.002, 0.003])
    _settle(tmp_path, [_main(tmp_path)], None)
    storage.hold_only({})  # AppDaemon was restarted
    before = path.read_bytes()
    with pytest.raises(RuntimeError, match="energy_forecast"):
        _import_from_database(tmp_path, "MWh")
    assert path.read_bytes() == before


def test_import_never_touches_units_json(tmp_path):
    _settle(tmp_path, [], None)
    before = (tmp_path / "units.json").read_bytes()
    _import_from_database(tmp_path, "Wh")
    assert (tmp_path / "units.json").read_bytes() == before


def test_import_with_the_setting_does_not_wait(tmp_path):
    """With energy_unit, older versions stored kWh."""
    _write(tmp_path / "energy_history.csv", [1.0, 2.0, 3.0])
    path = _import_from_database(tmp_path, None, energy_unit="Wh")
    assert len(_values(path)) == 5


# ── In the app ───────────────────────────────────────────────────────────────


class App(UnitApp):
    def __init__(self, folder, energy_unit=None, **unit_of):
        super().__init__(folder, **unit_of)
        self._energy_unit = energy_unit
        self._cache_path_15m = folder / "energy_history_15m.csv"
        self._climate_entities = []
        self._retrain_first = False
        self.notes = []

    def _check_units(self):
        return EnergyForecast._check_units(self)

    def _settle_histories(self, **kwargs):
        return EnergyForecast._settle_histories(self, **kwargs)

    def get_state(self, entity, attribute=None):
        unit = super().get_state(entity)
        if attribute == "all":
            return None if unit is None else {"state": "5", "attributes": {"unit_of_measurement": unit}}
        return unit

    def call_service(self, service, **kwargs):
        if service.startswith("persistent_notification"):
            self.notes.append(kwargs)
            return {"success": True}
        return super().call_service(service, **kwargs)


def test_main_history_with_energy_unit_is_kept(tmp_path):
    """Older versions already converted the main meter by this setting."""
    path = _write(tmp_path / "energy_history.csv", [1.0, 2.0, 3.0])
    app = App(tmp_path, energy_unit="MWh", grid="MWh")
    app._settle_histories()
    assert _values(path) == [1.0, 2.0, 3.0] and not app._retrain_first


def test_every_history_is_known(tmp_path):
    app = App(tmp_path)
    app._grid_export_sensor, app._battery_charge_sensor = "sensor.export", "sensor.charge"
    app._battery_discharge_sensor, app._ev_charging_sensor = "sensor.discharge", "sensor.ev"
    app._physics_config = {"dhw_tank_temp_sensor": "sensor.tank", "heating_buffer_temp_sensor": "sensor.buffer"}
    app._climate_entities = ["climate.a"]
    names = {h.path.name for h in app._histories()}
    assert names == {
        "energy_history.csv", "energy_history_15m.csv", "solar_production.csv", "grid_export.csv", "battery_charge.csv",
        "battery_discharge.csv", "sub_washer.csv", "ev_ev.csv", "dhw_tank.csv", "physics_dhw_tank_tank.csv",
        "physics_heating_buffer_buffer.csv", "climate_a.csv",
    }  # fmt: skip


def test_converted_history_forces_retrain(tmp_path):
    """The old model learned the old values: nothing is published before a new one is trained."""
    _write(tmp_path / "solar_production.csv", [0.001] * 3, "kwh")
    app = App(tmp_path, solar="MWh")
    app._settle_histories()
    (note,) = app.notes
    assert "solar_production.csv" in note["message"]
    app._update_cb()
    assert (app.updates, app._forecast_available) == (0, False)

    again = App(tmp_path, solar="MWh")  # a restart before the training was done
    again._settle_histories()
    assert again._retrain_first and again.notes == []

    again._ml_model.retrain_reasons = list
    again._rolled_back_at = NOW
    again._maybe_startup_retrain({})
    assert (again.trainings, again.updates, again._forecast_available) == (1, 1, True)
    third = App(tmp_path, solar="MWh")
    third._settle_histories()
    assert not third._retrain_first


def test_failed_retrain_keeps_the_forecast_away(tmp_path):
    _write(tmp_path / "solar_production.csv", [0.001] * 3, "kwh")
    app = App(tmp_path, solar="MWh")
    app._settle_histories()
    app._retrain = lambda: (RetrainResult.NO_WEATHER, "")
    app._retrain_cb({})
    app._update_cb()
    assert app.updates == 0 and app._retrain_first


def test_unit_that_becomes_known_later(tmp_path):
    path = _write(tmp_path / "solar_production.csv", [0.001] * 3, "kwh")
    app = App(tmp_path, solar=None)
    app._settle_histories()
    app.timers.clear()
    app.unit_of["solar"] = "MWh"
    app._update_cb()
    assert _values(path, "kwh") == pytest.approx([1.0] * 3)
    assert app.updates == 0
    assert [callback.__name__ for callback, _ in app.timers.values()] == ["_retry_retrain_cb"]


def test_start_shows_no_old_forecast_after_a_conversion(tmp_path):
    app = App(tmp_path)
    app._retrain_first = True
    app._update_forecast_state(last_publish=datetime.now(UTC).isoformat())
    app._restore_forecast_state()
    assert app._forecast_available is False


def test_initialize_converts_before_the_forecast_state():
    from tests.test_energy_forecast_physics_config import _make_app

    app = _make_app({})
    app.initialize()
    names = [c[0] for c in app.mock_calls]
    assert names.index("_settle_histories") < names.index("_restore_forecast_state")
    app._settle_histories.assert_called_once_with()


def test_no_rollback_to_a_model_with_the_old_units(tmp_path):
    app = App(tmp_path)
    app._retrain_first, app._retrain_timer = True, 1
    app._ml_model.rollback_model = lambda: pytest.fail("rolled back")
    app._rollback_model_cb()
    assert app._retrain_timer == 1 and app.updates == 0


def test_retrain_settles_first(tmp_path):
    """The startup retrain can come before the first update."""
    path = _write(tmp_path / "solar_production.csv", [0.001] * 3, "kwh")
    app = App(tmp_path, solar=None)
    app._settle_histories()
    app.unit_of["solar"] = "MWh"
    app.timers.clear()
    app._retrain_cb({})
    assert _values(path, "kwh") == pytest.approx([1.0] * 3)
    assert (app.trainings, app._retrain_first, app.timers.keys() - {app._forecast_timer}) == (1, False, set())


def test_conversion_replaces_a_later_retry(tmp_path):
    _write(tmp_path / "solar_production.csv", [0.001] * 3, "kwh")
    app = App(tmp_path, solar=None)
    app._settle_histories()
    app._retrain_timer = app.run_in(app._retry_retrain_cb, 6 * 3600)
    app.unit_of["solar"] = "MWh"
    app._update_cb()
    assert [delay for _, delay in app.timers.values()] == [1]


def test_running_retrain_is_not_disturbed(tmp_path):
    path = _write(tmp_path / "solar_production.csv", [0.001] * 3, "kwh")
    app = App(tmp_path, solar=None)
    app._settle_histories()
    app.unit_of["solar"] = "MWh"
    with app._lock:
        app._update_cb()
    assert _values(path, "kwh") == [0.001] * 3


def test_retrain_with_an_entity_that_is_gone(tmp_path, monkeypatch):
    """A home with kWh only: a removed appliance must not stop the training, and its history is still used."""
    now = pd.Timestamp.now(tz=TZ).tz_localize(None).floor("1h")
    hours = pd.date_range(end=now - pd.Timedelta(hours=1), periods=24 * 5, freq="1h")
    storage.write_csv(pd.DataFrame({"timestamp": hours, "gross_kwh": 1.0}), tmp_path / "energy_history.csv")
    storage.write_csv(pd.DataFrame({"timestamp": hours, "kwh": 0.2, "program": ""}), tmp_path / "sub_washer.csv")
    app = App(tmp_path, grid=None, washer=None)
    app._settle_histories()
    assert app._histories_pending

    stub = _FakeRetrain(tmp_path / "energy_history.csv")
    stub._sub_energy_sensors = ["sensor.washer"]
    stub._sub_sensor_prefix = lambda e: "sub_washer"
    stub._sub_sensor_cache_path = lambda e: tmp_path / "sub_washer.csv"
    stub.get_history = lambda **kwargs: [[]]
    stub.get_state = lambda *a, **k: None
    known = pd.DataFrame({"timestamp": hours, "temp_c": 5.0})
    monkeypatch.setattr(weather, "fetch_historical_weather", lambda *a, **k: known)
    monkeypatch.setattr(weather, "fetch_open_meteo", lambda *a, **k: known)
    result, detail = EnergyForecast._retrain(stub)
    assert result is RetrainResult.OK, detail
    kwargs = stub._ml_model.train.call_args.kwargs
    assert len(kwargs["energy_df"]) == len(hours)
    assert any(len(df) == len(hours) for df in kwargs["sub_sensors_dict"].values())
