"""A value that is missing is shown as unknown, never as 0 (01.8)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from energy_forecast.energy_forecast import BLOCK_SLOTS, EnergyForecast, _hourly_records, _num_or_none

from tests.test_energy_forecast import _FakeMqttSelf

NAN = float("nan")
DATA = {
    **{key: 1.0 for key in ("next_1h", "next_3h", "today", "tomorrow", "ev_today", "ev_yesterday")},
    "blocks_today": dict.fromkeys(BLOCK_SLOTS, 1.0),
    "blocks_tomorrow": dict.fromkeys(BLOCK_SLOTS, 1.0),
    **{key: 0.5 for key in ("mae_7d", "mae_30d", "mae_7d_pct", "mae_30d_pct")},
}


@pytest.fixture(params=[True, False], ids=["mqtt", "states"])
def app(request):
    return _FakeMqttSelf(mqtt_discovery=request.param)


def _state(app, unique_id):
    if not app._mqtt_discovery:
        return app._states[f"sensor.{unique_id}"]["state"]
    topic = f"homeassistant/energy_forecast/sensor/{unique_id}/state"
    return [p["payload"] for p in app._publishes if p["topic"] == topic][-1]


def _unknown(app):
    return "None" if app._mqtt_discovery else "unknown"  # Home Assistant shows the MQTT text None as unknown


@pytest.mark.parametrize("value", [None, NAN, math.inf, "abc"])
def test_num_or_none(value):
    assert _num_or_none(value) is None
    assert _num_or_none("1.5") == 1.5 and _num_or_none(np.float32(0)) == 0.0


@pytest.mark.parametrize("missing", ["absent", None, NAN, math.inf])
@pytest.mark.parametrize(
    "key, unique_id",
    [(k, f"energy_forecast_{k}") for k in ("next_1h", "today", "tomorrow", "ev_today", "ev_yesterday", "mae_7d")]
    + [("mae_30d_pct", "energy_forecast_relative_mae_30d")],
)
def test_missing_number_is_unknown(app, key, unique_id, missing):
    data = {k: v for k, v in DATA.items() if k != key}
    if missing != "absent":
        data[key] = missing
    EnergyForecast._publish(app, data)
    assert _state(app, unique_id) == _unknown(app)


def test_zero_stays_zero(app):
    EnergyForecast._publish(app, {**DATA, "today": 0.0, "ev_today": 0, "mae_7d": 0.0})
    for unique_id in ("energy_forecast_today", "energy_forecast_ev_today", "energy_forecast_mae_7d"):
        assert _state(app, unique_id) == "0.0"


def test_missing_block_is_unknown(app):
    blocks = {**DATA["blocks_today"], "03_06": NAN}
    del blocks["00_03"]
    EnergyForecast._publish(app, {**DATA, "blocks_today": blocks, "blocks_today_low": {"06_09": NAN}})
    assert _state(app, "energy_forecast_today_00_03") == _unknown(app)
    assert _state(app, "energy_forecast_today_03_06") == _unknown(app)
    assert _state(app, "energy_forecast_today_06_09_10th_pct") == _unknown(app)
    assert _state(app, "energy_forecast_today_06_09") == "1.0"


@pytest.mark.parametrize("mae", [None, NAN])
def test_missing_model_error_is_unknown(app, mae):
    app._ml_model.last_mae = mae
    EnergyForecast._publish(app, DATA)
    assert _state(app, "energy_forecast_model_mae") == _unknown(app)


def test_missing_accuracy_is_unknown(app):
    EnergyForecast._publish(app, DATA)
    assert _state(app, "energy_forecast_block_mae_7d") == _unknown(app)
    assert _state(app, "energy_forecast_daily_bias_30d") == _unknown(app)


def test_missing_scenario_hour_makes_its_totals_unknown(app):
    app._timezone, app._scenario_mqtt_discovered = "UTC", True
    start = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    kwh = np.ones(48)
    kwh[4] = NAN
    frame = pd.DataFrame(
        {"timestamp": pd.date_range(start, periods=48, freq="1h"), "predicted_kwh": kwh, "delta_kwh": 0.0}
    )
    EnergyForecast._publish_scenario_forecast(app, frame)
    assert _state(app, "energy_forecast_scenario_today") == _unknown(app)
    assert _state(app, "energy_forecast_scenario_today_03_06") == _unknown(app)
    assert _state(app, "energy_forecast_scenario_today_00_03") == "3.0"
    assert _state(app, "energy_forecast_scenario_tomorrow") == "24.0"


def test_missing_hour_is_left_out_of_the_records():
    times = pd.date_range("2026-12-23", periods=3, freq="1h").to_numpy()
    records = _hourly_records(times, np.array([1.0, NAN, 0.0]), "Europe/Zurich")
    assert [r["start"][11:13] for r in records] == ["00", "02"] and records[1]["kwh"] == 0.0


@pytest.mark.parametrize("actuals, expected", [(None, None), ("empty", None), ("read", 0.0)])
def test_charging_is_only_zero_if_the_actuals_were_read(actuals, expected):
    from tests.test_energy_forecast import _FakeSelf

    now = pd.Timestamp.now().floor("1h")
    frame = pd.DataFrame(
        {"timestamp": pd.date_range(end=now, periods=30, freq="1h"), "gross_kwh": 0.5}
    )  # with yesterday
    actuals = {None: None, "empty": frame.head(0), "read": frame}[actuals]
    predictions = pd.DataFrame({"timestamp": pd.date_range(now, periods=48, freq="1h"), "predicted_kwh": 1.0})
    fake = _FakeSelf()
    fake._ev_threshold, fake._ev_charger_kw = 7.0, 9.0
    result = EnergyForecast._aggregate(fake, predictions, actuals, None)
    assert (result["ev_today"], result["ev_yesterday"]) == (expected, expected)


@pytest.mark.parametrize(
    "now, last_actual, today, yesterday",
    [
        ("15:00", "today 14:00", 0.0, 0.0),
        ("00:30", "yesterday 23:00", 0.0, 0.0),  # the reset at midnight
        ("15:00", "yesterday 20:00", None, 0.0),
        ("15:00", "two days ago", None, None),
    ],
)
def test_charging_is_unknown_on_a_day_without_actuals(now, last_actual, today, yesterday):
    from tests.test_energy_forecast import _FakeSelf

    end = {
        "today 14:00": "2026-12-23 14:00",
        "yesterday 23:00": "2026-12-22 23:00",
        "yesterday 20:00": "2026-12-22 20:00",
        "two days ago": "2026-12-21 12:00",
    }[last_actual]
    actuals = pd.DataFrame({"timestamp": pd.date_range(end=end, periods=48, freq="1h"), "gross_kwh": 0.5})
    start = pd.Timestamp(f"2026-12-23 {now}")
    predictions = pd.DataFrame(
        {"timestamp": pd.date_range(start.floor("1h"), periods=48, freq="1h"), "predicted_kwh": 1.0}
    )
    fake = _FakeSelf()
    fake._ev_threshold, fake._ev_charger_kw = 7.0, 9.0
    result = EnergyForecast._aggregate(fake, predictions, actuals, None, now_aware=start.tz_localize("Europe/Zurich"))
    assert (result["ev_today"], result["ev_yesterday"]) == (today, yesterday)
