"""The home coordinates must not reach the log: users paste logs into public issues."""

from __future__ import annotations

import logging
from datetime import date
from unittest.mock import MagicMock

import pytest
import requests
from energy_forecast import weather

LAT, LON = 12.3456, 65.4321
_TEXT = f"for url: https://weather.example/v1?latitude={LAT}&longitude={LON}"


def _error(kind: str) -> requests.RequestException:
    if kind.startswith("http"):
        response = MagicMock(status_code=int(kind[4:]), text=_TEXT)
        return requests.HTTPError(f"{kind[4:]} Error {_TEXT}", response=response)
    return {"connection": requests.ConnectionError, "timeout": requests.Timeout}[kind](f"failed {_TEXT}")


def _response(payload=None, error: Exception | None = None) -> MagicMock:
    res = MagicMock(status_code=200, text=_TEXT)
    res.json.return_value = payload
    if isinstance(error, requests.HTTPError):
        res.raise_for_status.side_effect = error
    return res


def _install(monkeypatch, failing: str, error: Exception, open_meteo=None) -> None:
    """Let the request whose address contains *failing* fail; the others answer normally."""

    def get(url, **kwargs):
        if failing in url:
            if isinstance(error, requests.HTTPError):
                return _response(error=error)
            raise error
        if "geolocations" in url:
            return _response([{"id": "abc"}])
        return _response(open_meteo if open_meteo is not None else {"hourly": None})

    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(requests, "post", lambda *a, **k: _response({"access_token": "t"}))
    monkeypatch.setattr(weather.time, "sleep", lambda s: None)
    monkeypatch.setattr(weather, "_srg_token", None)
    monkeypatch.setattr(weather, "_srg_geo_id", {})


def _logged(caplog) -> str:
    return caplog.text + "".join(r.exc_text or "" for r in caplog.records)


def _assert_clean(text: str) -> None:
    assert str(LAT) not in text
    assert str(LON) not in text


_KINDS = ["http400", "http503", "connection", "timeout"]


@pytest.mark.parametrize("kind", _KINDS)
def test_archive_error_has_no_coordinates(monkeypatch, caplog, kind):
    error = _error(kind)
    _install(monkeypatch, "archive-api", error)
    caplog.set_level(logging.DEBUG)
    with pytest.raises(type(error)) as raised:
        weather.fetch_historical_weather(LAT, LON, date(2026, 1, 1), date(2026, 1, 2))
    logging.getLogger("energy_forecast").error("Retraining failed", exc_info=raised.value)
    _assert_clean(_logged(caplog) + str(raised.value))
    if kind.startswith("http"):
        assert raised.value.response.status_code == int(kind[4:])
        assert kind[4:] in str(raised.value)


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("failing", ["api.open-meteo.com", "geolocations", "forecastpoint"])
def test_forecast_error_has_no_coordinates(monkeypatch, caplog, kind, failing):
    _install(monkeypatch, failing, _error(kind))
    caplog.set_level(logging.DEBUG)
    srg = {} if failing == "api.open-meteo.com" else {"client_id": "i", "client_secret": "s"}
    assert weather.fetch_forecast("0000", LAT, LON, **srg).empty
    _assert_clean(_logged(caplog))
    assert any(r.levelno == logging.WARNING for r in caplog.records)


def test_unexpected_error_after_srg_failure_does_not_carry_it_along(monkeypatch, caplog):
    _install(monkeypatch, "geolocations", _error("http503"))

    def broken(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(weather, "fetch_open_meteo", broken)
    with pytest.raises(RuntimeError) as raised:
        weather.fetch_forecast("0000", LAT, LON, client_id="i", client_secret="s")
    assert raised.value.__context__ is None


@pytest.mark.parametrize("where", ["login", "forecast"])
def test_unreadable_srg_answer_logs_only_the_status(monkeypatch, caplog, where):
    _install(monkeypatch, "nothing", _error("timeout"))
    bad = _response()
    bad.json.side_effect = ValueError("no json")
    if where == "login":
        monkeypatch.setattr(requests, "post", lambda *a, **k: bad)
    else:
        real = requests.get
        monkeypatch.setattr(requests, "get", lambda url, **k: bad if "forecastpoint" in url else real(url, **k))
    weather.fetch_forecast("0000", LAT, LON, client_id="i", client_secret="s")
    _assert_clean(_logged(caplog))
    assert "HTTP 200" in caplog.text


@pytest.mark.parametrize(
    ("exc", "text"),
    [
        (_error("http503"), "HTTPError 503"),
        (requests.HTTPError(_TEXT), "HTTPError"),
        (_error("timeout"), "Timeout"),
        (KeyError("hourly"), "KeyError: 'hourly'"),
    ],
)
def test_describe_error(exc, text):
    assert weather.describe_error(exc) == text


def _validated_app(**changes):
    from energy_forecast.energy_forecast import EnergyForecast

    app = MagicMock()
    app._lat, app._lon, app._plz, app._timezone = LAT, LON, "9876", "Europe/Zurich"
    app._weight_halflife, app._ev_threshold, app._ev_charger_kw = 90, 7.0, 9.0
    app._adaptive_retrain_threshold, app._anomaly_sigma_threshold = 2.0, 3.0
    app._shap_top_n, app._model_archive_count = 5, 3
    app._solar_sensor, app._mqtt_discovery = None, False
    for name, value in changes.items():
        setattr(app, name, value)
    return lambda: EnergyForecast._validate_config(app)


def test_startup_log_has_no_location(caplog):
    caplog.set_level(logging.INFO)
    _validated_app()()
    assert "Config validated" in caplog.text
    _assert_clean(caplog.text)
    assert "9876" not in caplog.text


@pytest.mark.parametrize(("name", "value"), [("_lat", 123.4567), ("_lon", 234.5678)])
def test_range_error_does_not_repeat_the_value(name, value):
    with pytest.raises(ValueError) as raised:
        _validated_app(**{name: value})()
    assert str(value) not in str(raised.value)
