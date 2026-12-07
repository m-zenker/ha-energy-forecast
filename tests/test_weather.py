"""Tests for weather.py fetch functions.

Covers:
  - fetch_open_meteo: sunshine_duration, cloud_cover_pct, direct_radiation_wm2,
    past_days=3, graceful fallbacks, column contract, network errors
  - fetch_historical_weather: cloud_cover_pct and direct_radiation_wm2 columns
  - _supplement_from_open_meteo: historical tail prepended, SRG values preserved,
    cloud/radiation filled from Open-Meteo
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import requests
from energy_forecast import weather
from energy_forecast.weather import _supplement_from_open_meteo

# ── Helpers ───────────────────────────────────────────────────────────────────


def _make_response(hourly: dict) -> MagicMock:
    """Build a mock requests.Response returning the given hourly dict."""
    mock = MagicMock()
    mock.raise_for_status = MagicMock()
    mock.json.return_value = {"hourly": hourly}
    return mock


def _base_hourly(n: int = 4) -> dict:
    return {
        "time": [f"2026-03-12T{h:02d}:00" for h in range(n)],
        "temperature_2m": [5.0] * n,
        "precipitation": [0.0] * n,
        "windspeed_10m": [10.0] * n,
    }


def _full_hourly(n: int = 4) -> dict:
    """Base hourly dict including all new fields."""
    return {
        **_base_hourly(n),
        "sunshine_duration": [1800] * n,
        "cloud_cover": [50] * n,
        "direct_radiation": [200] * n,
    }


# ── fetch_open_meteo ──────────────────────────────────────────────────────────


class TestFetchOpenMeteo:
    def test_sunshine_duration_converted_to_minutes(self):
        """3600 seconds input must produce 60.0 minutes in sunshine_min."""
        hourly = {**_base_hourly(3), "sunshine_duration": [3600, 1800, 0]}
        with patch("requests.get", return_value=_make_response(hourly)):
            df = weather.fetch_open_meteo(47.0, 8.0)
        assert list(df["sunshine_min"]) == [60.0, 30.0, 0.0]

    def test_sunshine_populated_nonzero(self):
        """Regression: sunshine_min must not be a flat zero when API provides data."""
        hourly = {**_base_hourly(4), "sunshine_duration": [1200, 2400, 600, 0]}
        with patch("requests.get", return_value=_make_response(hourly)):
            df = weather.fetch_open_meteo(47.0, 8.0)
        assert df["sunshine_min"].sum() > 0

    def test_sunshine_missing_key_defaults_to_zero(self):
        """If sunshine_duration is absent from the response, sunshine_min defaults to 0."""
        hourly = _base_hourly(3)  # no sunshine_duration key
        with patch("requests.get", return_value=_make_response(hourly)):
            df = weather.fetch_open_meteo(47.0, 8.0)
        assert (df["sunshine_min"] == 0).all()

    def test_returns_expected_columns(self):
        """DataFrame must contain all four expected columns with consistent length."""
        n = 5
        hourly = {**_base_hourly(n), "sunshine_duration": [300] * n}
        with patch("requests.get", return_value=_make_response(hourly)):
            df = weather.fetch_open_meteo(47.0, 8.0)
        assert set(df.columns) >= {"timestamp", "temp_c", "precipitation_mm", "sunshine_min", "wind_kmh"}
        assert len(df) == n

    def test_network_error_returns_empty_dataframe(self):
        """On RequestException fetch_open_meteo must return an empty DataFrame."""
        import requests as req

        with patch("requests.get", side_effect=req.RequestException("timeout")):
            df = weather.fetch_open_meteo(47.0, 8.0)
        assert df.empty

    def test_network_error_returns_float_dtypes(self):
        """The failure fallback must be numeric, not object dtype (np.exp fails on object)."""
        import requests as req

        with patch("requests.get", side_effect=req.RequestException("timeout")):
            df = weather.fetch_open_meteo(47.0, 8.0)
        for col in weather._WEATHER_COLUMNS:
            if col != "timestamp":
                assert df[col].dtype == "float64", col

    def test_network_error_logs_warning(self, caplog):
        """A failed fetch must be visible in the log, not silently degrade to imputed weather."""
        import requests as req

        with patch("requests.get", side_effect=req.RequestException("timeout")):
            with caplog.at_level("WARNING", logger="energy_forecast"):
                weather.fetch_open_meteo(47.0, 8.0)
        assert any("Open-Meteo forecast fetch failed" in r.message for r in caplog.records)

    def test_network_error_returns_correct_columns(self):
        """On failure, returned DataFrame must have all weather columns even if empty."""
        import requests as req

        with patch("requests.get", side_effect=req.RequestException("timeout")):
            df = weather.fetch_open_meteo(47.0, 8.0)

        expected_cols = {
            "timestamp",
            "temp_c",
            "precipitation_mm",
            "sunshine_min",
            "wind_kmh",
            "cloud_cover_pct",
            "direct_radiation_wm2",
            "humidity",
        }
        assert df.empty
        assert expected_cols <= set(df.columns), f"Missing columns on failure return: {expected_cols - set(df.columns)}"

    def test_url_contains_sunshine_duration(self):
        """The outgoing URL must request sunshine_duration from the API."""
        hourly = {**_base_hourly(2), "sunshine_duration": [0, 0]}
        with patch("requests.get", return_value=_make_response(hourly)) as mock_get:
            weather.fetch_open_meteo(47.0, 8.0)
        called_url = mock_get.call_args[0][0]
        assert "sunshine_duration" in called_url

    def test_url_contains_past_days(self):
        """URL must include past_days=3 to anchor temp_rolling_3d."""
        with patch("requests.get", return_value=_make_response(_full_hourly(2))) as mock_get:
            weather.fetch_open_meteo(47.0, 8.0)
        assert "past_days=3" in mock_get.call_args[0][0]

    def test_url_contains_custom_past_days(self):
        """fetch_open_meteo must honour the past_days parameter in the URL."""
        with patch("requests.get", return_value=_make_response(_full_hourly(2))) as mock_get:
            weather.fetch_open_meteo(47.0, 8.0, past_days=7)
        assert "past_days=7" in mock_get.call_args[0][0]

    def test_past_days_default_is_3(self):
        """Default past_days must remain 3 so existing call sites are unaffected."""
        with patch("requests.get", return_value=_make_response(_full_hourly(2))) as mock_get:
            weather.fetch_open_meteo(47.0, 8.0)
        assert "past_days=3" in mock_get.call_args[0][0]

    def test_url_contains_cloud_cover_and_direct_radiation(self):
        with patch("requests.get", return_value=_make_response(_full_hourly(2))) as mock_get:
            weather.fetch_open_meteo(47.0, 8.0)
        url = mock_get.call_args[0][0]
        assert "cloud_cover" in url
        assert "direct_radiation" in url

    def test_cloud_cover_pct_parsed_correctly(self):
        hourly = {
            **_base_hourly(3),
            "sunshine_duration": [0] * 3,
            "cloud_cover": [10, 50, 90],
            "direct_radiation": [0] * 3,
        }
        with patch("requests.get", return_value=_make_response(hourly)):
            df = weather.fetch_open_meteo(47.0, 8.0)
        assert list(df["cloud_cover_pct"]) == [10, 50, 90]

    def test_direct_radiation_wm2_parsed_correctly(self):
        hourly = {
            **_base_hourly(3),
            "sunshine_duration": [0] * 3,
            "cloud_cover": [0] * 3,
            "direct_radiation": [100, 200, 300],
        }
        with patch("requests.get", return_value=_make_response(hourly)):
            df = weather.fetch_open_meteo(47.0, 8.0)
        assert list(df["direct_radiation_wm2"]) == [100, 200, 300]

    def test_new_columns_missing_key_fallback(self):
        """If cloud_cover or direct_radiation absent, columns default to NaN (not 0).

        NaN allows the safety-net median fill in _engineer_features to substitute
        a sensible value rather than treating missing data as "perfectly clear sky".
        """
        hourly = {**_base_hourly(3), "sunshine_duration": [0] * 3}  # no cloud/radiation
        with patch("requests.get", return_value=_make_response(hourly)):
            df = weather.fetch_open_meteo(47.0, 8.0)
        assert df["cloud_cover_pct"].isna().all()
        assert df["direct_radiation_wm2"].isna().all()

    def test_returns_all_expected_columns(self):
        with patch("requests.get", return_value=_make_response(_full_hourly(3))):
            df = weather.fetch_open_meteo(47.0, 8.0)
        expected = {
            "timestamp",
            "temp_c",
            "precipitation_mm",
            "sunshine_min",
            "wind_kmh",
            "cloud_cover_pct",
            "direct_radiation_wm2",
        }
        assert expected <= set(df.columns)

    def test_non_str_timezone_object_does_not_crash(self):
        """Regression (GitHub Discussion #15): see identical test in
        TestFetchHistoricalWeather -- same bug, same fix, other fetch fn.
        """
        from zoneinfo import ZoneInfo

        hourly = _base_hourly(3)
        with patch("requests.get", return_value=_make_response(hourly)):
            df = weather.fetch_open_meteo(47.0, 8.0, timezone=ZoneInfo("Europe/Zurich"))
        assert not df.empty


# ── fetch_historical_weather ──────────────────────────────────────────────────


class TestFetchHistoricalWeather:
    def _make_archive_response(self, n: int = 3) -> MagicMock:
        hourly = {
            "time": [f"2026-01-01T{h:02d}:00" for h in range(n)],
            "temperature_2m": [2.0] * n,
            "precipitation": [0.0] * n,
            "sunshine_duration": [600] * n,
            "windspeed_10m": [8.0] * n,
            "cloud_cover": [40] * n,
            "direct_radiation": [150] * n,
        }
        mock = MagicMock()
        mock.raise_for_status = MagicMock()
        mock.json.return_value = {"hourly": hourly}
        return mock

    def test_returns_new_columns(self):
        from datetime import date

        with patch("requests.get", return_value=self._make_archive_response()):
            df = weather.fetch_historical_weather(47.0, 8.0, date(2026, 1, 1), date(2026, 1, 1))
        assert "cloud_cover_pct" in df.columns
        assert "direct_radiation_wm2" in df.columns

    def test_new_columns_missing_key_fallback(self):
        """Archive response without cloud/radiation fields defaults to 0."""
        from datetime import date

        hourly = {
            "time": ["2026-01-01T00:00"],
            "temperature_2m": [2.0],
            "precipitation": [0.0],
            "sunshine_duration": [600],
            "windspeed_10m": [8.0],
            # no cloud_cover, no direct_radiation
        }
        mock = MagicMock()
        mock.raise_for_status = MagicMock()
        mock.json.return_value = {"hourly": hourly}
        with patch("requests.get", return_value=mock):
            df = weather.fetch_historical_weather(47.0, 8.0, date(2026, 1, 1), date(2026, 1, 1))
        # Fallback is NaN (not 0) so _engineer_features can substitute a sensible median.
        assert df["cloud_cover_pct"].isna().all()
        assert df["direct_radiation_wm2"].isna().all()

    def test_non_str_timezone_object_does_not_crash(self):
        """Regression (GitHub Discussion #15): a non-str timezone object
        (e.g. AppDaemon's get_timezone() returning a pytz tzinfo instead of
        str) must not reach urllib.parse.quote() raw -- it raises
        'TypeError: quote_from_bytes() expected bytes'. zoneinfo.ZoneInfo
        stands in for pytz's tzinfo (stdlib, same non-str/str() behavior).
        """
        from datetime import date
        from zoneinfo import ZoneInfo

        with patch("requests.get", return_value=self._make_archive_response()):
            df = weather.fetch_historical_weather(
                47.0, 8.0, date(2026, 1, 1), date(2026, 1, 1), timezone=ZoneInfo("Europe/Zurich")
            )
        assert not df.empty


# ── fetch_historical_weather retry/backoff (#97) ───────────────────────────────


def _http_error(status: int) -> requests.HTTPError:
    """Build an HTTPError carrying a real status code, matching what
    res.raise_for_status() attaches on an actual requests.Response. The
    bare-HTTPError("404")-style mocks used elsewhere in this file (see
    TestFetchOpenMeteoNetworkErrors) leave .response as None and must NOT be
    reused for these tests — see spec
    2026-09-27-openmeteo-archive-retry-backoff-design.md §5/§7 (findings
    SWE-1, Test-1, Test-2).
    """
    err = requests.HTTPError(f"{status} error")
    err.response = MagicMock(status_code=status)
    return err


class TestFetchHistoricalWeatherRetry:
    """#97 — bounded retry with exponential backoff on transient Archive API failures."""

    def _archive_response(self, n: int = 3) -> MagicMock:
        return TestFetchHistoricalWeather()._make_archive_response(n)

    def _dates(self):
        from datetime import date

        return date(2026, 1, 1), date(2026, 1, 1)

    def test_503_then_200_retries_once(self, monkeypatch):
        start, end = self._dates()
        sleeps = []
        monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))
        with patch("requests.get", side_effect=[_http_error(503), self._archive_response()]):
            df = weather.fetch_historical_weather(47.0, 8.0, start, end)
        assert not df.empty
        assert sleeps == [2]

    def test_three_503s_then_200_succeeds_on_last_attempt(self, monkeypatch):
        start, end = self._dates()
        sleeps = []
        monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))
        with patch(
            "requests.get",
            side_effect=[_http_error(503), _http_error(503), _http_error(503), self._archive_response()],
        ) as mock_get:
            df = weather.fetch_historical_weather(47.0, 8.0, start, end)
        assert not df.empty
        assert sleeps == [2, 4, 8]
        assert mock_get.call_count == 4

    def test_four_503s_exhausts_all_attempts(self, monkeypatch):
        start, end = self._dates()
        sleeps = []
        monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))
        with patch("requests.get", side_effect=[_http_error(503)] * 4) as mock_get:
            with pytest.raises(requests.HTTPError):
                weather.fetch_historical_weather(47.0, 8.0, start, end)
        assert mock_get.call_count == 4
        assert sleeps == [2, 4, 8]

    def test_attempt_count_follows_backoff_schedule(self, monkeypatch):
        """Spec §3 invites hand-editing the backoff constant; a longer schedule must add
        attempts, never IndexError (which the _retrain() caller does not catch)."""
        start, end = self._dates()
        sleeps = []
        monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))
        monkeypatch.setattr(weather, "_ARCHIVE_BACKOFF_S", (1, 1, 1, 1))
        with patch("requests.get", side_effect=[_http_error(503)] * 5) as mock_get:
            with pytest.raises(requests.HTTPError):
                weather.fetch_historical_weather(47.0, 8.0, start, end)
        assert mock_get.call_count == 5
        assert sleeps == [1, 1, 1, 1]

    def test_429_retried_like_5xx(self, monkeypatch):
        """New in rev. 2 — spec §7 finding SWE-3: 429 is the most realistic
        transient 4xx a free-tier API returns."""
        start, end = self._dates()
        monkeypatch.setattr("time.sleep", lambda s: None)
        with patch("requests.get", side_effect=[_http_error(429), self._archive_response()]):
            df = weather.fetch_historical_weather(47.0, 8.0, start, end)
        assert not df.empty

    def test_404_fails_immediately(self, monkeypatch):
        """The actual regression test for the status_code < 500 comparison
        (spec §7 finding Test-2) — must use _http_error(404), not a bare
        HTTPError, or this would pass for the wrong reason."""
        start, end = self._dates()
        sleeps = []
        monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))
        with patch("requests.get", side_effect=[_http_error(404)]) as mock_get:
            with pytest.raises(requests.HTTPError):
                weather.fetch_historical_weather(47.0, 8.0, start, end)
        assert mock_get.call_count == 1
        assert sleeps == []

    def test_response_none_fails_immediately(self, monkeypatch):
        """An HTTPError with no attached response object at all -- kept as its
        own test, separate from the 404 case above (spec §7 finding Test-5)."""
        start, end = self._dates()
        sleeps = []
        monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))
        bare_err = requests.HTTPError("unknown")  # .response defaults to None
        with patch("requests.get", side_effect=[bare_err]) as mock_get:
            with pytest.raises(requests.HTTPError):
                weather.fetch_historical_weather(47.0, 8.0, start, end)
        assert mock_get.call_count == 1
        assert sleeps == []

    def test_connection_error_then_200_retries(self, monkeypatch):
        start, end = self._dates()
        monkeypatch.setattr("time.sleep", lambda s: None)
        with patch("requests.get", side_effect=[requests.ConnectionError("no route"), self._archive_response()]):
            df = weather.fetch_historical_weather(47.0, 8.0, start, end)
        assert not df.empty

    def test_timeout_then_200_retries(self, monkeypatch):
        start, end = self._dates()
        monkeypatch.setattr("time.sleep", lambda s: None)
        with patch("requests.get", side_effect=[requests.Timeout("timed out"), self._archive_response()]):
            df = weather.fetch_historical_weather(47.0, 8.0, start, end)
        assert not df.empty

    def test_malformed_json_on_first_response_not_retried(self, monkeypatch):
        """Missing 'hourly' key is outside the retry loop's try block --
        must propagate immediately, not be retried (spec §2's stated scope)."""
        start, end = self._dates()
        sleeps = []
        monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))
        mock = MagicMock()
        mock.raise_for_status = MagicMock()
        mock.json.return_value = {"metadata": "no hourly key"}
        with patch("requests.get", side_effect=[mock]) as mock_get:
            with pytest.raises(KeyError):
                weather.fetch_historical_weather(47.0, 8.0, start, end)
        assert mock_get.call_count == 1
        assert sleeps == []


# ── _supplement_from_open_meteo ───────────────────────────────────────────────


def _make_srg_df(start: str, periods: int) -> pd.DataFrame:
    timestamps = pd.date_range(start, periods=periods, freq="1h")
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "temp_c": [10.0] * periods,
            "precipitation_mm": [0.0] * periods,
            "sunshine_min": [30.0] * periods,
            "wind_kmh": [5.0] * periods,
        }
    )


def _make_om_df(start: str, periods: int, cloud: float = 60.0, rad: float = 250.0) -> pd.DataFrame:
    timestamps = pd.date_range(start, periods=periods, freq="1h")
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "temp_c": [8.0] * periods,
            "precipitation_mm": [0.1] * periods,
            "sunshine_min": [20.0] * periods,
            "wind_kmh": [7.0] * periods,
            "cloud_cover_pct": [cloud] * periods,
            "direct_radiation_wm2": [rad] * periods,
        }
    )


class TestSupplementFromOpenMeteo:
    def test_historical_rows_prepended(self):
        """OM rows before the SRG window must appear in the combined output."""
        srg = _make_srg_df("2026-03-12 08:00", 48)
        # OM covers 72h before + 48h future overlap
        om = _make_om_df("2026-03-09 08:00", 72 + 48)
        result = _supplement_from_open_meteo(srg, om)
        assert result["timestamp"].min() < srg["timestamp"].min()

    def test_srg_temp_values_preserved(self):
        """SRG temp_c must not be overwritten by Open-Meteo values."""
        srg = _make_srg_df("2026-03-12 08:00", 4)
        om = _make_om_df("2026-03-12 06:00", 6)  # 2h hist + 4h overlap
        result = _supplement_from_open_meteo(srg, om)
        future_rows = result[result["timestamp"] >= srg["timestamp"].min()]
        assert (future_rows["temp_c"] == 10.0).all()

    def test_cloud_radiation_filled_from_om(self):
        """cloud_cover_pct and direct_radiation_wm2 must come from Open-Meteo."""
        srg = _make_srg_df("2026-03-12 08:00", 4)
        om = _make_om_df("2026-03-12 06:00", 6, cloud=75.0, rad=300.0)
        result = _supplement_from_open_meteo(srg, om)
        future_rows = result[result["timestamp"] >= srg["timestamp"].min()]
        assert (future_rows["cloud_cover_pct"] == 75.0).all()
        assert (future_rows["direct_radiation_wm2"] == 300.0).all()

    def test_empty_om_returns_srg_unchanged(self):
        """If Open-Meteo call failed (empty df), SRG result is returned as-is."""
        srg = _make_srg_df("2026-03-12 08:00", 4)
        result = _supplement_from_open_meteo(srg, pd.DataFrame())
        assert len(result) == len(srg)
        assert list(result["temp_c"]) == list(srg["temp_c"])

    def test_tz_aware_srg_timestamps_do_not_raise(self):
        """SRG v2 returns ISO timestamps with +01:00 offset; _supplement must not crash."""
        # Reproduce real SRG v2 date_time strings (tz-aware, UTC+1)
        tz_timestamps = pd.to_datetime(
            [
                "2026-03-12T08:00:00+01:00",
                "2026-03-12T09:00:00+01:00",
                "2026-03-12T10:00:00+01:00",
                "2026-03-12T11:00:00+01:00",
            ]
        )
        srg = pd.DataFrame(
            {
                "timestamp": tz_timestamps,
                "temp_c": [10.0] * 4,
                "precipitation_mm": [0.0] * 4,
                "sunshine_min": [30.0] * 4,
                "wind_kmh": [5.0] * 4,
            }
        )
        om = _make_om_df("2026-03-12 06:00", 6)
        result = _supplement_from_open_meteo(srg, om)
        # Must not raise; timestamps in result must be tz-naive
        assert result["timestamp"].dt.tz is None
        assert len(result) > 0

    def test_mixed_offset_srg_timestamps_do_not_raise(self):
        """SRG timestamps spanning DST boundary mix +01:00 and +02:00 offsets.
        _supplement must not raise 'Mixed timezones detected'."""
        # Simulates a forecast request straddling the spring-forward (CET→CEST)
        mixed_timestamps = [
            "2026-03-29T00:00:00+01:00",
            "2026-03-29T01:00:00+01:00",
            "2026-03-29T03:00:00+02:00",  # 02:00 doesn't exist; DST skips to 03:00
            "2026-03-29T04:00:00+02:00",
        ]
        srg = pd.DataFrame(
            {
                "timestamp": mixed_timestamps,
                "temp_c": [5.0] * 4,
                "precipitation_mm": [0.0] * 4,
                "sunshine_min": [0.0] * 4,
                "wind_kmh": [3.0] * 4,
            }
        )
        om = _make_om_df("2026-03-29 00:00", 6)
        result = _supplement_from_open_meteo(srg, om)
        assert result["timestamp"].dt.tz is None
        assert len(result) > 0


# ── fetch_forecast v2 ─────────────────────────────────────────────────────────


def _make_srg_v2_response(n: int = 3) -> MagicMock:
    """Mock for /forecastpoint/{id} — v2 flat hours array."""
    hours = [
        {
            "date_time": f"2026-03-12T{h:02d}:00:00+01:00",
            "TTT_C": 10,
            "RRR_MM": 1.5,
            "SUN_MIN": 30,
            "FF_KMH": 15,
        }
        for h in range(n)
    ]
    mock = MagicMock()
    mock.raise_for_status = MagicMock()
    mock.status_code = 200
    mock.json.return_value = {"hours": hours}
    return mock


def _make_geo_plz_response(geo_id: str = "46.9471,7.4440") -> MagicMock:
    mock = MagicMock()
    mock.raise_for_status = MagicMock()
    mock.json.return_value = [{"geolocation": {"id": geo_id}}]
    return mock


def _make_geo_latlon_response(geo_id: str = "46.9480,7.4474") -> MagicMock:
    mock = MagicMock()
    mock.raise_for_status = MagicMock()
    mock.json.return_value = [{"id": geo_id}]
    return mock


def _make_token_response() -> MagicMock:
    mock = MagicMock()
    mock.raise_for_status = MagicMock()
    mock.json.return_value = {"access_token": "test-token"}
    return mock


def _om_empty() -> MagicMock:
    mock = MagicMock()
    mock.raise_for_status = MagicMock()
    mock.json.return_value = {
        "hourly": {
            "time": [],
            "temperature_2m": [],
            "precipitation": [],
            "windspeed_10m": [],
            "sunshine_duration": [],
            "cloud_cover": [],
            "direct_radiation": [],
        }
    }
    return mock


class TestFetchForecastV2:
    def test_geolocation_resolved_via_latlon(self):
        """Geolocation must always be resolved via lat/lon (not PLZ) to match the registered station."""
        with (
            patch("requests.post", return_value=_make_token_response()),
            patch(
                "requests.get",
                side_effect=[
                    _make_geo_latlon_response(),
                    _make_srg_v2_response(),
                    _om_empty(),
                ],
            ) as mock_get,
        ):
            weather.fetch_forecast("3011", 46.9, 7.4, "key", "secret")
        first_url = mock_get.call_args_list[0][0][0]
        assert "geolocations" in first_url
        assert "latitude" in first_url

    def test_forecastpoint_called_with_id_from_latlon_lookup(self):
        """forecastpoint URL must use the id returned by the lat/lon lookup."""
        geo_id = "46.9480,7.4474"
        with (
            patch("requests.post", return_value=_make_token_response()),
            patch(
                "requests.get",
                side_effect=[
                    _make_geo_latlon_response(geo_id),
                    _make_srg_v2_response(),
                    _om_empty(),
                ],
            ) as mock_get,
        ):
            weather.fetch_forecast("3011", 46.9, 7.4, "key", "secret")
        forecast_url = mock_get.call_args_list[1][0][0]
        assert f"forecastpoint/{geo_id}" in forecast_url

    def test_empty_geo_response_falls_back_to_open_meteo(self):
        """If geolocation returns no hits, fall back to Open-Meteo."""
        empty_geo = MagicMock()
        empty_geo.raise_for_status = MagicMock()
        empty_geo.json.return_value = []
        with (
            patch("requests.post", return_value=_make_token_response()),
            patch("requests.get", side_effect=[empty_geo, _om_empty()]),
        ):
            df = weather.fetch_forecast("3011", 46.9, 7.4, "key", "secret")
        assert isinstance(df, pd.DataFrame)

    def test_rrr_mm_mapped_to_precipitation_mm(self):
        """v2 field RRR_MM must be read as precipitation_mm (not PRP_MM)."""
        with (
            patch("requests.post", return_value=_make_token_response()),
            patch(
                "requests.get",
                side_effect=[
                    _make_geo_latlon_response(),
                    _make_srg_v2_response(),
                    _om_empty(),
                ],
            ),
        ):
            df = weather.fetch_forecast("3011", 46.9, 7.4, "key", "secret")
        srg_rows = df[df["precipitation_mm"].notna()]
        assert not srg_rows.empty
        assert (srg_rows["precipitation_mm"] == 1.5).any()

    def test_no_credentials_returns_open_meteo(self):
        """Without credentials, must skip SRG entirely and call Open-Meteo."""
        with patch("requests.get", return_value=_make_response(_full_hourly(3))) as mock_get:
            df = weather.fetch_forecast("3011", 46.9, 7.4, None, None)
        assert not df.empty
        # Only one GET (Open-Meteo), no POST for auth
        assert mock_get.call_count == 1

    def test_fetch_forecast_timestamps_are_tz_naive(self):
        """fetch_forecast must always return tz-naive timestamps regardless of SRG offset strings."""
        # Use a non-empty OM response so _supplement_from_open_meteo runs its tz-strip path.
        om_mock = _make_response(_full_hourly(6))
        with (
            patch("requests.post", return_value=_make_token_response()),
            patch(
                "requests.get",
                side_effect=[
                    _make_geo_latlon_response(),
                    _make_srg_v2_response(3),
                    om_mock,
                ],
            ),
        ):
            df = weather.fetch_forecast("3011", 46.9, 7.4, "key", "secret")
        assert df["timestamp"].dt.tz is None

    def test_geolocation_cached_across_calls(self):
        """Geolocation lookup must be cached — second fetch_forecast call with same lat/lon skips geo lookup."""
        # Clear cache to ensure clean test state
        weather._srg_geo_id.clear()

        # First call: POST (token) + GET (geo) + GET (forecast) + GET (OM) = 4 requests
        # Second call: GET (forecast) + GET (OM) = 2 requests (NO geo lookup)
        # Total: 1 POST, 3 GETs for first call, 2 GETs for second = 5 GETs total
        geo_id = "46.9480,7.4474"
        with (
            patch("requests.post", return_value=_make_token_response()),
            patch(
                "requests.get",
                side_effect=[
                    # First call: geo + forecast + OM
                    _make_geo_latlon_response(geo_id),
                    _make_srg_v2_response(),
                    _om_empty(),
                    # Second call: forecast + OM (no geo)
                    _make_srg_v2_response(),
                    _om_empty(),
                ],
            ) as mock_get,
        ):
            # First call
            weather.fetch_forecast("3011", 46.9, 7.4, "key", "secret")
            # Second call with same lat/lon
            weather.fetch_forecast("3011", 46.9, 7.4, "key", "secret")

        # Verify first call included geolocation lookup
        geo_call = mock_get.call_args_list[0]
        assert "geolocations" in geo_call[0][0]

        # Verify second call skipped geolocation (should be forecast URL)
        # After first 3 GETs (geo, forecast, OM), next GET should be forecast directly
        second_forecast_call = mock_get.call_args_list[3]
        assert "forecastpoint" in second_forecast_call[0][0]

        # Verify geo cache is populated
        assert (46.9, 7.4) in weather._srg_geo_id
        assert weather._srg_geo_id[(46.9, 7.4)] == geo_id


# ── Stage 3: network failure scenarios (#78) ──────────────────────────────────


class TestFetchOpenMeteoNetworkErrors:
    """#78 — fetch_open_meteo must return empty DataFrame on all network/parse errors."""

    def test_http_404_returns_empty(self):
        """404 response → requests raises HTTPError (subclass of RequestException) → empty df."""
        import requests as req_mod

        mock_resp = MagicMock()
        mock_resp.raise_for_status.side_effect = req_mod.HTTPError("404")
        with patch("requests.get", return_value=mock_resp):
            df = weather.fetch_open_meteo(47.0, 8.0)
        assert df.empty

    def test_http_500_returns_empty(self):
        """500 response → HTTPError → empty df."""
        import requests as req_mod

        mock_resp = MagicMock()
        mock_resp.raise_for_status.side_effect = req_mod.HTTPError("500")
        with patch("requests.get", return_value=mock_resp):
            df = weather.fetch_open_meteo(47.0, 8.0)
        assert df.empty

    def test_connection_timeout_returns_empty(self):
        """requests.Timeout → empty df (Timeout is a subclass of RequestException)."""
        import requests as req_mod

        with patch("requests.get", side_effect=req_mod.Timeout("timed out")):
            df = weather.fetch_open_meteo(47.0, 8.0)
        assert df.empty

    def test_connection_error_returns_empty(self):
        """requests.ConnectionError → empty df."""
        import requests as req_mod

        with patch("requests.get", side_effect=req_mod.ConnectionError("no route")):
            df = weather.fetch_open_meteo(47.0, 8.0)
        assert df.empty

    def test_malformed_json_returns_empty(self):
        """Valid HTTP but invalid JSON (raises ValueError/KeyError) → empty df."""
        mock_resp = MagicMock()
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.side_effect = ValueError("not json")
        with patch("requests.get", return_value=mock_resp):
            df = weather.fetch_open_meteo(47.0, 8.0)
        assert df.empty

    def test_missing_hourly_key_returns_empty(self):
        """JSON without 'hourly' key → KeyError → empty df."""
        mock_resp = MagicMock()
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {"metadata": "no hourly key"}
        with patch("requests.get", return_value=mock_resp):
            df = weather.fetch_open_meteo(47.0, 8.0)
        assert df.empty


# ── L3: SRG token invalidation on 401 ────────────────────────────────────────


class TestSRGTokenInvalidation:
    """L3: _srg_token must be cleared when the forecast endpoint returns 401."""

    def setup_method(self):
        weather._srg_token = None
        weather._srg_token_expires_at = 0.0
        weather._srg_geo_id.clear()

    def teardown_method(self):
        weather._srg_token = None
        weather._srg_token_expires_at = 0.0
        weather._srg_geo_id.clear()

    def test_401_on_forecast_clears_token(self):
        """After a 401 on the forecast endpoint, _srg_token must be None."""
        import time

        import requests as req

        # Pre-set a "fresh" cached token so auth is skipped
        weather._srg_token = "stale_token"
        weather._srg_token_expires_at = time.monotonic() + 3600
        # Pre-set geo_id so the geo lookup is skipped too
        weather._srg_geo_id[(47.0, 8.0)] = "test_geo_id"

        # Mock requests.get to return a 401 response that raises on raise_for_status()
        mock_res = MagicMock()
        mock_res.status_code = 401
        http_err = req.HTTPError()
        http_err.response = mock_res
        mock_res.raise_for_status.side_effect = http_err

        with patch("requests.get", side_effect=[mock_res, _om_empty()]):
            result = weather.fetch_forecast("8000", 47.0, 8.0, "cid", "secret")

        # Token must be cleared
        assert weather._srg_token is None
        # Function must still return a DataFrame (Open-Meteo fallback)
        assert isinstance(result, pd.DataFrame)

    def test_non_401_does_not_clear_token(self):
        """A 503 (server error) must not clear the token — the token itself is valid."""
        import time

        import requests as req

        weather._srg_token = "valid_token"
        weather._srg_token_expires_at = time.monotonic() + 3600
        weather._srg_geo_id[(47.0, 8.0)] = "test_geo_id"

        mock_res = MagicMock()
        mock_res.status_code = 503
        err = req.HTTPError()
        err.response = mock_res
        mock_res.raise_for_status.side_effect = err

        with patch("requests.get", side_effect=[mock_res, _om_empty()]):
            weather.fetch_forecast("8000", 47.0, 8.0, "cid", "secret")

        # Token must be preserved so next call reuses it without re-auth
        assert weather._srg_token == "valid_token"


# ── forecast_covers (weather-outage handling, plan 2026-12-03-empty-weather-hold) ──


def _wx_frame(first: str, periods: int) -> pd.DataFrame:
    ts = pd.date_range(first, periods=periods, freq="1h")
    return pd.DataFrame({"timestamp": ts, "temp_c": 1.0, "precipitation_mm": 0.0})


class TestForecastCovers:
    START = pd.Timestamp("2026-12-02 22:00")
    END = pd.Timestamp("2026-12-03 23:00")

    def test_covers_false_for_empty_and_missing_column(self):
        assert not weather.forecast_covers(pd.DataFrame(columns=["timestamp"]), self.START, self.END)
        assert not weather.forecast_covers(pd.DataFrame(), self.START, self.END)

    def test_covers_false_for_past_tail_only(self):
        assert not weather.forecast_covers(_wx_frame("2026-11-29 22:00", 72), self.START, self.END)

    def test_covers_false_for_current_hour_only(self):
        assert not weather.forecast_covers(_wx_frame("2026-12-02 22:00", 1), self.START, self.END)

    def test_covers_true_through_end_of_tomorrow(self):
        assert weather.forecast_covers(_wx_frame("2026-11-29 22:00", 170), self.START, self.END)
