"""Tests for scripts/analyze_energy_signature.py (pure functions on synthetic frames, no network)."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

_REPO_ROOT = pathlib.Path(__file__).parent.parent


@pytest.fixture(scope="module")
def sig():
    script_path = _REPO_ROOT / "scripts" / "analyze_energy_signature.py"
    spec = importlib.util.spec_from_file_location("analyze_energy_signature", script_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["analyze_energy_signature"] = mod
    spec.loader.exec_module(mod)
    yield mod
    del sys.modules["analyze_energy_signature"]


def _hourly(start: str, hours: int, value: float, col: str = "gross_kwh") -> pd.DataFrame:
    ts = pd.date_range(start, periods=hours, freq="h")
    return pd.DataFrame({"timestamp": ts, col: value})


def _weather(days: dict[str, float]) -> pd.DataFrame:
    frames = [pd.DataFrame({"timestamp": pd.date_range(d, periods=24, freq="h"), "temp_c": t}) for d, t in days.items()]
    return pd.concat(frames, ignore_index=True)


_NO_COMPONENTS = {"heating": None, "dhw": None, "appliances": None}


# ── Task 1: build_daily ───────────────────────────────────────────────────────


def test_build_daily_sums_and_hdd(sig):
    energy = _hourly("2026-01-05", 48, 1.0)
    weather = _weather({"2026-01-05": 5.0, "2026-01-06": 20.0})
    d = sig.build_daily(energy, weather, _NO_COMPONENTS)
    assert list(d["total_kwh"]) == [24.0, 24.0]
    assert list(d["hdd"]) == [10.0, 0.0]
    assert list(d["temp_mean"]) == [5.0, 20.0]
    assert d.index.name == "date"


def test_build_daily_drops_thin_days(sig):
    energy = pd.concat([_hourly("2026-01-05", 19, 1.0), _hourly("2026-01-06", 20, 1.0)], ignore_index=True)
    weather = _weather({"2026-01-05": 5.0, "2026-01-06": 5.0})
    d = sig.build_daily(energy, weather, _NO_COMPONENTS)
    assert list(d.index) == [pd.Timestamp("2026-01-06")]
    assert d.loc["2026-01-06", "total_kwh"] == 24.0
    assert d.loc["2026-01-06", "hours"] == 20


def test_build_daily_dst_short_day_scaled(sig):
    # 2026-03-29 has 23 local hours (spring forward); naive local timestamps skip 02:00
    ts = [t for t in pd.date_range("2026-03-29", periods=24, freq="h") if t.hour != 2]
    energy = pd.DataFrame({"timestamp": ts, "gross_kwh": 1.0})
    weather = _weather({"2026-03-29": 10.0})
    d = sig.build_daily(energy, weather, _NO_COMPONENTS)
    assert d.loc["2026-03-29", "total_kwh"] == pytest.approx(24.0)


def test_build_daily_component_nan_before_start(sig):
    energy = _hourly("2026-01-05", 48, 1.0)
    weather = _weather({"2026-01-05": 5.0, "2026-01-06": 5.0})
    heating = _hourly("2026-01-06", 24, 0.5, col="kwh")
    d = sig.build_daily(energy, weather, {"heating": heating, "dhw": None, "appliances": None})
    assert np.isnan(d.loc["2026-01-05", "heating_kwh"])
    assert np.isnan(d.loc["2026-01-05", "rest_kwh"])
    assert d.loc["2026-01-06", "heating_kwh"] == 12.0


def test_build_daily_rest_is_total_minus_components(sig):
    energy = _hourly("2026-01-05", 24, 1.0)
    weather = _weather({"2026-01-05": 5.0})
    comps = {
        "heating": _hourly("2026-01-05", 24, 0.25, col="kwh"),
        "dhw": _hourly("2026-01-05", 24, 0.125, col="kwh"),
        "appliances": _hourly("2026-01-05", 24, 0.0, col="kwh"),
    }
    d = sig.build_daily(energy, weather, comps)
    assert d.loc["2026-01-05", "rest_kwh"] == pytest.approx(24.0 - 6.0 - 3.0)


def test_build_daily_appliances_added_to_total(sig):
    energy = _hourly("2026-01-05", 24, 1.0)
    weather = _weather({"2026-01-05": 5.0})
    appl = pd.DataFrame({"timestamp": [pd.Timestamp("2026-01-05 10:00")], "kwh": [0.5]})
    d = sig.build_daily(energy, weather, {"heating": None, "dhw": None, "appliances": appl})
    assert d.loc["2026-01-05", "total_kwh"] == pytest.approx(24.5)


# ── Task 2: fit_signature / compare ───────────────────────────────────────────


def _daily(start: str, n: int, hdd_lo: float = 0.0, hdd_hi: float = 12.0, scale: float = 1.0, seed: int = 0):
    """Synthetic daily frame: total = (10 + 2·hdd)·scale + N(0, 1); heating = 2·hdd·scale."""
    rng = np.random.default_rng(seed)
    hdd = rng.uniform(hdd_lo, hdd_hi, n)
    total = (10.0 + 2.0 * hdd) * scale + rng.normal(0.0, 1.0, n)
    idx = pd.date_range(start, periods=n, freq="D", name="date")
    return pd.DataFrame(
        {
            "total_kwh": total,
            "heating_kwh": 2.0 * hdd * scale,
            "dhw_kwh": np.nan,
            "appliances_kwh": np.nan,
            "rest_kwh": np.nan,
            "hdd": hdd,
            "temp_mean": 15.0 - hdd,
            "hours": 24,
        },
        index=idx,
    )


def _win(start: str, days: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    s = pd.Timestamp(start)
    return s, s + pd.Timedelta(days=days - 1)


REF = _win("2026-01-01", 28)
CUR = _win("2026-01-29", 28)


def test_fit_recovers_signature(sig):
    s = sig.fit_signature(_daily("2026-01-01", 60), "total_kwh")
    assert abs(s.intercept - 10) < 1
    assert abs(s.slope - 2) < 0.2
    assert s.slope_fitted


def test_compare_detects_shift(sig):
    daily = pd.concat([_daily("2026-01-01", 28, seed=1), _daily("2026-01-29", 28, scale=1.2, seed=2)])
    c = sig.compare(daily, "total_kwh", CUR, REF)
    assert 15 < c.delta_pct < 25
    assert c.significant()


def test_compare_no_shift_not_significant(sig):
    daily = pd.concat([_daily("2026-01-01", 28, seed=3), _daily("2026-01-29", 28, seed=4)])
    c = sig.compare(daily, "total_kwh", CUR, REF)
    assert not c.significant()


def test_compare_despite_warmer(sig):
    daily = pd.concat(
        [_daily("2026-01-01", 28, hdd_lo=2, hdd_hi=14, seed=5), _daily("2026-01-29", 28, 2, 4, scale=1.1, seed=6)]
    )
    c = sig.compare(daily, "total_kwh", CUR, REF)
    assert c.raw_delta_pct < 0
    assert c.delta_pct > 5


def test_fit_summer_reference_intercept_only(sig):
    daily = pd.concat([_daily("2026-01-01", 28, 0, 0, seed=7), _daily("2026-01-29", 28, 0, 0, seed=8)])
    s = sig.fit_signature(daily.loc[REF[0] : REF[1]], "total_kwh")
    assert s.slope_fitted is False
    assert s.slope == 0
    c = sig.compare(daily, "total_kwh", CUR, REF)
    assert np.isfinite(c.ci_low_pct) and np.isfinite(c.ci_high_pct)


def test_compare_flags_extrapolation(sig):
    daily = pd.concat([_daily("2026-01-01", 28, 0, 3, seed=9), _daily("2026-01-29", 28, 9.5, 10.5, seed=10)])
    assert sig.compare(daily, "total_kwh", CUR, REF).extrapolated


def test_compare_component_missing_returns_none(sig):
    daily = pd.concat([_daily("2026-01-01", 28, seed=11), _daily("2026-01-29", 28, seed=12)])
    daily.loc[CUR[0] : CUR[0] + pd.Timedelta(days=14), "heating_kwh"] = np.nan
    assert sig.compare(daily, "heating_kwh", CUR, REF) is None


def test_compare_partial_reference(sig):
    daily = pd.concat([_daily("2026-01-17", 12, seed=13), _daily("2026-01-29", 28, seed=14)])
    assert sig.compare(daily, "total_kwh", CUR, REF).n_ref == 12
    daily = pd.concat([_daily("2026-01-21", 8, seed=15), _daily("2026-01-29", 28, seed=16)])
    assert sig.compare(daily, "total_kwh", CUR, REF) is None


def test_compare_nonpositive_expected_returns_none(sig):
    daily = pd.concat([_daily("2026-01-01", 28, seed=17), _daily("2026-01-29", 28, seed=18)])
    daily["dhw_kwh"] = 0.0
    assert sig.compare(daily, "dhw_kwh", CUR, REF) is None


# ── Task 3: windows / render / walk / main ────────────────────────────────────

T = pd.Timestamp


def test_windows_dates(sig):
    w = sig.windows(T("2026-11-30"))
    assert w["week"] == ((T("2026-11-24"), T("2026-11-30")), (T("2026-10-27"), T("2026-11-23")))
    assert w["month"][0] == (T("2026-11-03"), T("2026-11-30"))
    assert w["month"][1] == (T("2026-10-06"), T("2026-11-02"))
    assert w["year"][0] == (T("2026-11-03"), T("2026-11-30"))
    assert w["year"][1] == (T("2025-10-21"), T("2025-12-15"))


def _comparison(sig, **kw):
    base = dict(
        col="total_kwh",
        actual_kwh=106.4,
        expected_kwh=100.0,
        delta_pct=6.4,
        ci_low_pct=2.0,
        ci_high_pct=10.8,
        raw_delta_pct=-8.2,
        temp_mean_cur=7.0,
        temp_mean_ref=2.8,
        n_cur=28,
        n_ref=56,
        extrapolated=False,
        signature=None,
    )
    base.update(kw)
    return sig.Comparison(**base)


def test_render_despite_sentence(sig):
    assert sig.render("year", _comparison(sig)) == (
        "Compared with a year ago you used 8% less energy, but it was 4.2 °C warmer — weather-adjusted that is 6% more."
    )


def test_render_week_component_extrapolated(sig):
    c = _comparison(sig, col="heating_kwh", delta_pct=-12.4, ci_low_pct=-20.0, ci_high_pct=-5.0, extrapolated=True)
    assert sig.render("week", c) == (
        "Last 7 days: 12% less heating energy than your previous 4 weeks would predict at this weather"
        " (7.0 °C vs 2.8 °C) (outside the reference temperature range — rough)."
    )


def test_render_not_significant_returns_none(sig):
    assert sig.render("month", _comparison(sig, ci_low_pct=-1.0)) is None


def test_walk_counts_rows(sig):
    daily = _daily("2026-01-01", 90, seed=20)
    w = sig.walk(daily, ["total_kwh"])
    assert set(w["kind"]) == {"week", "month"}
    assert (w["kind"] == "week").sum() == 74  # first end date with ≥ 10 reference days: start + 16
    assert {"end", "kind", "col", "delta_pct", "ci_low_pct", "ci_high_pct", "significant"} <= set(w.columns)


def _write_data_dir(d: pathlib.Path, days: int = 70) -> None:
    ts = pd.date_range("2026-01-01", periods=24 * days, freq="h")
    rng = np.random.default_rng(30)
    temp = 5.0 + 5.0 * np.sin(np.arange(len(ts)) / 24 / 5) + rng.normal(0, 1, len(ts))
    pd.DataFrame({"timestamp": ts, "gross_kwh": 0.5 + 0.05 * np.maximum(0, 15 - temp)}).to_csv(
        d / "energy_history.csv", index=False
    )
    pd.DataFrame(columns=["start", "end", "reason"]).to_csv(d / "excluded_ranges.csv", index=False)
    zero = pd.DataFrame({"timestamp": [ts[0]], "kwh": [0.0]})
    for name in [
        "solar_production.csv",
        "grid_export.csv",
        "battery_charge.csv",
        "battery_discharge.csv",
        "ev_se_one_ev_charger_192_168_1_128_total_energy.csv",
        "sub_spulmaschine_energy_consumption.csv",
        "sub_waschmaschine_energy_consumption.csv",
        "sub_tumbler_energy_consumption.csv",
    ]:
        zero.to_csv(d / name, index=False)
    (d / "apps.yaml").write_text("energy_forecast:\n  ev_charging_threshold_kwh: 7\n")
    pd.DataFrame({"timestamp": ts, "temp_c": temp}).to_pickle(d / "regime_backtest_weather.pkl")


def test_main_smoke(sig, tmp_path, capsys):
    _write_data_dir(tmp_path)
    assert sig.main(["--data-dir", str(tmp_path), "--walk"]) == 0
    out = capsys.readouterr().out
    assert "week" in out
    assert "insights per day" in out


# ── Final review fixes ────────────────────────────────────────────────────────


def test_build_daily_component_starting_midday_is_nan(sig):
    energy = _hourly("2026-03-18", 48, 1.0)
    weather = _weather({"2026-03-18": 5.0, "2026-03-19": 5.0})
    heating = _hourly("2026-03-18 12:00", 36, 0.5, col="kwh")
    d = sig.build_daily(energy, weather, {"heating": heating, "dhw": None, "appliances": None})
    assert np.isnan(d.loc["2026-03-18", "heating_kwh"])
    assert d.loc["2026-03-19", "heating_kwh"] == 12.0


def test_build_daily_dense_component_gap_is_nan(sig):
    energy = _hourly("2026-03-24", 48, 1.0)
    weather = _weather({"2026-03-24": 5.0, "2026-03-25": 5.0})
    dhw = _hourly("2026-03-24", 48, 0.1, col="kwh")
    dhw = dhw[~dhw["timestamp"].between(T("2026-03-25 02:00"), T("2026-03-25 05:00"))]
    d = sig.build_daily(energy, weather, {"heating": None, "dhw": dhw, "appliances": None})
    assert d.loc["2026-03-24", "dhw_kwh"] == pytest.approx(2.4)
    assert np.isnan(d.loc["2026-03-25", "dhw_kwh"])
    assert np.isnan(d.loc["2026-03-25", "rest_kwh"])


def test_build_daily_sparse_appliances_missing_hours_are_zero(sig):
    energy = _hourly("2026-03-24", 24, 1.0)
    weather = _weather({"2026-03-24": 5.0})
    appl = pd.DataFrame({"timestamp": [T("2026-03-24 00:00"), T("2026-03-24 10:00")], "kwh": [0.0, 0.5]})
    d = sig.build_daily(energy, weather, {"heating": None, "dhw": None, "appliances": appl})
    assert d.loc["2026-03-24", "appliances_kwh"] == pytest.approx(0.5)


def test_compare_near_zero_expected_returns_none(sig):
    daily = pd.concat([_daily("2026-01-01", 28, 0, 0, seed=21), _daily("2026-01-29", 28, seed=22)])
    daily["heating_kwh"] = 0.0
    daily.loc[REF[0] : REF[1], "heating_kwh"] = 0.02
    daily.loc[CUR[0] : CUR[1], "heating_kwh"] = 5.0
    assert sig.compare(daily, "heating_kwh", CUR, REF) is None


def test_walk_records_extrapolated(sig):
    w = sig.walk(_daily("2026-01-01", 60, seed=23), ["total_kwh"])
    assert "extrapolated" in w.columns
