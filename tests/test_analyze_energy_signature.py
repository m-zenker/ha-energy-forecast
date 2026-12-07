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
            "hdd_s": hdd,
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
    assert "per day raw" in out
    assert "Delivery queue" in out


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


# ── Stage 0b: smoothed HDD, t-quantile, calibration, records, queue ──────────


def test_build_daily_smoothed_hdd_lags_step(sig):
    energy = _hourly("2026-01-01", 24 * 6, 1.0)
    weather = _weather({f"2026-01-0{i}": (15.0 if i <= 3 else 5.0) for i in range(1, 7)})
    d = sig.build_daily(energy, weather, _NO_COMPONENTS)
    assert d.loc["2026-01-03", "hdd_s"] == pytest.approx(0.0)
    assert 0.0 < d.loc["2026-01-04", "hdd_s"] < 10.0
    assert d.loc["2026-01-04", "hdd_s"] < d.loc["2026-01-06", "hdd_s"] < 10.0


def test_compare_uses_smoothed_regressor(sig):
    daily = pd.concat([_daily("2026-01-01", 28, seed=24), _daily("2026-01-29", 28, seed=25)])
    daily["hdd"] = 0.0  # unsmoothed column carries no signal; the fit must use hdd_s
    assert sig.compare(daily, "total_kwh", CUR, REF).signature.slope_fitted


def test_t_quantile_small_sample(sig):
    assert sig.t_quantile(0.95, 8) == pytest.approx(1.860, abs=0.01)
    assert sig.t_quantile(0.95, 1000) == pytest.approx(1.645, abs=0.005)


def _walk_rows(n=80, seed=26):
    rng = np.random.default_rng(seed)
    ends = pd.date_range("2026-01-01", periods=n, freq="D")
    dT = rng.uniform(-5, 5, n)
    delta = -3.0 * dT + rng.normal(0, 2, n)
    delta[-1] = -3.0 * dT[-1] + 30.0  # one genuine outlier, last day
    return pd.DataFrame(
        {"end": ends, "kind": "week", "col": "total_kwh", "delta_pct": delta, "dT": dT, "significant": True}
    )


def test_calibrate_flags_only_outlier(sig):
    w = sig.calibrate(_walk_rows())
    cal = w[w["calibrated"]]
    assert len(cal) > 0
    assert cal["cal_significant"].iloc[-1]
    assert cal["cal_significant"].iloc[:-1].mean() < 0.2
    assert abs(np.corrcoef(cal["dT"].iloc[:-1], cal["adj_delta_pct"].iloc[:-1])[0, 1]) < 0.3


def test_calibrate_needs_trailing_history(sig):
    w = sig.calibrate(_walk_rows(n=40))
    assert not w["calibrated"].iloc[:58].any()  # 30 past rows + 28-day gap never reached in 40 days
    assert not w["cal_significant"].any()


def _series(values, start="2025-01-01"):
    idx = pd.date_range(start, periods=len(values), freq="D", name="date")
    return pd.DataFrame({"total_kwh": values}, index=idx)


def test_records_lifetime_high_reported_once(sig):
    vals = np.full(365, 10.0)
    vals[-1] = 30.0
    d = _series(vals, start="2025-05-01")  # exactly a year: lifetime and 365-day scopes hold the same days
    recs = sig.find_records(d, d.index[-1], ["total_kwh"])
    assert [(r.col, r.high, r.scope) for r in recs] == [("total_kwh", True, "lifetime")]  # widest scope only


def test_records_scopes_once_history_exceeds_year(sig):
    vals = np.full(500, 10.0)
    vals[10] = 40.0  # old lifetime high
    vals[-1] = 30.0  # new 365-day and calendar-year high, not lifetime
    d = _series(vals, start="2025-08-01")
    recs = sig.find_records(d, d.index[-1], ["total_kwh"])
    assert {r.scope for r in recs if r.high} == {"365d"}  # the calendar-year record is implied, not repeated


def test_records_immature_calendar_year_skipped(sig):
    vals = np.full(400, 10.0)
    vals[-1] = 30.0
    d = _series(vals, start="2025-01-01")  # end = 2026-02-04, only 35 days into 2026
    recs = sig.find_records(d, d.index[-1], ["total_kwh"])
    assert "year" not in {r.scope for r in recs}
    assert {r.scope for r in recs} == {"lifetime"}  # widest mature scope only


def test_records_no_record_and_young_history(sig):
    d = _series(np.arange(100.0)[::-1])
    assert sig.find_records(d, d.index[-1], ["total_kwh"])[0].high is False  # lowest
    assert sig.find_records(_series(np.arange(30.0)), T("2025-01-30"), ["total_kwh"]) == []


def test_render_record(sig):
    r = sig.Record(col="heating_kwh", date=T("2026-11-29"), value=31.24, high=True, scope="lifetime")
    assert sig.render_record(r) == (
        "On 2026-11-29 you had your highest heating energy day since recording began (31.2 kWh)."
    )


def _ins(found, kind, col="total_kwh", sign=1, priority=1.0):
    return dict(found=T(found), kind=kind, col=col, sign=sign, priority=priority, text=f"{kind} {col} {found}")


def test_queue_shows_one_per_day_and_defers(sig):
    ins = pd.DataFrame([_ins("2026-01-10", "month", priority=1.0), _ins("2026-01-10", "week", priority=2.0)])
    shown = sig.simulate_queue(ins, pd.date_range("2026-01-10", "2026-01-12"))
    assert list(shown["kind"]) == ["week", "month"]
    assert list(shown["delay_days"]) == [0, 1]


def test_queue_drops_expired_short_term(sig):
    ins = pd.DataFrame(
        [_ins("2026-01-10", "record", priority=3.0), _ins("2026-01-10", "record", col="heating_kwh", priority=3.1)]
    )
    shown = sig.simulate_queue(ins, pd.date_range("2026-01-10", "2026-01-15"))
    assert list(shown["col"]) == ["heating_kwh", "total_kwh"]  # second record still within its 1-day shelf life
    ins = pd.concat([ins, pd.DataFrame([_ins("2026-01-10", "record", col="dhw_kwh", priority=3.2)])])
    shown = sig.simulate_queue(ins, pd.date_range("2026-01-10", "2026-01-15"))
    assert len(shown) == 2  # third record expired before a slot was free


def test_queue_supersedes_and_cools_down(sig):
    ins = pd.DataFrame(
        [
            _ins("2026-01-10", "week", priority=2.0),
            _ins("2026-01-10", "month", priority=1.0),
            _ins("2026-01-11", "month", priority=1.0),  # supersedes the queued 01-10 month insight
            _ins("2026-01-12", "week", priority=2.0),  # same kind/col/sign within 7-day cooldown → not shown
        ]
    )
    shown = sig.simulate_queue(ins, pd.date_range("2026-01-10", "2026-01-20"))
    assert list(zip(shown["kind"], shown["found"].dt.day)) == [("week", 10), ("month", 11)]


def test_collect_insights_from_calibrated_rows_and_records(sig):
    vals = np.full(100, 10.0)
    vals[-1] = 30.0
    daily = _series(vals, start="2026-01-01")
    end = daily.index[-1]
    w = pd.DataFrame(
        {
            "end": [end, end],
            "kind": ["week", "month"],
            "col": ["total_kwh", "total_kwh"],
            "delta_pct": [12.0, 3.0],
            "adj_delta_pct": [9.0, 1.0],
            "cal_significant": [True, False],
            "actual_kwh": [197.0, 700.0],
            "temp_mean_cur": [1.5, 1.5],
            "temp_mean_ref": [7.2, 7.2],
        }
    )
    ins = sig.collect_insights(w, daily, ["total_kwh"])
    assert sorted(ins["kind"]) == ["record", "record", "week"]  # daily + weekly lifetime high
    rec = ins[ins["kind"] == "record"].iloc[0]
    assert {c.split(":")[-1] for c in ins[ins["kind"] == "record"]["col"]} == {"1d", "7d"}
    assert rec["priority"] < ins[ins["kind"] == "week"].iloc[0]["priority"]  # "so far this year": quiet-day filler
    assert "so far this year" in rec["text"]  # 100 days of history: no lifetime claim yet
    assert (ins["found"] == end).all()


def test_calibrate_requires_change_beyond_window_noise(sig):
    rows = _walk_rows()
    rows["ci_low_pct"] = rows["delta_pct"] - 50.0  # e.g. DHW: interval ±50 % around the delta
    rows["ci_high_pct"] = rows["delta_pct"] + 50.0
    w = sig.calibrate(rows)
    assert not w["cal_significant"].any()  # the +30 % outlier is inside its own ±50 % noise


def test_calibrate_adjustment_is_ratio_not_difference(sig):
    rows = _walk_rows(n=90, seed=27)
    rows["dT"] = 0.0
    rows["delta_pct"] = 60.0 + np.random.default_rng(28).normal(0, 1, 90)  # "usual" is +60 %
    rows.loc[rows.index[-1], "delta_pct"] = -40.0
    w = sig.calibrate(rows)
    assert w["adj_delta_pct"].iloc[-1] == pytest.approx(100 * (0.6 / 1.6 - 1), abs=1.0)  # −62.5 %, not −100 %


# ── Stage 0c: season-aware calibration, SPC families, base load, weekly records ─


def test_calibrate_pools_by_season_regime(sig):
    # 60 summer rows (both windows warm, change ~0), then a heating-onset row: no comparable history → not calibrated
    n = 60
    rng = np.random.default_rng(31)
    rows = pd.DataFrame(
        {
            "end": pd.date_range("2026-05-01", periods=n + 1, freq="D"),
            "kind": "month",
            "col": "total_kwh",
            "delta_pct": np.append(rng.normal(0, 2, n), 50.0),
            "dT": np.append(rng.uniform(-2, 2, n), -8.0),
            "temp_mean_cur": np.append(np.full(n, 18.0), 8.0),
            "temp_mean_ref": np.full(n + 1, 17.0),
        }
    )
    w = sig.calibrate(rows)
    assert not w["calibrated"].iloc[-1]
    assert not w["cal_significant"].iloc[-1]
    assert w["calibrated"].iloc[-2]  # summer rows still calibrate against summer


def _spc_daily(n=80, seed=41, noise=0.5, col="total_kwh"):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n, freq="D", name="date")
    hdd = rng.uniform(0, 10, n)
    return pd.DataFrame({col: 10 + 2 * hdd + rng.normal(0, noise, n), "hdd_s": hdd}, index=idx)


def _rules(signals):
    return {(s.rule, s.sign) for s in signals}


def test_spc_quiet_on_stable_process(sig):
    d = _spc_daily()
    assert sig.spc_signals(d, "total_kwh", d.index[-1]) == []


def test_spc_outlier_beyond_three_sigma(sig):
    d = _spc_daily()
    d.iloc[-1, 0] += 5.0  # 10 σ
    assert ("outlier", 1) in _rules(sig.spc_signals(d, "total_kwh", d.index[-1]))


def test_spc_shift_eight_days_one_side(sig):
    d = _spc_daily()
    d.iloc[-8:, 0] -= 1.6  # ~3 σ below, ~8 % of expected
    assert ("shift", -1) in _rules(sig.spc_signals(d, "total_kwh", d.index[-1]))


def test_spc_trend_six_rising(sig):
    d = _spc_daily()
    expected = 10 + 2 * d["hdd_s"].iloc[-6:]
    d.iloc[-6:, 0] = expected + np.array([0.2, 0.6, 1.0, 1.4, 1.8, 2.2])
    assert ("trend", 1) in _rules(sig.spc_signals(d, "total_kwh", d.index[-1]))


def test_spc_small_effect_is_not_a_signal(sig):
    d = _spc_daily(noise=0.05)
    d.iloc[-8:, 0] += 0.4  # 8 σ but only ~2 % of expected → practically irrelevant
    assert sig.spc_signals(d, "total_kwh", d.index[-1]) == []


def test_spc_needs_baseline(sig):
    d = _spc_daily(n=30)
    d.iloc[-1, 0] += 5.0
    assert sig.spc_signals(d, "total_kwh", d.index[-1]) == []


def test_spc_without_weather_for_base_load(sig):
    d = _spc_daily(col="base_w")
    rng = np.random.default_rng(5)
    d["base_w"] = 200 + rng.normal(0, 5, len(d))  # weather-independent
    d.iloc[-8:, 0] += 30.0
    sigs = sig.spc_signals(d, "base_w", d.index[-1], weather=False)
    assert ("shift", 1) in _rules(sigs)
    shift = next(s for s in sigs if s.rule == "shift")
    assert shift.expected == pytest.approx(200, abs=3)


def test_render_spc(sig):
    s = sig.SpcSignal(col="base_w", date=T("2026-11-29"), rule="shift", sign=1, actual=231.0, expected=200.0, days=8)
    assert sig.render_spc(s) == (
        "Night-time base load has been above what the heating use predicts for 8 days in a row (231 W vs expected 200 W)."
    )
    s = sig.SpcSignal(
        col="heating_kwh", date=T("2026-11-29"), rule="outlier", sign=1, actual=31.0, expected=22.0, days=1
    )
    assert sig.render_spc(s) == (
        "On 2026-11-29 heating energy (31.0 kWh) was unusually high for the weather (expected 22.0 kWh)."
    )


def test_build_daily_night_base_load(sig):
    energy = _hourly("2026-01-05", 48, 1.0)
    weather = _weather({"2026-01-05": 5.0, "2026-01-06": 5.0})
    heating = _hourly("2026-01-06", 24, 0.2, col="kwh")
    dhw = _hourly("2026-01-05", 48, 0.1, col="kwh")
    d = sig.build_daily(energy, weather, {"heating": heating, "dhw": dhw, "appliances": None})
    assert np.isnan(d.loc["2026-01-05", "base_w"])  # heating meter not yet installed
    assert d.loc["2026-01-06", "base_w"] == pytest.approx(700.0)


def test_records_weekly_sum(sig):
    vals = np.full(120, 10.0)
    vals[-7:] = 11.0  # no single day stands out much, but the week is the highest ever
    vals[50] = 15.0  # higher single day earlier
    d = _series(vals, start="2026-03-01")
    recs = sig.find_records(d, d.index[-1], ["total_kwh"], days=7)
    assert [(r.high, r.scope, r.days) for r in recs] == [(True, "year", 7)]
    assert recs[0].value == pytest.approx(77.0)
    assert sig.find_records(d, d.index[-1], ["total_kwh"]) == []  # no daily record
    assert sig.render_record(recs[0]) == (
        "The last 7 days (to 2026-06-28) were your highest energy week since 2026-03-01 (77.0 kWh)."
    )


def test_collect_spc_insights(sig):
    d = _spc_daily()
    d.iloc[-1, 0] += 5.0
    ins = sig.collect_spc(d, [d.index[-1]], ["total_kwh"])
    assert list(ins["kind"]) == ["spc"]
    assert ins.iloc[0]["col"] == "total_kwh:outlier"
    assert ins.iloc[0]["found"] == d.index[-1]
    assert ins.iloc[0]["sign"] == 1


def test_calibrate_same_regime_rows_share_one_pool(sig):
    # summer track record (both windows warm) also calibrates a winter row (both windows cold): no transition
    n = 60
    rng = np.random.default_rng(32)
    rows = pd.DataFrame(
        {
            "end": pd.date_range("2026-05-01", periods=n + 1, freq="D"),
            "kind": "month",
            "col": "total_kwh",
            "delta_pct": rng.normal(0, 2, n + 1),
            "dT": rng.uniform(-2, 2, n + 1),
            "temp_mean_cur": np.append(np.full(n, 18.0), 5.0),
            "temp_mean_ref": np.append(np.full(n, 17.0), 6.0),
        }
    )
    assert sig.calibrate(rows)["calibrated"].iloc[-1]


def test_spc_skips_days_outside_baseline_weather(sig):
    d = _spc_daily()
    d.iloc[:-8, 1] = d.iloc[:-8, 1] / 5  # baseline hdd 0–2 (mild) …
    d.iloc[:-8, 0] = 10 + 2 * d.iloc[:-8, 1]
    d.iloc[-8:, 1] = 9.0  # … monitored days far colder: extrapolated
    d.iloc[-8:, 0] = 10 + 2 * 9.0 + 3.0  # convex response the linear baseline cannot know
    assert sig.spc_signals(d, "total_kwh", d.index[-1]) == []


def test_records_lifetime_scope_needs_full_year(sig):
    vals = np.full(300, 10.0)
    vals[-1] = 30.0
    d = _series(vals, start="2026-02-01")  # 300 days, ends 2026-11-27
    recs = sig.find_records(d, d.index[-1], ["total_kwh"])
    assert [r.scope for r in recs] == ["year"]  # "so far this year" is honest; "since recording began" is not yet


def test_calibrate_does_not_extrapolate_usual_change(sig):
    rows = _walk_rows()
    rows.loc[rows.index[-1], "dT"] = 12.0  # far outside the pool's −5…+5 K
    w = sig.calibrate(rows)
    assert not w["calibrated"].iloc[-1]


def test_calibrate_extrapolated_comparison_is_no_insight(sig):
    rows = _walk_rows()
    rows["extrapolated"] = False
    rows.loc[rows.index[-1], "extrapolated"] = True  # the +30 % outlier sits outside the reference weather
    w = sig.calibrate(rows)
    assert w["calibrated"].iloc[-1]
    assert not w["cal_significant"].iloc[-1]


def test_spc_sigma_robust_to_autocorrelation(sig):
    # slow wander (autocorrelated): moving-range σ is tiny, the real spread is ±20 W → no signal
    idx = pd.date_range("2026-01-01", periods=80, freq="D", name="date")
    base = 200 + 20 * np.sin(np.arange(80) * 2 * np.pi / 24)
    d = pd.DataFrame({"base_w": base, "hdd_s": 0.0}, index=idx)
    assert sig.spc_signals(d, "base_w", idx[-1], weather=False) == []


def test_queue_short_term_never_more_than_one_day_late(sig):
    ins = pd.DataFrame(
        [
            _ins("2026-01-10", "week", priority=2.0),
            _ins("2026-01-10", "spc", col="a", priority=3.0),
            _ins("2026-01-11", "spc", col="b", priority=3.0),
        ]
    )
    shown = sig.simulate_queue(ins, pd.date_range("2026-01-10", "2026-01-14"))
    assert "week" not in set(shown["kind"])  # crowded out on days 0 and 1 → dropped, not shown 2 days late


def test_render_calibrated_names_window_end(sig):
    row = pd.Series(
        {
            "kind": "week",
            "col": "total_kwh",
            "end": T("2026-11-29"),
            "adj_delta_pct": 9.4,
            "actual_kwh": 197.0,
            "temp_mean_cur": 1.5,
            "temp_mean_ref": 7.2,
        }
    )
    assert sig.render_calibrated(row) == (
        "7 days to 2026-11-29: 197 kWh, 9% more energy than usual for this weather (about 180 kWh)."
        " Average 1.5 °C, vs 7.2 °C in the 4 weeks before."
    )
    row["kind"] = "year"
    assert sig.render_calibrated(row).endswith("vs 7.2 °C in the same 4 weeks a year earlier.")


# ── Stage 0d: known breaks, low-priority trivial records, calendar comparisons ─


def test_compare_rejects_windows_spanning_break(sig):
    daily = _daily("2026-01-01", 90)
    cur, ref = (T("2026-03-01"), T("2026-03-28")), (T("2026-01-01"), T("2026-02-28"))
    assert sig.compare(daily, "total_kwh", cur, ref) is not None
    assert sig.compare(daily, "total_kwh", cur, ref, breaks=(T("2026-02-10"),)) is None


def test_spc_baseline_does_not_span_break(sig):
    d = _spc_daily()
    d.iloc[-1, 0] += 5.0
    assert sig.spc_signals(d, "total_kwh", d.index[-1]) != []
    assert sig.spc_signals(d, "total_kwh", d.index[-1], breaks=(d.index[-30],)) == []  # too little baseline after it


def test_records_scope_starts_at_break(sig):
    vals = np.full(200, 10.0)
    vals[50] = 40.0  # before the break: no longer comparable
    vals[-1] = 30.0
    d = _series(vals, start="2026-01-01")
    assert sig.find_records(d, d.index[-1], ["total_kwh"]) == []
    recs = sig.find_records(d, d.index[-1], ["total_kwh"], breaks=(d.index[100],))
    assert [(r.high, r.scope) for r in recs] == [(True, "year")]


def test_record_priority_trivial_records_low(sig):
    vals = np.full(400, 10.0)
    vals[-1] = 30.0
    daily = _series(vals, start="2025-11-01")
    daily["dhw_kwh"] = daily["total_kwh"] / 10
    w = pd.DataFrame(
        {
            "end": [daily.index[-1]],
            "kind": ["week"],
            "col": ["total_kwh"],
            "cal_significant": [False],
            "adj_delta_pct": [0.0],
            "temp_mean_cur": [1.0],
            "temp_mean_ref": [1.0],
        }
    )
    ins = sig.collect_insights(w, daily, ["total_kwh", "dhw_kwh"], record_days=(1,))
    pr = dict(zip(ins["col"], ins["priority"], strict=True))
    assert pr["total_kwh:lifetime:1d"] >= 3.0  # a real lifetime record on the total stays top priority
    assert pr["dhw_kwh:lifetime:1d"] < 1.0  # hot-water / appliance / "so far this year" records only fill quiet days


def _flat_daily(start, end, per_day, temp=5.0):
    idx = pd.date_range(start, end, freq="D", name="date")
    return pd.DataFrame({"total_kwh": per_day, "temp_mean": temp}, index=idx)


def test_calendar_week_comparison_on_sunday(sig):
    d = pd.concat(
        [_flat_daily("2026-11-16", "2026-11-22", 20.0, 6.0), _flat_daily("2026-11-23", "2026-11-29", 22.0, 3.1)]
    )
    (c,) = sig.calendar_comparisons(d, T("2026-11-29"))  # Sunday
    assert (c.kind, c.cur_kwh, c.prev_kwh) == ("cal_week", pytest.approx(154.0), pytest.approx(140.0))
    assert sig.render_calendar(c) == (
        "Last week (2026-11-23 to 2026-11-29): 154 kWh, 10% more than the week before (3.1 °C vs 6.0 °C)."
    )
    assert sig.calendar_comparisons(d, T("2026-11-28")) == []  # not a period end


def test_calendar_month_comparison_on_last_day(sig):
    d = pd.concat(
        [_flat_daily("2026-10-01", "2026-10-31", 10.0, 11.0), _flat_daily("2026-11-01", "2026-11-30", 15.0, 5.2)]
    )
    cs = sig.calendar_comparisons(d, T("2026-11-30"))  # Monday and month end
    month = next(c for c in cs if c.kind == "cal_month")
    assert sig.render_calendar(month) == "November 2026: 450 kWh, 45% more than October (5.2 °C vs 11.0 °C)."


def test_calendar_comparison_needs_coverage_and_no_break(sig):
    d = pd.concat([_flat_daily("2026-11-16", "2026-11-22", 20.0), _flat_daily("2026-11-23", "2026-11-29", 22.0)])
    assert sig.calendar_comparisons(d.drop(d.index[2:4]), T("2026-11-29")) == []  # previous week only 5/7 days
    assert sig.calendar_comparisons(d, T("2026-11-29"), breaks=(T("2026-11-25"),)) == []


def _mtd(cs):
    return [c for c in cs if c.kind == "cal_mtd"]


def test_month_to_date_vs_same_days_last_month(sig):
    d = pd.concat(
        [_flat_daily("2026-10-01", "2026-10-31", 10.0, 11.0), _flat_daily("2026-11-01", "2026-11-10", 15.0, 5.2)]
    )
    (c,) = _mtd(sig.calendar_comparisons(d, T("2026-11-10")))
    assert (c.cur_kwh, c.prev_kwh) == (pytest.approx(150.0), pytest.approx(100.0))
    assert sig.render_calendar(c) == (
        "November so far (1–10): 150 kWh, 50% more than 1–10 October (5.2 °C vs 11.0 °C)."
    )


def test_month_to_date_only_mid_month_and_when_it_differs(sig):
    d = pd.concat([_flat_daily("2026-10-01", "2026-10-31", 10.0), _flat_daily("2026-11-01", "2026-11-30", 15.0)])
    assert _mtd(sig.calendar_comparisons(d, T("2026-11-06"))) == []  # fewer than 7 days so far
    assert _mtd(sig.calendar_comparisons(d, T("2026-11-30"))) == []  # month end: the full-month comparison speaks
    flat = _flat_daily("2026-10-01", "2026-11-30", 10.0)
    assert _mtd(sig.calendar_comparisons(flat, T("2026-11-15"))) == []  # < 5 % change is not worth a message
    assert _mtd(sig.calendar_comparisons(d, T("2026-11-15"), breaks=(T("2026-10-20"),))) == []


def test_month_to_date_skips_days_the_previous_month_lacks(sig):
    d = pd.concat([_flat_daily("2027-02-01", "2027-02-28", 10.0), _flat_daily("2027-03-01", "2027-03-29", 15.0)])
    assert len(_mtd(sig.calendar_comparisons(d, T("2027-03-28")))) == 1
    assert _mtd(sig.calendar_comparisons(d, T("2027-03-29"))) == []  # February has no 29th


def test_record_text_names_break_when_scope_is_cut(sig):
    vals = np.full(200, 10.0)
    vals[50] = 40.0
    vals[-1] = 30.0
    d = _series(vals, start="2026-01-01")
    (r,) = sig.find_records(d, d.index[-1], ["total_kwh"], breaks=(T("2026-04-11"),))
    assert sig.render_record(r) == "On 2026-07-19 you had your highest energy day since 2026-04-11 (30.0 kWh)."


def test_breaks_do_not_apply_to_sub_metered_heating(sig):
    vals = np.full(200, 10.0)
    vals[50] = 40.0  # earlier heating high stays comparable: the battery loss is not on the heating meter
    vals[-1] = 30.0
    d = _series(vals, start="2026-01-01").rename(columns={"total_kwh": "heating_kwh"})
    assert sig.find_records(d, d.index[-1], ["heating_kwh"], breaks=(T("2026-04-11"),)) == []


def test_spc_base_load_follows_heating_energy(sig):
    # circulation pump outside the heating sub-meter: night base load follows heating operation (owner 2026-12-02)
    idx = pd.date_range("2026-01-01", periods=80, freq="D", name="date")
    rng = np.random.default_rng(7)
    heat = np.r_[rng.uniform(0, 15, 72), np.full(8, 14.0)]  # heating ran hard all last week, inside baseline range
    d = pd.DataFrame(
        {"base_w": 200 + 4 * heat + rng.normal(0, 3, 80), "heating_kwh": heat, "hdd_s": rng.uniform(0, 8, 80)},
        index=idx,
    )
    assert sig.collect_spc(d, [idx[-1]], ["base_w"]).empty
    d.iloc[-1, 0] += 60.0  # a real night-time jump is still caught
    assert ("outlier", 1) in _rules(sig.spc_signals(d, "base_w", idx[-1]))


def test_stats_frame_maps_columns_by_entity_id(sig):
    ms = int(pd.Timestamp("2026-11-20 10:00", tz="UTC").timestamp() * 1000)
    result = {  # HA returns statistics keyed by id, in no guaranteed order
        "sensor.em_kermi_bridge_kermi_lifetime_electricity": [{"start": ms, "change": 1.0}],
        "sensor.em_kermi_bridge_kermi_lifetime_heat": [{"start": ms, "change": 4.5}],
    }
    f = sig._stats_frame(result, sig.KERMI_STATS)
    assert list(f.columns) == ["heat_kwh", "elec_kwh"]
    assert f.index[0] == T("2026-11-20 11:00")  # local (Europe/Berlin) hour start, naive like the other CSVs
    assert (f["heat_kwh"].iloc[0], f["elec_kwh"].iloc[0]) == (4.5, 1.0)


def test_heating_cop_uses_only_heating_hours(sig):
    idx = pd.date_range("2026-11-20", periods=48, freq="h", name="timestamp")
    stats = pd.DataFrame({"heat_kwh": 4.0, "elec_kwh": 1.0}, index=idx)
    heating = pd.Series(1.0, index=idx)
    dhw = pd.Series(0.0, index=idx)
    stats.iloc[3:5] = [[5.0, 2.0], [5.0, 2.0]]  # hot-water hours on day 1: poorer COP, must not count
    heating.iloc[3:5], dhw.iloc[3:5] = 0.0, 2.0
    heating.iloc[24:43] = 0.0  # day 2: only 5 heating hours → too little to judge
    cop = sig.heating_cop(stats, heating, dhw)
    assert cop.loc[T("2026-11-20")] == pytest.approx(4.0)
    assert pd.isna(cop.get(T("2026-11-21"), np.nan))


def _cop_daily(n=150, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n, freq="D", name="date")
    t = rng.uniform(-2, 12, n)
    cop = pd.Series(3.6 + 0.18 * t + rng.normal(0, 0.1, n), index=idx)
    cop[np.arange(n) % 3 != 0] = np.nan  # heating-only days are sparse
    cop.iloc[-1] = 3.6 + 0.18 * t[-1]
    return pd.DataFrame({"cop": cop, "temp_mean": t, "hdd_s": 0.0}, index=idx)


def test_spc_cop_against_temperature_with_full_history_baseline(sig):
    d = _cop_daily()  # only ~19 COP days in any 8-week window: needs the whole history as baseline
    assert sig.collect_spc(d, [d.index[-1]], ["cop"]).empty
    d.iloc[-1, 0] *= 0.75
    (s,) = sig.spc_signals(d, "cop", d.index[-1])
    assert (s.rule, s.sign) == ("outlier", -1)


def test_render_spc_cop(sig):
    s = sig.SpcSignal(col="cop", date=T("2026-11-20"), rule="outlier", sign=-1, actual=3.6, expected=4.4, days=1)
    assert sig.render_spc(s) == (
        "On 2026-11-20 heat-pump efficiency (COP 3.6) was unusually low for the outdoor temperature (expected COP 4.4)."
    )


def test_render_spc_trend_names_the_predictor(sig):
    s = sig.SpcSignal(col="base_w", date=T("2026-11-26"), rule="trend", sign=1, actual=277.0, expected=254.0, days=1)
    assert "relative to the heating use" in sig.render_spc(s)


def test_stats_frame_sums_the_repeated_dst_hour(sig):
    def ms(ts):
        return int(pd.Timestamp(ts, tz="UTC").timestamp() * 1000)

    # 2026-10-25 00:00 and 01:00 UTC are both 02:00 local (clocks go back)
    rows = [{"start": ms("2026-10-25 00:00"), "change": 1.0}, {"start": ms("2026-10-25 01:00"), "change": 2.0}]
    result = {sid: rows for sid in sig.KERMI_STATS}
    f = sig._stats_frame(result, sig.KERMI_STATS)
    assert f.index.is_unique
    assert f.loc[T("2026-10-25 02:00"), "heat_kwh"] == 3.0


def test_queue_month_to_date_at_most_weekly(sig):
    ins = pd.DataFrame(
        [_ins(f"2026-01-{d:02d}", "cal_mtd", sign=1 if d % 2 else -1, priority=0.6) for d in range(7, 31)]
    )
    shown = sig.simulate_queue(ins, pd.date_range("2026-01-07", "2026-01-31"))
    assert shown["date"].diff().dropna().dt.days.min() >= 7  # owner 2026-12-02: max one per week, either sign


def test_queue_holds_records_and_shows_the_latest_of_a_streak(sig):
    streak = [_ins(f"2026-01-{d}", "record", col="total_kwh:year:1d", priority=0.5) for d in (10, 11, 12)]
    shown = sig.simulate_queue(pd.DataFrame(streak), pd.date_range("2026-01-10", "2026-01-20"))
    assert list(zip(shown["found"].dt.day, shown["date"].dt.day)) == [(12, 14)]  # held 2 days, the newest wins


def test_queue_records_of_one_kind_at_most_weekly(sig):
    ins = [_ins("2026-01-10", "record", col="rest_kwh:year:7d", priority=0.5)]
    ins.append(_ins("2026-01-15", "record", col="rest_kwh:year:7d", priority=0.5))
    shown = sig.simulate_queue(pd.DataFrame(ins), pd.date_range("2026-01-10", "2026-01-25"))
    assert list(shown["found"].dt.day) == [10]  # owner: "too frequent, should be one per week"


def test_year_record_names_first_data_day_when_meter_starts_mid_year(sig):
    vals = np.full(120, 1.0)
    vals[-1] = 4.1
    d = _series(vals, start="2026-03-08").rename(columns={"total_kwh": "appliances_kwh"})
    (r,) = sig.find_records(d, d.index[-1], ["appliances_kwh"])
    assert (
        sig.render_record(r) == "On 2026-07-05 you had your highest appliances energy day since 2026-03-08 (4.1 kWh)."
    )


def test_digest_lists_the_last_days_and_their_alerts(sig):
    ins = pd.DataFrame(
        [
            _ins("2026-11-20", "cal_week", priority=0.7),
            _ins("2026-11-27", "spc", col="heating_kwh:outlier", priority=2.5),
            _ins("2026-11-28", "spc", col="cop:outlier", priority=2.5),
            _ins("2026-11-28", "record", col="total_kwh:year:1d", priority=3.0),
        ]
    )
    shown = sig.simulate_queue(ins, pd.date_range("2026-11-20", "2026-11-29"))
    lines = sig.digest_lines(ins, shown, T("2026-11-29"), days=7)
    assert lines[0] == "Last 7 days to 2026-11-29: 2 messages on 2 of 7 days."
    assert "2026-11-20" not in "\n".join(lines)  # outside the window
    assert "  2026-11-27  spc heating_kwh:outlier 2026-11-27" in lines
    assert "  2026-11-28  spc cop:outlier 2026-11-28" in lines
    assert lines[-2:] == ["Alerts found (unusual for the conditions): 2", "Records held back for the next days: 1"]
