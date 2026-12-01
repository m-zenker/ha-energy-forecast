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
    vals = np.full(200, 10.0)
    vals[-1] = 30.0
    d = _series(vals, start="2026-05-01")
    recs = sig.find_records(d, d.index[-1], ["total_kwh"])
    assert [(r.col, r.high, r.scope) for r in recs] == [("total_kwh", True, "lifetime")]


def test_records_scopes_once_history_exceeds_year(sig):
    vals = np.full(500, 10.0)
    vals[10] = 40.0  # old lifetime high
    vals[-1] = 30.0  # new 365-day and calendar-year high, not lifetime
    d = _series(vals, start="2025-08-01")
    recs = sig.find_records(d, d.index[-1], ["total_kwh"])
    assert {r.scope for r in recs if r.high} == {"365d", "year"}


def test_records_immature_calendar_year_skipped(sig):
    vals = np.full(400, 10.0)
    vals[-1] = 30.0
    d = _series(vals, start="2025-01-01")  # end = 2026-02-04, only 35 days into 2026
    recs = sig.find_records(d, d.index[-1], ["total_kwh"])
    assert "year" not in {r.scope for r in recs}
    assert "365d" in {r.scope for r in recs}


def test_records_no_record_and_young_history(sig):
    d = _series(np.arange(100.0)[::-1])
    assert sig.find_records(d, d.index[-1], ["total_kwh"])[0].high is False  # lowest
    assert sig.find_records(_series(np.arange(30.0)), T("2025-01-30"), ["total_kwh"]) == []


def test_render_record(sig):
    r = sig.Record(col="heating_kwh", date=T("2026-11-29"), value=31.24, high=True, scope="lifetime")
    assert sig.render_record(r) == (
        "Yesterday (2026-11-29) was your highest heating energy day since recording began (31.2 kWh)."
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
            "temp_mean_cur": [1.5, 1.5],
            "temp_mean_ref": [7.2, 7.2],
        }
    )
    ins = sig.collect_insights(w, daily, ["total_kwh"])
    assert sorted(ins["kind"]) == ["record", "week"]
    rec = ins[ins["kind"] == "record"].iloc[0]
    assert rec["priority"] > ins[ins["kind"] == "week"].iloc[0]["priority"]
    assert "since recording began" in rec["text"]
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
