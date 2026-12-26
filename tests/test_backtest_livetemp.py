"""#134: offline replay arm for a live outdoor temperature and its fixed decision rule."""

import numpy as np
import pandas as pd
import pytest

from backtest import livetemp as lt
from backtest.capture_frame import IncompleteModelError

ORIGIN = pd.Timestamp("2026-12-20 11:00")


def _weather():
    ts = pd.date_range(ORIGIN.normalize() - pd.Timedelta(days=1), periods=96, freq="h")
    return pd.DataFrame({"timestamp": ts, "temp_c": np.arange(96) / 10.0, "humidity": 80.0})


def _station(value, hour=ORIGIN - pd.Timedelta(hours=1)):
    return pd.Series([value], index=[hour])


def test_offset_compares_the_last_full_hour():
    weather = _weather()
    at = weather.set_index("timestamp")["temp_c"]
    served = (at[ORIGIN - pd.Timedelta(hours=1)] + at[ORIGIN]) / 2
    assert lt.station_offset(weather, _station(served + 1.5), ORIGIN) == pytest.approx(1.5)


def test_station_value_of_the_running_hour_is_not_used():
    assert np.isnan(lt.station_offset(_weather(), _station(9.0, ORIGIN), ORIGIN))


def test_correction_is_full_then_fades_and_leaves_the_rest():
    weather = _weather()
    before = weather.copy()
    out = lt.correct(weather, 2.0, ORIGIN)
    diff = (out["temp_c"] - weather["temp_c"]).set_axis(weather["timestamp"])
    got = [diff[ORIGIN + pd.Timedelta(hours=h)] for h in range(8)]
    assert got == pytest.approx([2.0, 2.0, 2.0, 1.5, 1.0, 0.5, 0.0, 0.0])
    assert (diff[: ORIGIN - pd.Timedelta(hours=1)] == 0).all()
    pd.testing.assert_series_equal(out["humidity"], weather["humidity"])
    pd.testing.assert_frame_equal(weather, before)


def test_without_a_station_value_nothing_changes():
    pd.testing.assert_frame_equal(lt.correct(_weather(), float("nan"), ORIGIN), _weather())


def test_station_series_is_local_and_unique_when_clocks_go_back():
    start = pd.Timestamp("2026-10-25 00:00", tz="UTC")  # 02:00 local, twice
    stats = [{"start": (start + pd.Timedelta(hours=i)).timestamp() * 1000, "mean": float(i)} for i in range(3)]
    s = lt.station_series(stats)
    assert list(s.index) == [pd.Timestamp("2026-10-25 02:00"), pd.Timestamp("2026-10-25 03:00")]
    assert s.iloc[0] == 0.5


def test_first_capture_of_the_hour_without_a_retrain():
    def sc(cid, ts, busy=False):
        return dict(capture_id=cid, ts_utc=ts, retrain_in_progress=busy)

    got = lt.hourly_captures(
        [
            sc("d", "2026-12-20T11:01:00+00:00"),
            sc("a", "2026-12-20T10:01:00+00:00", busy=True),
            sc("c", "2026-12-20T10:30:00+00:00"),
            sc("b", "2026-12-20T10:20:00+00:00"),
            sc("old", "2026-12-19T10:20:00+00:00"),
        ],
        pd.Timestamp("2026-12-20"),
    )
    assert [s["capture_id"] for s in got] == ["b", "d"]


def test_run_counts_models_from_other_libraries_and_waits_for_station_values(tmp_path, monkeypatch):
    def sc(cid, ts):
        return dict(capture_id=cid, ts_utc=ts, last_trained="m")

    class Captures:
        @staticmethod
        def list_captures(root, kind):
            return [
                sc("ok", "2026-12-20T09:01:00+00:00"),
                sc("old", "2026-12-20T10:01:00+00:00"),
                sc("broken", "2026-12-20T11:01:00+00:00"),
                sc("early", "2026-12-20T13:01:00+00:00"),  # 14:01 local, station values end with hour 12
            ]

    def replay(root, sidecar, ref, station, cache):
        if sidecar["capture_id"] == "old":
            raise IncompleteModelError("saved by another scikit-learn")
        if sidecar["capture_id"] == "broken":
            raise ValueError("boom")
        return pd.DataFrame(dict(origin=[ORIGIN], parity=["PASS"]))

    monkeypatch.setattr(lt.cr, "_capture_mod", lambda: Captures)
    monkeypatch.setattr(lt.cr, "reference_dir_for", lambda root, sidecar: tmp_path)
    monkeypatch.setattr(lt, "replay", replay)
    station = _station(1.0, pd.Timestamp("2026-12-20 12:00"))
    status = lt.run(tmp_path, tmp_path / "out", station, pd.Timestamp("2026-12-20"))
    assert (status["done"], status["other_libraries"], status["waiting"]) == (1, 1, 1)
    assert list(status["errors"]) == ["broken"]
    assert [p.stem for p in (tmp_path / "out" / "rows").iterdir()] == ["ok"]


# ── decision rule ────────────────────────────────────────────────────────────


def _rows(days=28, miss_days=5, gain=0.1, miss_gain=0.1, start=lt.FRESH_SINCE):
    """Hourly origins; every hour of base is 1 kWh too high, livetemp less so by *gain* in the first six hours."""
    parts = []
    for i, origin in enumerate(pd.date_range(start, periods=days * 24, freq="h")):
        miss = i // 24 < miss_days
        wobble = 1 + 0.2 * ((i // 24) % 3)
        for arm in ("base", lt.ARM):
            better = (miss_gain if miss else gain) * wobble if arm == lt.ARM else 0.0
            lead = np.arange(48)
            parts.append(
                pd.DataFrame(
                    dict(arm=arm, origin=origin, lead=lead, ts=origin + pd.to_timedelta(lead, unit="h"))
                    | dict(p50=2.0 - np.where(lead < 6, better, 0.0), y=1.0, parity="PASS")
                    | dict(offset=3.0 if miss else 0.5)
                )
            )
    return pd.concat(parts, ignore_index=True)


def _em(noninf=True, arm_pct=-5.0, base_pct=-5.0):
    checks = {f"{c}:{m}:noninf": noninf for c in ("a", "b") for m in ("day_abs", "night_abs", "mae3")}
    return dict(checks=checks, gate_pct={lt.ARM: arm_pct, "base": base_pct})


def _swing(arm=1.0):
    return pd.DataFrame({"range": {"base": 1.0, lt.ARM: arm}})


def test_pass_when_every_check_holds():
    res = lt.decide(_rows(), _em(), _swing(1.02))
    assert res["verdict"] == "PASS", res
    assert (res["days"], res["miss_days"]) == (28, 5)


@pytest.mark.parametrize("kw", [dict(days=27), dict(miss_days=4)])
def test_too_little_data_is_inconclusive_without_figures(kw):
    res = lt.decide(_rows(**kw), _em(), _swing())
    assert (res["verdict"], res["all"], res["miss"], res["checks"]) == ("INCONCLUSIVE", None, None, {})


@pytest.mark.parametrize(
    ("rows", "em", "swing", "check"),
    [
        (dict(gain=0.005, miss_gain=0.005), {}, 1.0, "intraday better"),
        (dict(miss_gain=-0.05), {}, 1.0, "better on misses"),
        ({}, dict(noninf=False), 1.0, "EM non-inferior"),
        ({}, {}, 1.03, "swing"),
        ({}, dict(arm_pct=-13.0, base_pct=-12.4), 1.0, "bias gate"),
    ],
)
def test_each_check_can_fail_alone(rows, em, swing, check):
    res = lt.decide(_rows(**rows), _em(**em), _swing(swing))
    assert res["verdict"] == "FAIL"
    assert [k for k, ok in res["checks"].items() if not ok] == [check]


def test_missing_noise_arm_is_inconclusive():
    res = lt.decide(_rows(), dict(checks={}, gate_pct={lt.ARM: -5.0, "base": -5.0}), _swing())
    assert res["verdict"] == "INCONCLUSIVE"


def test_gain_needs_a_confidence_interval_below_zero():
    per = lt.intraday(_rows())
    noisy = per.copy()
    noisy[lt.ARM] = noisy["base"] + np.where(per.index.normalize().day % 2 == 0, 0.5, -0.6)
    assert lt.gain(per)["ci_hi"] < 0
    assert lt.gain(noisy)["pct"] < -1 and lt.gain(noisy)["ci_hi"] > 0


def test_origins_with_missing_actuals_are_left_out():
    rows = _rows(days=2)
    rows.loc[rows["ts"] == lt.FRESH_SINCE + pd.Timedelta(hours=10), "y"] = np.nan
    assert len(lt.intraday(rows)) == 48 - 6


def _report(rows):
    raw = rows.drop(columns="y")
    actuals = pd.Series(1.0, index=pd.date_range("2026-11-01", "2027-02-01", freq="h"))
    daily = pd.Series(5.0, index=pd.date_range("2026-11-01", "2027-02-01", freq="D"))
    s1 = raw[(raw["arm"] == "base") & raw["origin"].dt.hour.isin([0, 6, 12, 18])].assign(arm="s1")
    return lt.report(raw, s1, actuals, daily)


def test_report_withholds_fresh_figures_until_the_data_suffice():
    text = _report(_rows(days=20))
    assert "20 of 28 days" in text and "withheld" in text
    assert "kWh" not in text


def test_report_shows_the_used_window_and_the_verdict():
    used = _rows(days=3, start=lt.USED_SINCE)
    text = _report(pd.concat([used, _rows(days=30)], ignore_index=True))
    assert "information only" in text
    assert text.splitlines()[-1] in ("PASS", "FAIL")


def test_used_window_does_not_need_parity():
    used = _rows(days=3, start=lt.USED_SINCE).assign(parity="FAIL")
    assert "72 origins" in _report(used)


def test_report_leaves_out_origins_without_parity():
    rows = _rows(days=20)
    rows.loc[rows["origin"] < lt.FRESH_SINCE + pd.Timedelta(days=2), "parity"] = "FAIL"
    assert "18 of 28 days" in _report(rows)
