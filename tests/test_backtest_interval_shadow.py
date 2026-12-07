"""backtest.interval_shadow on synthetic rows and fake capture dirs."""

import json

import pandas as pd
import pytest
from energy_forecast import capture

from backtest import interval_shadow as ish

D0 = pd.Timestamp("2026-12-03")


def _res(**kw):
    base = dict(n_days=20, IS_s=10.0, IS_c=8.0, above_c=0.10, below_c=0.10, max_week_above_c=0.20)
    return {**base, **kw}


def test_verdict_inconclusive_below_14_days():
    assert ish.verdict(_res(n_days=13)) == "INCONCLUSIVE"


def test_verdict_pass():
    assert ish.verdict(_res()) == "PASS"


def test_verdict_fail_on_above():
    assert ish.verdict(_res(above_c=0.16)) == "FAIL"


def test_verdict_fail_on_week():
    assert ish.verdict(_res(max_week_above_c=0.30)) == "FAIL"


def test_verdict_fail_on_interval_score():
    assert ish.verdict(_res(IS_c=9.5)) == "FAIL"


def _actuals(start, hours, val=1.0):
    return pd.Series(val, index=pd.date_range(start, periods=hours, freq="h"))


def test_score_interval_score_formula():
    # block actuals are 3.0 each (3 h of 1.0)
    rows = pd.DataFrame(
        {
            "run_day": [D0] * 3,
            "run_hour": [6] * 3,
            "block_start": [D0 + pd.Timedelta(hours=h) for h in (0, 3, 6)],
            "p50": [3.0] * 3,
            "lo_s": [2.0, 3.5, 1.0],  # inside; y below lo (pen 5); inside
            "hi_s": [4.0, 5.0, 2.0],  # y above hi on the third (pen 10)
            "lo_c": [2.5, 2.5, 2.5],
            "hi_c": [3.5, 3.5, 3.5],
        }
    )
    res = ish.score_shadow(rows, _actuals(D0, 9))
    # shipped: widths 2,1.5,1 -> 4.5; penalties 10*0.5 + 10*1 = 15 -> (4.5+15)/3
    assert res["IS_s"] == pytest.approx(6.5)
    assert res["IS_c"] == pytest.approx(1.0)
    assert res["cover_s"] == pytest.approx(1 / 3) and res["below_s"] == pytest.approx(1 / 3)
    assert res["above_s"] == pytest.approx(1 / 3) and res["cover_c"] == 1.0
    assert res["max_week_above_c"] == 0.0 and res["n_days"] == 1


def test_n_days_counts_only_scored_days():
    rows = pd.DataFrame(
        {
            "run_day": [D0, D0 + pd.Timedelta(days=1)],
            "run_hour": [6, 6],
            "block_start": [D0, D0 + pd.Timedelta(days=1)],
            "p50": [3.0, 3.0],
            "lo_s": [2.0, 2.0],
            "hi_s": [4.0, 4.0],
            "lo_c": [2.0, 2.0],
            "hi_c": [4.0, 4.0],
        }
    )
    res = ish.score_shadow(rows, _actuals(D0, 3))  # no actuals for day 2
    assert res["n_days"] == 1


def test_load_actuals_from_pred_history(tmp_path):
    f = tmp_path / "ph.json"
    f.write_text(json.dumps({"pred": {}, "actuals": {"2026-12-03T01:00:00": 0.5, "2026-12-03T00:00:00": 0.25}}))
    s = ish.load_actuals(f)
    assert list(s.index) == [pd.Timestamp("2026-12-03 00:00"), pd.Timestamp("2026-12-03 01:00")]
    assert list(s) == [0.25, 0.5]


def _bands(status="shadow", off=0.0):
    def side(d):
        return {
            "next_3h_low": 0.0,
            "next_3h_high": 0.0,
            "today_low": 0.0,
            "today_high": 0.0,
            "tomorrow_low": 10.0 + d,
            "tomorrow_high": 30.0 + d,
            "blocks_today_low": {k: 1.0 + d for k in ish.BLOCKS},
            "blocks_today_high": {k: 5.0 + d for k in ish.BLOCKS},
            "blocks_tomorrow_low": {k: 1.0 + d for k in ish.BLOCKS},
            "blocks_tomorrow_high": {k: 5.0 + d for k in ish.BLOCKS},
        }

    return {"status": status, "shipped": side(0.0), "calibrated": side(off), "n_days": 12}


def _write(root, now, bands):
    day = now.normalize()
    ts = pd.date_range(day, periods=48, freq="h")
    pub = pd.DataFrame({"timestamp": ts, "predicted_kwh": 1.0})
    payload = {"now_local": now, "published_predictions": pub, "bands": bands}
    return capture.write_capture(root, "predict", payload, {}, now.tz_localize("UTC"))


def test_collect_picks_first_capture_after_6_and_18(tmp_path):
    for h, m in ((5, 0), (6, 10), (7, 0), (12, 0), (18, 5), (19, 0)):
        _write(tmp_path, D0 + pd.Timedelta(hours=h, minutes=m), _bands(off=0.5))
    rows = ish.collect(tmp_path, D0)
    assert set(rows["run_hour"]) == {6, 18}
    r6 = rows[rows["run_hour"] == 6]
    # 06:10 run: tomorrow's 8 blocks plus today's blocks starting after 06:10 (09..21 -> 5)
    assert len(r6) == 8 + 5
    assert r6["block_start"].min() == D0 + pd.Timedelta(hours=9)
    r18 = rows[rows["run_hour"] == 18]
    assert len(r18) == 8 + 1  # 21_24 today only
    assert (rows["p50"] == 3.0).all()
    assert (rows["lo_c"] - rows["lo_s"]).round(6).eq(0.5).all()


def test_collect_skips_non_shadow_status(tmp_path):
    _write(tmp_path, D0 + pd.Timedelta(hours=6, minutes=10), _bands(status="warming_up"))
    _write(tmp_path, D0 + pd.Timedelta(hours=6, minutes=20), {"status": "error"})
    _write(tmp_path, D0 + pd.Timedelta(hours=18, minutes=5), _bands(status="basis_pending"))
    assert ish.collect(tmp_path, D0).empty
    _write(tmp_path, D0 + pd.Timedelta(hours=6, minutes=30), _bands(status="live"))
    assert set(ish.collect(tmp_path, D0)["run_hour"]) == {6}


def test_collect_single_evening_capture_is_only_the_18h_run(tmp_path):
    _write(tmp_path, D0 + pd.Timedelta(hours=18, minutes=5), _bands())
    rows = ish.collect(tmp_path, D0)
    assert set(rows["run_hour"]) == {18}
    assert len(rows) == 8 + 1


def test_collect_ignores_captures_before_since(tmp_path):
    _write(tmp_path, D0 - pd.Timedelta(days=5) + pd.Timedelta(hours=6, minutes=10), _bands())
    _write(tmp_path, D0 - pd.Timedelta(days=1) + pd.Timedelta(hours=6, minutes=10), _bands())
    assert ish.collect(tmp_path, D0).empty


def _week_rows(first_week_days, second_week_days):
    """Week 1 (Mon 2026-11-30) days all exceed P90; week 2 (Mon 2026-12-07) days never do. 4 blocks per day."""
    days = [pd.Timestamp("2026-11-30") + pd.Timedelta(days=i) for i in range(first_week_days)]
    days += [pd.Timestamp("2026-12-07") + pd.Timedelta(days=i) for i in range(second_week_days)]
    starts = [d + pd.Timedelta(hours=3 * k) for d in days for k in range(4)]
    n_bad = 4 * first_week_days
    rows = pd.DataFrame(
        {
            "run_day": [s.normalize() for s in starts],
            "run_hour": 6,
            "block_start": starts,
            "p50": 3.0,
            "lo_s": 2.0,
            "hi_s": 4.0,
            "lo_c": 2.0,
            "hi_c": [2.5] * n_bad + [4.0] * (len(starts) - n_bad),  # y=3 > 2.5 in week 1
        }
    )
    act = pd.concat([_actuals(pd.Timestamp("2026-11-30"), 24 * 14)])
    return rows, act


def test_max_week_above_ignores_weeks_with_fewer_than_4_run_days():
    rows, act = _week_rows(3, 4)
    res = ish.score_shadow(rows, act)
    assert res["above_c"] > 0 and res["max_week_above_c"] == 0.0
    assert ish.verdict({**_res(), "max_week_above_c": res["max_week_above_c"]}) == "PASS"


def test_max_week_above_counts_weeks_with_4_run_days():
    rows, act = _week_rows(4, 4)
    res = ish.score_shadow(rows, act)
    assert res["max_week_above_c"] == 1.0
    assert ish.verdict({**_res(), "max_week_above_c": res["max_week_above_c"]}) == "FAIL"


def test_collect_reports_unloadable_and_skipped_counts(tmp_path):
    _write(tmp_path, D0 + pd.Timedelta(hours=6, minutes=10), {**_bands(), "status": "off"})
    rows = ish.collect(tmp_path, D0)
    assert rows.attrs["capture_stats"] == {"unloadable": 0, "skipped_status": 1}
    assert "skipped (bands status): 1" in ish.report({"n_rows": 0}, rows.attrs["capture_stats"])
