"""backtest.hourly_shape on synthetic rows and fake capture dirs."""

import json

import numpy as np
import pandas as pd
import pytest
from energy_forecast import capture

from backtest import hourly_shape as hs

D0 = pd.Timestamp("2026-12-03")


def _series(start, hours, val=1.0):
    return pd.Series(val, index=pd.date_range(start, periods=hours, freq="h"), dtype=float)


def test_shares_shape_sums_to_one_and_follows_forecast():
    np.testing.assert_allclose(hs.shares(np.array([1.0, 2.0, 3.0]), "shape"), [1 / 6, 2 / 6, 3 / 6])


def test_shares_zero_forecast_is_even():
    np.testing.assert_allclose(hs.shares(np.zeros(3), "shape"), [1 / 3] * 3)


def test_shares_blend():
    np.testing.assert_allclose(hs.shares(np.array([0.0, 0.0, 3.0]), "blend"), [1 / 6, 1 / 6, 4 / 6])


def test_shares_even():
    np.testing.assert_allclose(hs.shares(np.array([5.0, 0.0, 1.0]), "even"), [1 / 3] * 3)


def test_pick_capture_nearest_24h_within_3h():
    block = D0 + pd.Timedelta(days=1, hours=9)
    nows = pd.DatetimeIndex([block - pd.Timedelta(hours=25), block - pd.Timedelta(hours=22)])
    assert hs.pick_capture(nows, block) == 0
    assert hs.pick_capture(pd.DatetimeIndex([block - pd.Timedelta(hours=20)]), block) is None


def test_pick_capture_other_lead():
    block = D0 + pd.Timedelta(days=1, hours=9)
    nows = pd.DatetimeIndex([block - pd.Timedelta(hours=24), block - pd.Timedelta(hours=6)])
    assert hs.pick_capture(nows, block, lead_h=6) == 1


def _caps_for(day, fc):
    """One capture 24 h before ``day`` covering ``day`` with the given forecast Series."""
    return [(day - pd.Timedelta(hours=24), fc)]


def test_block_rows_skips_incomplete_actuals_and_forecast():
    d1 = D0 + pd.Timedelta(days=1)
    act = _series(d1, 24).drop(d1 + pd.Timedelta(hours=1))
    fc = _series(d1, 24, 0.5)
    rows = hs.block_rows(_caps_for(d1, fc), act)
    starts = set(rows["start"])
    assert d1 not in starts and d1 + pd.Timedelta(hours=3) in starts
    fc2 = fc.drop(d1 + pd.Timedelta(hours=4))
    rows2 = hs.block_rows(_caps_for(d1, fc2), act)
    assert d1 + pd.Timedelta(hours=3) not in set(rows2["start"])


def test_block_rows_spring_forward_block_skipped():
    d1 = pd.Timestamp("2027-03-28")
    fc = _series(d1, 24, 0.5)  # real captures contain the phantom naive 02:00
    act = _series(d1, 24).drop(d1 + pd.Timedelta(hours=2))  # actuals have no 02:00
    rows = hs.block_rows(_caps_for(d1, fc), act)
    starts = set(rows["start"])
    assert d1 not in starts and d1 + pd.Timedelta(hours=3) in starts


def test_block_rows_drops_last_actuals_hour():
    d1 = D0 + pd.Timedelta(days=1)
    act = _series(d1, 6)  # 00:00..05:00; 05:00 may be in progress
    rows = hs.block_rows(_caps_for(d1, _series(d1, 24, 0.5)), act)
    assert list(rows["start"]) == [d1]


def test_block_rows_values():
    d1 = D0 + pd.Timedelta(days=1)
    act = _series(d1, 4)
    fc = pd.Series([0.1, 0.2, 0.3] + [0.0] * 21, index=pd.date_range(d1, periods=24, freq="h"))
    rows = hs.block_rows(_caps_for(d1, fc), act)
    r = rows.iloc[0]
    assert [r.f0, r.f1, r.f2] == pytest.approx([0.1, 0.2, 0.3])
    assert [r.y0, r.y1, r.y2] == [1.0, 1.0, 1.0]


def _rows(y, f, start=D0):
    return pd.DataFrame([{"start": start, **{f"y{i}": y[i] for i in range(3)}, **{f"f{i}": f[i] for i in range(3)}}])


def test_score_known_mae():
    res = hs.score(_rows([0.0, 0.0, 3.0], [0.0, 0.0, 1.0]))
    assert res["mae_even"] == pytest.approx(4 / 3)
    assert res["mae_shape"] == pytest.approx(0.0)
    assert res["gain_shape"] == pytest.approx(1.0)
    assert res["mae_blend"] == pytest.approx(2 / 3)
    assert res["gain_blend"] == pytest.approx(0.5)
    assert res["n_days"] == 1 and res["n_blocks"] == 1
    assert res["per_slot"][0] == (1, pytest.approx(4 / 3), pytest.approx(0.0))


def test_score_empty():
    res = hs.score(pd.DataFrame(columns=["start", "y0", "y1", "y2", "f0", "f1", "f2"]))
    assert res["n_days"] == 0 and res["n_blocks"] == 0
    assert hs.verdict(res) == "INCONCLUSIVE"


def test_verdict_thresholds():
    assert hs.verdict({"n_days": 13, "mae_even": 1.0, "mae_shape": 0.5}) == "INCONCLUSIVE"
    assert hs.verdict({"n_days": 14, "mae_even": 1.0, "mae_shape": 0.97}) == "PASS"
    assert hs.verdict({"n_days": 14, "mae_even": 1.0, "mae_shape": 0.971}) == "FAIL"


def _write(root, now, values):
    ts = pd.date_range(now.floor("h"), periods=len(values), freq="h")
    return _write_ts(root, now, ts, values)


def _write_ts(root, now, ts, values):
    pub = pd.DataFrame({"timestamp": ts, "predicted_kwh": values})
    return capture.write_capture(
        root, "predict", {"now_local": now, "published_predictions": pub}, {}, now.tz_localize("UTC")
    )


def test_collect_counts_unloadable_and_keeps_first_duplicate(tmp_path):
    n1 = D0 + pd.Timedelta(hours=6, minutes=1)
    n2 = D0 + pd.Timedelta(hours=7, minutes=1)
    _write(tmp_path, n1, [1.0] * 48)
    ts = list(pd.date_range(n2.floor("h"), periods=3, freq="h"))
    _write_ts(tmp_path, n2, ts + [ts[-1]], [0.1, 0.2, 0.3, 9.9])  # duplicated last hour
    bad = "20261203T080100000000Z"
    (tmp_path / "predict" / f"{bad}.pkl.gz").write_bytes(b"not a gzip")
    (tmp_path / "predict" / f"{bad}.json").write_text(
        json.dumps({"capture_id": bad, "ts_utc": "2026-12-03T08:01:00+00:00"})
    )
    caps, stats = hs.collect(tmp_path)
    assert stats["unloadable"] == 1
    assert [c[0] for c in caps] == [n1, n2]
    p2 = caps[1][1]
    assert len(p2) == 3 and p2.iloc[-1] == pytest.approx(0.3)


def test_report_ends_with_verdict():
    res = hs.score(_rows([0.0, 0.0, 3.0], [0.0, 0.0, 1.0]))
    out = hs.report(res, {"unloadable": 2}, info_gain=0.05)
    assert out.splitlines()[-1] == "verdict: INCONCLUSIVE"
    assert "unloadable: 2" in out and "info only" in out
