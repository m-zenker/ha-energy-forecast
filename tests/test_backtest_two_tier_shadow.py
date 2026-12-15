"""Holdout-B shadow scorer: served weather, origin pairing, population, statistics, look verdicts, code hash."""

import numpy as np
import pandas as pd
import pytest

from backtest import two_tier_shadow as tts


def _world(days=120, start="2025-11-01"):
    ts = pd.date_range(start, periods=days * 24, freq="h")
    temp = 5 + 5 * np.sin(np.arange(len(ts)) / 240)
    weather = pd.DataFrame({"timestamp": ts, "temp_c": temp, "sunshine_min": 0.0})
    actual = pd.Series(0.5 + 0.05 * np.maximum(0, 15 - temp), index=ts)
    return actual, weather


def _rows(actual, origins, arms=("base", "s1"), parity="PASS"):
    out = []
    for i, origin in enumerate(origins):
        cutoff = origin.normalize() - pd.Timedelta(hours=6)
        ts = pd.date_range(origin, periods=48, freq="h")
        p = actual.reindex(ts).to_numpy() * 1.3
        for arm in arms:
            out.append(
                pd.DataFrame(
                    {
                        "arm": arm,
                        "origin": origin,
                        "cutoff": cutoff,
                        "ts": ts,
                        "lead": np.arange(48),
                        "p50": p,
                        "lo": p * 0.8,
                        "hi": p * 1.2,
                        "parity": parity,
                        "capture_id": f"cap{i}",
                    }
                )
            )
    return pd.concat(out, ignore_index=True)


def _served(weather, ids, shift=0.0):
    w = weather.copy()
    w["temp_c"] = w["temp_c"] + shift
    return {i: w for i in ids}


def test_served_weather_used_not_archive():
    actual, weather = _world()
    rows = _rows(actual, [pd.Timestamp("2026-02-10 18:00")])
    same = tts.apply_c_served(rows, _served(weather, ["cap0"]), actual, weather, holidays=())
    colder = tts.apply_c_served(rows, _served(weather, ["cap0"], shift=-5.0), actual, weather, holidays=())
    a = same[same["arm"] == "C-live-prop"]["p50"].to_numpy()
    b = colder[colder["arm"] == "C-live-prop"]["p50"].to_numpy()
    assert not np.allclose(a, b)


def test_missing_origin_dropped_for_all_arms_before_day_ahead():
    actual, _ = _world()
    o = [pd.Timestamp("2026-02-10 18:00"), pd.Timestamp("2026-02-11 00:00")]
    rows = _rows(actual, o)
    kept = tts.paired_origins(rows, arms=("base", "s1"), served={"cap0": object()})  # cap1 has no served weather
    assert set(kept["origin"]) == {o[0]}
    rows2 = rows[~((rows["arm"] == "s1") & (rows["origin"] == o[1]))]
    kept2 = tts.paired_origins(rows2, arms=("base", "s1"), served={"cap0": 1, "cap1": 1})
    assert set(kept2["origin"]) == {o[0]}


def test_parity_fail_origin_dropped():
    actual, _ = _world()
    rows = _rows(actual, [pd.Timestamp("2026-02-10 18:00")], parity="FAIL")
    assert tts.paired_origins(rows, arms=("base", "s1"), served={"cap0": 1}).empty


def test_partial_forecast_day_noop_and_not_in_population():
    actual, weather = _world()
    rows = _rows(actual, [pd.Timestamp("2026-02-10 18:00")])
    served = weather[weather["timestamp"] < pd.Timestamp("2026-02-11 12:00")]  # D=02-11 only half covered
    out = tts.apply_c_served(rows, {"cap0": served}, actual, weather, holidays=())
    c = out[out["arm"] == "C-live-prop"].reset_index(drop=True)
    b = out[out["arm"] == "base"].reset_index(drop=True)
    np.testing.assert_allclose(c["p50"], b["p50"])
    assert not c["c_changed"].any()


def test_population_is_c_changed_days():
    actual, weather = _world()
    warm = weather.copy()
    warm["temp_c"] = 20.0  # served forecast says warm → C no-op → not in population
    rows = _rows(actual, [pd.Timestamp("2026-02-10 18:00")])
    out = tts.apply_c_served(rows, {"cap0": warm}, actual, weather, holidays=())
    assert not out.loc[out["arm"] == "C-live-prop", "c_changed"].any()
    out2 = tts.apply_c_served(rows, {"cap0": weather}, actual, weather, holidays=())
    assert out2.loc[out2["arm"] == "C-live-prop", "c_changed"].any()


def test_newey_west_se_ge_iid_on_autocorrelated_series():
    rng = np.random.default_rng(0)
    e = rng.normal(size=400)
    x = np.convolve(e, np.ones(4) / 4, mode="same") - 0.1  # positively autocorrelated
    s = tts.diff_stats(pd.Series(x), base_sum=100.0)
    assert s["se_nw"] > s["se_iid"]
    assert s["z"] == pytest.approx(s["mean"] / max(s["se_nw"], s["se_iid"]))


def _st(mean, se, n):
    return {"mean": mean, "se_iid": se, "se_nw": se, "z": mean / se, "n": n, "pct": 100 * mean}


def test_look_verdict_states():
    ok = {"pass": True}
    lv = tts.look_verdict
    assert lv(_st(-1, 0.1, 20), _st(-1, 0.1, 20), ok, n_cold=20)["state"] == "INCONCLUSIVE"
    assert lv(_st(-1, 0.1, 30), _st(-1, 0.1, 30), ok, n_cold=10)["state"] == "INCONCLUSIVE"
    assert lv(_st(-1, 0.3, 30), _st(-1, 0.3, 30), ok, n_cold=20)["state"] == "PASS"  # z = -3.33
    assert lv(_st(-1, 0.3, 30), _st(-1, 0.3, 10), ok, n_cold=20)["state"] == "CONTINUE"  # newest epoch < 14 d
    assert lv(_st(-1, 0.3, 30), _st(-1, 0.3, 30), {"pass": False}, n_cold=20)["state"] == "CONTINUE"
    assert lv(_st(0.1, 0.3, 30), _st(0.1, 0.3, 30), ok, n_cold=20)["state"] == "FUTILE"
    assert lv(_st(-1, 0.45, 30), _st(-1, 0.45, 30), ok, n_cold=20)["state"] == "CONTINUE"  # z = -2.2
    assert lv(_st(-1, 0.45, 60), _st(-1, 0.45, 60), ok, n_cold=20)["state"] == "PASS"  # look 2, -2.2 ≤ -1.98
    assert lv(_st(-1, 0.6, 60), _st(-1, 0.6, 60), ok, n_cold=20)["state"] == "FAIL"  # look 2, -1.67


def test_select_days_pilot_refuses_window():
    days = pd.Series(pd.date_range("2026-12-10", "2026-12-20", freq="D"))
    pilot = tts.select_days(days, pilot=True)
    assert pilot.max() <= pd.Timestamp("2026-12-15") and pilot.min() >= pd.Timestamp("2026-11-26")
    live = tts.select_days(days, pilot=False)
    assert live.min() >= pd.Timestamp("2026-12-16")


def test_code_hash_mismatch_inconclusive(tmp_path):
    p = tmp_path / "prereg.md"
    p.write_text("code_hash: deadbeef\n")
    assert tts.frozen_ok(p) is False
    p.write_text(f"code_hash: {tts.code_hash()}\n")
    assert tts.frozen_ok(p) is True


def test_epochs_mechanical(monkeypatch):
    monkeypatch.setattr(tts, "_touches_forecast", lambda a, b: b in {"v2", "v4"})
    deploys = [
        (pd.Timestamp("2026-12-01"), "v1"),
        (pd.Timestamp("2026-12-10"), "v2"),
        (pd.Timestamp("2026-12-20"), "v3"),
        (pd.Timestamp("2027-01-05"), "v4"),
    ]
    assert tts.epochs(deploys) == [pd.Timestamp("2026-12-10"), pd.Timestamp("2027-01-05")]


def test_sign_flip_with_smaller_window_bias_passes_guardrails():
    days = list(pd.date_range("2026-12-16", periods=10, freq="D"))
    idx = lambda a: pd.MultiIndex.from_product([[a], days], names=["arm", "day"])  # noqa: E731
    table = pd.concat(
        [
            pd.DataFrame({"mae3": 1.0, "bias": 2.0, "cold": True}, index=idx("base")),
            pd.DataFrame({"mae3": 0.9, "bias": 1.0, "cold": True}, index=idx("C")),
        ]
    )
    win = pd.concat(
        [
            pd.DataFrame({"bias_day": 0.5, "bias_night": 1.8}, index=idx("base")),
            pd.DataFrame({"bias_day": -0.3, "bias_night": 1.3}, index=idx("C")),  # day flips sign, |bias| shrinks
        ]
    )
    g = tts.guardrails(table, win, "C", days, days)
    assert g["new_trade"] is True  # still reported
    assert g["pass"]
    worse = win.copy()
    worse.loc[("C", slice(None)), "bias_night"] = 1.9  # night |bias| +5.6 % > 2.0 % tolerance
    assert not tts.guardrails(table, worse, "C", days, days)["pass"]
