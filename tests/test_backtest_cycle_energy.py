"""Tests for backtest.experiments.cycle_energy (#126 learned DHW cycle-energy simulation)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest.experiments.cycle_energy import excess, high_days, load_target


def _flat(start="2026-10-01", end="2026-10-31 23:00", value=1.0):
    idx = pd.date_range(start, end, freq="h")
    return pd.Series(value, index=idx), pd.Series(False, index=idx)


def test_excess_symmetric_and_causal():
    target, ev = _flat()
    target[pd.Timestamp("2026-10-15 12:00")] = 5.0
    h = pd.DatetimeIndex([pd.Timestamp("2026-10-15 12:00")])
    assert excess(target, h, set(), ev, causal=False).iloc[0] == pytest.approx(4.0)
    assert excess(target, h, set(), ev, causal=True).iloc[0] == pytest.approx(4.0)


def test_excess_skips_excluded_days_and_ev_hours():
    target, ev = _flat()
    h = pd.DatetimeIndex([pd.Timestamp("2026-10-15 12:00")])
    target[pd.Timestamp("2026-10-14 12:00")] = 9.0  # excluded day
    target[pd.Timestamp("2026-10-13 12:00")] = 9.0  # EV hour
    ev[pd.Timestamp("2026-10-13 12:00")] = True
    excluded = {pd.Timestamp("2026-10-14")}
    assert excess(target, h, excluded, ev, causal=True).iloc[0] == pytest.approx(0.0)


def test_excess_nan_with_fewer_than_five_neighbours_or_missing_target():
    target, ev = _flat(start="2026-10-11")
    h = pd.DatetimeIndex([pd.Timestamp("2026-10-15 12:00")])
    assert np.isnan(excess(target, h, set(), ev, causal=True).iloc[0])  # only 4 prior days
    target2, ev2 = _flat()
    target2[pd.Timestamp("2026-10-20 12:00")] = np.nan
    h2 = pd.DatetimeIndex([pd.Timestamp("2026-10-20 12:00")])
    assert np.isnan(excess(target2, h2, set(), ev2, causal=False).iloc[0])


def test_high_days_threshold_and_extra():
    tank = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2026-10-01 10:00", "2026-10-02 10:00", "2026-10-03 10:00"]),
            "buffer_temp": [54.4, 54.5, 50.0],
        }
    )
    assert high_days(tank, [pd.Timestamp("2026-10-03 13:00")]) == {
        pd.Timestamp("2026-10-02"),
        pd.Timestamp("2026-10-03"),
    }


def _csv(path, rows, cols=("timestamp", "kwh")):
    pd.DataFrame(rows, columns=list(cols)).to_csv(path, index=False)


def test_load_target_matches_formula(tmp_path):
    ts = ["2026-11-01", "2026-11-01 01:00:00"]  # bare date at midnight (mixed formats)
    _csv(tmp_path / "energy_history.csv", [(ts[0], 2.0), (ts[1], 0.1)], ("timestamp", "gross_kwh"))
    _csv(tmp_path / "grid_export.csv", [(ts[0], 0.5), (ts[1], 0.0)])
    _csv(tmp_path / "solar_production.csv", [(ts[0], 1.0), (ts[1], 0.0)])
    _csv(tmp_path / "battery_charge.csv", [(ts[0], 0.2), (ts[1], 0.0)])
    _csv(tmp_path / "battery_discharge.csv", [(ts[0], 0.0), (ts[1], 0.3)])
    _csv(tmp_path / "sub_spulmaschine_energy_consumption.csv", [(ts[0], 0.3), (ts[1], 0.0)])
    _csv(tmp_path / "sub_tumbler_energy_consumption.csv", [(ts[0], 0.0), (ts[1], 0.0)])
    _csv(tmp_path / "sub_waschmaschine_energy_consumption.csv", [(ts[0], 0.0), (ts[1], 0.9)])
    _csv(tmp_path / "ev_se_one_ev_charger_192_168_1_128_total_energy.csv", [(ts[0], 0.0), (ts[1], 0.06)])
    target, ev = load_target(tmp_path)
    assert target.iloc[0] == pytest.approx(2.0 - 0.5 + 1.0 - 0.2 - 0.3)
    assert target.iloc[1] == 0.0  # 0.1 + 0.3 - 0.9 - 0.06 < 0 -> clipped
    assert ev.tolist() == [False, True]


# --- Task 2: commit episodes and walk-forward learner ---------------------------------------------------------

from backtest.experiments.cycle_energy import (  # noqa: E402
    MIN_CYCLES,
    arm_corrections,
    combine_corrections,
    commit_table,
    learn_profile,
)


def _x(rows):
    return pd.DataFrame(rows, columns=["x0", "x1", "x2", "x3"], dtype=float)


def test_learn_profile_total_times_mean_shape_and_min_cycles():
    s = _x([[1, 0, 0, 0], [3, 1, 0, 0], [5, 2, 0, 0]])
    p = learn_profile(s)
    assert p.sum() == pytest.approx(4.0)  # median of window sums 1, 4, 7
    shape0 = np.mean([1.0, 0.75, 5 / 7])
    np.testing.assert_allclose(p, [4 * shape0, 4 * (1 - shape0), 0, 0])
    assert learn_profile(s.iloc[:2]) is None
    assert learn_profile(s, recent=2) is None
    assert MIN_CYCLES == 3


def test_learn_profile_total_survives_start_jitter():
    s = _x([[4, 0, 0, 0], [0, 4, 0, 0], [0, 0, 4, 0]])
    np.testing.assert_allclose(learn_profile(s), [4 / 3, 4 / 3, 4 / 3, 0])
    np.testing.assert_allclose(learn_profile(s, one_hour=True), [4, 0, 0, 0])


def test_learn_profile_recent_and_nan_rows():
    s = _x([[9, 0, 0, 0], [1, 0, 0, 0], [3, 0, 0, 0], [5, 0, 0, 0], [np.nan, 0, 0, 0]])
    np.testing.assert_allclose(learn_profile(s, recent=3), [3, 0, 0, 0])  # NaN row dropped, oldest row out
    np.testing.assert_allclose(learn_profile(s), [4, 0, 0, 0])


def test_learn_profile_no_shape_rows_and_negative_total():
    s = _x([[0.1, 0, 0, 0], [-0.2, 0, 0, 0], [0.0, 0.1, 0, 0]])
    np.testing.assert_allclose(learn_profile(s), [0.1, 0, 0, 0])  # no row > 0.3 kWh: shape falls back to offset 0
    s2 = _x([[-1, 0, 0, 0], [-2, 0, 0, 0], [-3, 0, 0, 0]])
    np.testing.assert_allclose(learn_profile(s2), [0, 0, 0, 0])  # negative total clipped at 0


# synthetic world: target 1.0 everywhere, tank 48 °C, each "ran" commit adds `kwh` at offset 0 and a tank spike


def _world(days=60, start="2026-09-01"):
    idx = pd.date_range(start, periods=days * 24, freq="h")
    target = pd.Series(1.0, index=idx)
    ev = pd.Series(False, index=idx)
    tank = pd.Series(48.0, index=idx)
    return target, ev, tank


def _entry(kind, date, hour, committed_at, target_c=60.0):
    return {
        "kind": kind,
        "date": date,
        "hour": hour,
        "target_c": target_c,
        "committed_at": committed_at,
        "cancelled_at": None,
    }


def _run(target, tank, date, hour, kwh=4.0, peak=59.5, offset=0):
    t = pd.Timestamp(f"{date} {hour:02d}:00") + pd.Timedelta(hours=offset)
    target[t] += kwh
    tank[t] = peak


def _tank_df(tank):
    return pd.DataFrame({"timestamp": tank.index, "buffer_temp": tank.to_numpy()})


def test_commit_table_final_verified_and_pairs():
    target, ev, tank = _world()
    _run(target, tank, "2026-09-10", 13)
    hist = [
        _entry("legionella", "2026-09-10", 12, "2026-09-10T04:00:00+00:00"),
        _entry("legionella", "2026-09-10", 13, "2026-09-10T11:00:00+00:00"),
        _entry("comfort_boost", "2026-09-10", 13, "2026-09-10T10:00:00+00:00", target_c=55.0),
        _entry("legionella", "2026-09-12", 12, "2026-09-12T04:00:00+00:00"),  # flat tank: did not run
        {**_entry("legionella", "2026-09-14", 12, "2026-09-14T04:00:00+00:00"), "cancelled_at": "x"},
    ]
    ct = commit_table(hist, _tank_df(tank))
    assert len(ct) == 4  # cancelled entry left out
    r12, r13, c13, r_flat = (ct.iloc[i] for i in range(4))
    assert not r12.final and r13.final and r13.verified is True and r13.learn_kind == "legionella"
    assert c13.final and c13.learn_kind is None  # same reheat as L 13, attributed to the higher target
    assert r_flat.final and r_flat.verified is False
    assert r13.peak_c == pytest.approx(59.5)
    assert r13.start == pd.Timestamp("2026-09-10 13:00")


def test_arm_corrections_learn_causally_with_fallback_and_phantoms():
    target, ev, tank = _world()
    hist = []
    for d in ("2026-09-05", "2026-09-12", "2026-09-19"):
        _run(target, tank, d, 12)
        hist.append(_entry("legionella", d, 12, f"{d}T04:00:00+00:00"))
    hist.append(_entry("legionella", "2026-09-22", 12, "2026-09-22T04:00:00+00:00"))  # phantom, earlier than target row
    hist.append(_entry("legionella", "2026-09-26", 12, "2026-09-26T04:00:00+00:00"))  # row under test
    ct = commit_table(hist, _tank_df(tank))
    excluded = high_days(_tank_df(tank))
    row = ct.iloc[-1]
    arms = arm_corrections(row, ct, target, ev, excluded, physics_kwh=1.03)
    np.testing.assert_allclose(arms["physics"], [1.03, 0, 0, 0])
    np.testing.assert_allclose(arms["none"], [0, 0, 0, 0])
    np.testing.assert_allclose(arms["learned"], [4, 0, 0, 0])
    np.testing.assert_allclose(arms["learned_1h"], [4, 0, 0, 0])
    np.testing.assert_allclose(arms["learned_commit"], [4, 0, 0, 0])  # median of 4, 4, 4, 0
    # third sample's window ends after the row is committed -> only 2 samples -> physics fallback
    early = row.copy()
    early["committed_at"] = pd.Timestamp("2026-09-19T10:00:00+00:00")
    arms2 = arm_corrections(early, ct, target, ev, excluded, physics_kwh=1.03)
    np.testing.assert_allclose(arms2["learned"], [1.03, 0, 0, 0])


def test_combine_corrections_one_per_hour_higher_target_wins():
    s = pd.Timestamp("2026-11-08 13:00")
    out = combine_corrections(
        [(55.0, s, np.array([2.0, 0, 0, 0])), (60.0, s - pd.Timedelta(hours=1), np.array([1.0, 3.0, 0.5, 0]))]
    )
    assert out[s - pd.Timedelta(hours=1)] == 1.0
    assert out[s] == 3.0  # legionella's offset-1 value, not 2.0 + 3.0
    assert out[s + pd.Timedelta(hours=1)] == 0.5
    assert out[s + pd.Timedelta(hours=3)] == 0.0  # comfort's offset 3 (0.0) where only comfort covers


def test_excess_asof_drops_neighbour_days_not_complete():
    target, ev = _flat()
    h = pd.DatetimeIndex([pd.Timestamp("2026-10-15 12:00")])
    for d in range(16, 26):
        target[pd.Timestamp(f"2026-10-{d} 12:00")] = 3.0  # future neighbours, all higher
    # asof 10-16 06:00: 10-16 not complete -> only past days (all 1.0) count
    assert excess(target, h, set(), ev, causal=False, asof=pd.Timestamp("2026-10-16 06:00")).iloc[0] == pytest.approx(
        0.0
    )
    assert excess(target, h, set(), ev, causal=False).iloc[0] == pytest.approx(-1.0)  # median of 10x1, 10x3 = 2


# --- Task 3: scoring and report ---------------------------------------------------------------------------------

from backtest.experiments.cycle_energy import paired_bootstrap, run_proxy, score_window, sign_test  # noqa: E402


def test_score_window_blocks_and_misplaced_energy():
    start = pd.Timestamp("2026-11-18 09:00")  # offsets -1..4 = 08..13 -> blocks 06-09, 09-12, 12-15
    truth = pd.Series(0.0, index=pd.date_range("2026-11-18 06:00", periods=9, freq="h"))
    truth[start + pd.Timedelta(hours=1)] = 4.0
    r = score_window(
        start, truth, pd.Series(np.array([4, 0, 0, 0.0]), index=[start + pd.Timedelta(hours=k) for k in range(4)])
    )
    assert r["block_mae"] == 0 and r["sum_abs"] == 0 and r["hourly_mae"] == pytest.approx(8 / 6)
    r0 = score_window(start, truth, pd.Series(dtype=float))
    assert r0["block_mae"] == pytest.approx(4 / 3) and r0["sum_abs"] == pytest.approx(4.0)


def test_score_window_nan_when_window_truth_missing():
    start = pd.Timestamp("2026-11-18 09:00")
    truth = pd.Series(np.nan, index=pd.date_range("2026-11-18 06:00", periods=9, freq="h"))
    assert np.isnan(score_window(start, truth, pd.Series(dtype=float))["block_mae"])


def test_sign_test():
    assert sign_test(np.array([-1.0] * 8)) == pytest.approx(0.5**8)
    assert sign_test(np.array([-1.0, 1.0, 0.0])) == pytest.approx(0.75)  # tie dropped, P(X>=1 | n=2)


def test_paired_bootstrap_ci_contains_mean_and_is_deterministic():
    diff = pd.Series([-1.0, -2.0, -0.5, -1.5, 0.2])
    groups = pd.Series(["a", "a", "b", "c", "d"])
    m, lo, hi = paired_bootstrap(diff, groups, n=500, seed=1)
    assert lo <= m <= hi and (m, lo, hi) == paired_bootstrap(diff, groups, n=500, seed=1)
    assert m == pytest.approx(diff.mean())


def test_run_proxy_learned_beats_physics_on_synthetic_runs():
    target, ev, tank = _world(days=70)
    hist = []
    for i, d in enumerate(("2026-09-05", "2026-09-12", "2026-09-19", "2026-09-26", "2026-10-03")):
        _run(target, tank, d, 12, kwh=4.0)
        hist.append(_entry("legionella", d, 12, f"{d}T04:00:00+00:00"))
    rows = run_proxy(hist, target, ev, _tank_df(tank), physics_kwh=1.03)
    last = rows[(rows.date == "2026-10-03")].set_index("arm")
    assert last.loc["learned", "block_mae"] < last.loc["physics", "block_mae"]
    assert last.loc["learned", "sum_abs"] == pytest.approx(0.0, abs=1e-9)
    assert set(rows.columns) >= {
        "kind",
        "date",
        "hour",
        "arm",
        "block_mae",
        "sum_abs",
        "hourly_mae",
        "in_E",
        "final",
        "verified",
    }


def test_verdict_insufficient_below_min_episodes_for_both_kinds():
    from backtest.experiments.cycle_energy import ARMS, verdict

    rows = pd.DataFrame(
        [
            dict(
                kind="comfort_boost",
                date=f"2026-10-0{i}",
                hour=12,
                committed_at=f"2026-10-0{i}T04:00Z",
                in_E=True,
                arm=a,
                block_mae=1.0,
                hourly_mae=0.5,
            )
            for i in range(1, 4)
            for a in ARMS
        ]
    )
    assert verdict(rows, None, "comfort_boost")[0] == "insufficient data"


def test_main_keep_ev_clears_mask(tmp_path, monkeypatch):
    import backtest.experiments.cycle_energy as ce

    seen = {}
    idx = pd.date_range("2026-10-01", periods=3, freq="h")
    monkeypatch.setattr(ce, "load_target", lambda d: (pd.Series(1.0, index=idx), pd.Series(True, index=idx)))
    monkeypatch.setattr(ce, "load_tank", lambda d: pd.DataFrame({"timestamp": idx, "buffer_temp": 48.0}))
    monkeypatch.setattr(ce, "_history_from_captures", lambda d: [])
    monkeypatch.setattr(ce, "run_proxy", lambda h, t, ev, tank: seen.setdefault("ev", ev) is None or pd.DataFrame())
    monkeypatch.setattr(ce, "report", lambda rows, cap: None)
    ce.main([str(tmp_path), "--captures", str(tmp_path), "--no-capture-era", "--keep-ev"])
    assert not seen["ev"].any()
