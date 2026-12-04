"""#133 scorer: jump metric and the frozen decision rule (backtest only)."""

from __future__ import annotations

import pandas as pd
import pytest

from backtest.experiments import setpoint_133_score as sc


def _rows(origins, arm="base", level=1.0, step=()):
    parts = []
    for o in origins:
        o = pd.Timestamp(o)
        ts = pd.date_range(o, periods=48, freq="h")
        lvl = level(o) if callable(level) else level
        parts.append(
            pd.DataFrame(
                {
                    "arm": arm,
                    "origin": o,
                    "ts": ts,
                    "p50": lvl,
                    "parity": "PASS",
                    "sp_step": o in [pd.Timestamp(s) for s in step],
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def test_jump_pairs_skip_gaps():
    pairs = sc.jump_pairs(_rows(["2026-12-04 03:00", "2026-12-04 05:00"]))
    assert pairs.empty


def test_jump_pairs_values():
    o0, o1 = pd.Timestamp("2026-12-04 03:00"), pd.Timestamp("2026-12-04 04:00")
    rows = _rows([o0, o1], level=lambda o: 1.5 if o == o1 else 1.0, step=[o1])
    (p,) = sc.jump_pairs(rows).to_dict("records")
    assert p["d_tomorrow"] == pytest.approx(12.0)
    assert p["d_rest"] == pytest.approx(0.5 * 20)  # 04:00..23:00 = 20 common hours of 12-04
    assert p["J"] == pytest.approx(22.0) and p["sp_step"] is True


def test_jump_pairs_drop_parity_fail_origins():
    rows = _rows(["2026-12-04 03:00", "2026-12-04 04:00"])
    rows.loc[rows["origin"] == pd.Timestamp("2026-12-04 04:00"), "parity"] = "FAIL"
    assert sc.jump_pairs(rows).empty


def _jump(base=(10.0, 1.0), **arms):
    d = {"base": base, **arms}
    return pd.DataFrame({a: {"step_J": v[0], "other_J": v[1]} for a, v in d.items()}).T


def _verdict(arm, score=7.0, ok=True, better=False, days=14):
    checks = {"today@06:day_abs": ok, "today@06:day_abs:better": better, "guard:p90": True}
    return {"arm": arm, "score": score, "checks": checks, "days": {"today@06": days, "tomorrow@18": days}}


def test_decide_jump_pass_needs_both():
    res = sc.decide(_jump(spprofile=(4.0, 1.2)), [_verdict("spprofile")], binding={})
    assert res["eligible"] == [] and "other_J" in " ".join(res["reasons"]["spprofile"])


def test_decide_accuracy_ignores_better_checks():
    res = sc.decide(_jump(spprofile=(4.0, 1.0)), [_verdict("spprofile", better=False)], binding={})
    assert res["eligible"] == ["spprofile"] and res["recommended"] == "spprofile"


def test_decide_accuracy_needs_14_days():
    res = sc.decide(_jump(spprofile=(4.0, 1.0)), [_verdict("spprofile", days=13)], binding={})
    assert res["eligible"] == []


def test_decide_tie_goes_to_spprofile():
    j = _jump(spprofile=(4.0, 1.0), tpcap=(4.0, 1.0))
    res = sc.decide(j, [_verdict("spprofile", 7.10), _verdict("tpcap", 7.00)], binding={"tpcap": 0.5})
    assert res["recommended"] == "spprofile"
    res = sc.decide(j, [_verdict("spprofile", 7.30), _verdict("tpcap", 7.00)], binding={"tpcap": 0.5})
    assert res["recommended"] == "tpcap"


def test_decide_noss_never_recommended():
    j = _jump(spprofile=(4.0, 1.0), noss=(1.0, 1.0))
    res = sc.decide(j, [_verdict("spprofile", 7.0), _verdict("noss", 5.0)], binding={})
    assert res["recommended"] == "spprofile"
    assert any("diagnostic" in r for r in res["reasons"]["noss"])


def test_decide_tpcap_not_binding():
    res = sc.decide(_jump(tpcap=(4.0, 1.0)), [_verdict("tpcap")], binding={"tpcap": 0.03})
    assert res["eligible"] == [] and any("not binding" in r for r in res["reasons"]["tpcap"])


def test_binding_share_from_rows():
    o = ["2026-12-04 03:00", "2026-12-04 04:00"]
    rows = pd.concat(
        [
            _rows(o, "base", step=[o[1]]),
            _rows(o, "tpcap", level=lambda x: 0.9 if x == pd.Timestamp(o[1]) else 1.0, step=[o[1]]),
        ]
    )
    assert sc.binding_share(rows, "tpcap") == 1.0


# ── final-review fixes ────────────────────────────────────────────────────────


def test_until_window_keeps_next_day_for_last_day_jump():
    o0, o1 = pd.Timestamp("2026-12-03 03:00"), pd.Timestamp("2026-12-03 04:00")
    rows = _rows([o0, o1], level=lambda o: 1.5 if o == o1 else 1.0, step=[o1])
    jump_rows, em_rows = sc.window_rows(rows, pd.Timestamp("2026-12-03"), pd.Timestamp("2026-12-03"))
    (p,) = sc.jump_pairs(jump_rows).to_dict("records")
    assert p["d_tomorrow"] == pytest.approx(12.0)  # 12-04 hours kept for the jump metric
    assert em_rows["ts"].max() < pd.Timestamp("2026-12-04")  # but not for the EM scoring


def test_d_tomorrow_on_common_hours_only():
    o0, o1 = pd.Timestamp("2026-12-03 23:00"), pd.Timestamp("2026-12-04 00:00")
    rows = _rows([o0, o1])  # identical level: no jump; prev lacks 12-05 23:00
    (p,) = sc.jump_pairs(rows).to_dict("records")
    assert p["d_tomorrow"] == pytest.approx(0.0)


def test_scorer_refuses_mixed_exp_code():
    rows = _rows(["2026-12-04 03:00", "2026-12-04 04:00"])
    rows["exp_code"] = ["a"] * 48 + ["b"] * 48
    with pytest.raises(ValueError, match="exp_code"):
        sc.check_exp_code(rows)
    rows["exp_code"] = "a"
    sc.check_exp_code(rows)
