"""backtest.em_score on hand-built shadow rows."""

import pandas as pd

from backtest import em_score as es
from tests.test_backtest_wf_score import HOURS, _actual, _em_rows

TEMP = pd.Series(5.0, index=pd.date_range("2026-01-01", periods=30, freq="D"))


def _shadow(*parts, parity="PASS", code="c1"):
    rows = pd.concat(parts, ignore_index=True)
    rows["parity"], rows["code"] = parity, code
    return rows


def test_merge_rows_keeps_the_first_folder_on_duplicates():
    live = _shadow(_em_rows("base", 0.0, 0.2))
    combo = _shadow(_em_rows("base", 9.0, 9.0), _em_rows("dnb", 0.0, 0.05))
    merged = es.merge_rows([live, combo, pd.DataFrame()])
    assert (merged.loc[merged["arm"] == "base", "p50"] < 5).all()
    assert set(merged["arm"]) == {"base", "dnb"}


def test_em_score_rows_ranks_verdicts_and_drops_parity_failures():
    rows = _shadow(
        _em_rows("base", 0.0, 0.2), _em_rows("s1", 0.0, 0.19), _em_rows("dnb", 0.0, 0.05), _em_rows("sc", -0.3, 0.2)
    )
    bad = rows["origin"] == rows["origin"].min()
    rows.loc[bad, "parity"] = "FAIL"
    res = es.em_score_rows(rows, _actual(), TEMP, HOURS[0])
    assert res["reason"] is None
    assert [v["arm"] for v in res["verdicts"]] == ["dnb", "sc"]
    assert res["verdicts"][0]["verdict"] == "PASS" and res["verdicts"][1]["verdict"] == "FAIL"
    assert res["origins"] == rows["origin"].nunique() - 1  # the parity-failed origin is left out
    assert "dnb" in es.report(res)


def test_em_score_rows_refuses_mixed_arm_code():
    rows = pd.concat([_shadow(_em_rows("base", 0.0, 0.2)), _shadow(_em_rows("dnb", 0.0, 0.05), code="c2")])
    assert "different arm code" in es.em_score_rows(rows, _actual(), TEMP, HOURS[0])["reason"]


def _three_arms(days, code="c1"):
    return _shadow(
        _em_rows("base", 0.0, 0.2, days=days),
        _em_rows("s1", 0.0, 0.19, days=days),
        _em_rows("dnb", 0.0, 0.05, days=days),
        code=code,
    )


def test_em_score_rows_ignores_arm_code_outside_the_window():
    old = _three_arms(range(5, 12), code="old")  # target days end on day 13
    new = _three_arms(range(14, 28), code="new")  # HOURS / _actual cover 30 days
    since = HOURS[0] + pd.Timedelta(days=14)
    res = es.em_score_rows(pd.concat([old, new], ignore_index=True), _actual(), TEMP, since)
    assert res["reason"] is None and res["codes"] == ["new"]


def test_em_score_rows_refuses_mixed_code_inside_the_window():
    old = _three_arms(range(5, 12), code="old")
    new = _three_arms(range(14, 28), code="new")
    since = HOURS[0] + pd.Timedelta(days=12)  # old's day-12/13 targets are in the window
    res = es.em_score_rows(pd.concat([old, new], ignore_index=True), _actual(), TEMP, since)
    assert "different arm code" in res["reason"]


def test_em_score_rows_origin_since_keeps_origins_from_the_cut_on():
    rows = _three_arms(range(5, 25))
    cut = pd.Timestamp(sorted(rows["origin"].unique())[3])
    res = es.em_score_rows(rows, _actual(), TEMP, HOURS[0], origin_since=cut)
    assert res["reason"] is None
    assert res["origins"] == rows.loc[rows["origin"] >= cut, "origin"].nunique()  # inclusive
    assert "origins since" in es.report(res)


def test_em_score_rows_origin_since_drops_old_code_origins():
    old = _three_arms(range(5, 12), code="old")
    new = _three_arms(range(12, 28), code="new")  # old targets overlap the window, old origins do not
    res = es.em_score_rows(
        pd.concat([old, new], ignore_index=True),
        _actual(),
        TEMP,
        HOURS[0] + pd.Timedelta(days=12),
        origin_since=new["origin"].min(),
    )
    assert res["reason"] is None and res["codes"] == ["new"]


def test_em_score_rows_origin_since_after_every_origin_gives_no_rows():
    rows = _three_arms(range(5, 25))
    late = rows["origin"].max() + pd.Timedelta(hours=1)
    assert es.em_score_rows(rows, _actual(), TEMP, HOURS[0], origin_since=late)["reason"] == "no rows"


def test_em_score_rows_window_before_any_target_day_is_not_an_input_error():
    # origin_known_fills maps this reason to HOLDOUT: EXTEND; "no rows" would be an input error there
    rows = _three_arms(range(5, 12))
    res = es.em_score_rows(rows, _actual(), TEMP, HOURS[0] + pd.Timedelta(days=20))
    assert res["reason"] == "no complete decision window"


def test_main_passes_origin_since(monkeypatch, tmp_path):
    seen = {}

    class _Frame:
        weather = pd.DataFrame({"timestamp": HOURS[:24], "temp_c": 5.0})

        def actuals(self):
            return _actual()

    import backtest.capture_frame as cf

    monkeypatch.setattr(cf.CaptureFrame, "from_capture", classmethod(lambda cls, p: _Frame()))
    monkeypatch.setattr(es.sh, "load_rows", lambda o: _three_arms(range(5, 25)))

    def _spy(rows, actuals, daily_temp, since, ref="base", noise="s1", arms=None, origin_since=None):
        seen["origin_since"] = origin_since
        return {"reason": "no rows"}

    monkeypatch.setattr(es, "em_score_rows", _spy)
    es.main([str(tmp_path), "--out", str(tmp_path), "--origin-since", "2026-12-10 20:06"])
    assert seen["origin_since"] == pd.Timestamp("2026-12-10 20:06")


def test_combo_stack_creates_each_patch_after_the_previous_is_active():
    import contextlib

    from backtest.experiments import combo_arms

    log, active = [], []

    def factory(name):
        def make():
            log.append((name, tuple(active)))  # what is active when this patch is created

            @contextlib.contextmanager
            def cm():
                active.append(name)
                yield
                active.remove(name)

            return cm()

        return make

    with combo_arms.stack(factory("recent"), factory("shape"))():
        assert active == ["recent", "shape"]
    assert log == [("recent", ()), ("shape", ("recent",))] and active == []
    stacked = {"dnb_shapecl", "dnb_clrecent", "shapecl_clrecent", "dnb_shapecl_clrecent"}
    assert set(combo_arms.combo_arms()) == stacked | {"dnb_nogate", "prev", "prev_s1"}
