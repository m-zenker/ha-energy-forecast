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
    assert set(combo_arms.combo_arms()) == {"dnb_shapecl", "dnb_clrecent", "shapecl_clrecent", "dnb_shapecl_clrecent"}


def test_load_folder_reads_shadow_and_walkforward_folders(tmp_path):
    rows = _em_rows("base", 0.0, 0.2, days=range(5, 7))
    (tmp_path / "shadow" / "rows").mkdir(parents=True)
    rows.to_pickle(tmp_path / "shadow" / "rows" / "a.pkl", compression=None)
    (tmp_path / "wf").mkdir()
    rows.to_pickle(tmp_path / "wf" / "wf_base_0105_0106.pkl")
    assert len(es.load_folder(tmp_path / "shadow")) == len(rows) == len(es.load_folder(tmp_path / "wf"))
    assert es.load_folder(tmp_path / "empty").empty
