"""#123 item 3: the on/off replay tool of ORIGIN_KNOWN_FILLS and its frozen holdout rule."""

import copy

import numpy as np
import pandas as pd
import pytest
from energy_forecast import model as model_mod

from backtest import capture_replay as cr
from backtest import shadow as sh
from backtest.capture_frame import CaptureFrame
from backtest.experiments import origin_known_fills as okf
from backtest.walkforward import ARMS, run_arm, single_thread_lgbm
from tests.test_backtest_capture_frame import _payload

DAY = pd.Timestamp("2026-03-02")


def test_fills_patches_and_restores():
    before = model_mod.ORIGIN_KNOWN_FILLS
    with okf.fills(False):
        assert model_mod.ORIGIN_KNOWN_FILLS is False
        with okf.fills(True):
            assert model_mod.ORIGIN_KNOWN_FILLS is True
    assert model_mod.ORIGIN_KNOWN_FILLS is before


def test_on_and_off_share_the_model_and_row_zero(tmp_path):
    frame, out = CaptureFrame(_payload()), {}
    for on in (True, False):
        (tmp_path / str(on)).mkdir()
        with single_thread_lgbm(1), okf.fills(on):
            out[on] = run_arm(ARMS["base"], frame, DAY, DAY, tmp_path / str(on))
    first = out[True]["lead"] == 0
    np.testing.assert_array_equal(out[True].loc[first, "p50"], out[False].loc[first, "p50"])
    assert not np.allclose(out[True].loc[~first, "p50"], out[False].loc[~first, "p50"])


def _write(folder, name, arm):
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"arm": [arm], "p50": [1.0]}).to_pickle(folder / name)


def test_load_relabels_arms(tmp_path):
    _write(tmp_path / "off", "wf_base_0101_0102.pkl", "base")
    _write(tmp_path / "off", "wf_s1_0101_0102.pkl", "s1")
    with pytest.raises(FileNotFoundError):
        okf.load(tmp_path)
    _write(tmp_path / "on", "wf_base_0101_0102.pkl", "base")
    assert set(okf.load(tmp_path)["arm"]) == {"base", "s1", "fills"}
    _write(tmp_path / "off", "wf_base_0101_0103.pkl", "base")
    with pytest.raises(ValueError, match="wf_base"):
        okf.load(tmp_path)


def _verdict(**checks):
    contexts, metrics = ("today@06", "tomorrow@18"), ("day_abs", "night_abs", "mae3")
    base = {f"{c}:{m}:{k}": True for c in contexts for m in metrics for k in ("noninf", "better")}
    base |= {f"{c}:p90": True for c in contexts} | {"cold_gate": True, "swing": True}
    diffs = {f"{c}:{m}": {"diff": -0.5} for c in contexts for m in metrics}
    return {
        "arm": "fills",
        "days": dict.fromkeys(contexts, 14),
        "score": 7.0,
        "metrics": copy.deepcopy(diffs),
        "checks": base | {k.replace("__", ":").replace("_at_", "@"): v for k, v in checks.items()},
    }


def _outcome(verdict, score_ref=9.0):
    outcome, reasons = okf.holdout_outcome(verdict, score_ref)
    return outcome, " ".join(reasons)


def test_holdout_keeps_when_only_the_day_window_misses():
    v = _verdict(**{"tomorrow_at_18__day_abs__noninf": False})
    v["metrics"]["tomorrow@18:day_abs"]["diff"] = 0.3
    outcome, why = _outcome(v)
    assert outcome == "KEEP" and "day window" in why and "raise" not in why
    v["metrics"]["tomorrow@18:day_abs"]["diff"] = 0.51
    outcome, why = _outcome(v)
    assert outcome == "KEEP" and "raise" in why


def test_holdout_keeps_without_any_better_metric():
    v = _verdict()
    v["checks"] |= {k: False for k in v["checks"] if k.endswith(":better")}
    assert _outcome(v) == ("KEEP", "")


@pytest.mark.parametrize(
    "failed",
    ["today_at_06__night_abs__noninf", "tomorrow_at_18__mae3__noninf", "today_at_06__p90", "cold_gate", "swing"],
)
def test_holdout_asks_for_rollback_on_night_3h_or_guardrail(failed):
    assert _outcome(_verdict(**{failed: False}))[0] == "ROLLBACK?"


def test_holdout_asks_for_rollback_when_the_score_is_not_lower():
    assert _outcome(_verdict(), score_ref=7.0)[0] == "ROLLBACK?"


def test_holdout_extends_on_missing_days_or_checks():
    short = _verdict(cold_gate=False)
    short["days"]["tomorrow@18"] = 13
    assert _outcome(short)[0] == "EXTEND"
    assert _outcome(_verdict(swing=None))[0] == "EXTEND"
    missing = _verdict()
    missing["days"] = {"today@06": 14}
    assert _outcome(missing)[0] == "EXTEND"


def test_replay_names_the_matching_fill(monkeypatch, tmp_path, capsys):
    ts = pd.date_range("2026-03-02 20:00", periods=48, freq="h")
    live = np.full(48, 1.0)

    class _Cap:
        @staticmethod
        def list_captures(root, kind):
            return [{"capture_id": "X", "last_trained": "t"}]

        @staticmethod
        def load_capture(root, kind, cid):
            return {"model_predictions": pd.DataFrame({"predicted_kwh": live}), "now_local": ts[0]}, {}

    def _forecast(model_dir, payload, init):
        return pd.DataFrame({"ts": ts, "p50": np.full(48, 1.0 if model_mod.ORIGIN_KNOWN_FILLS else 1.5)})

    monkeypatch.setattr(cr, "_capture_mod", lambda: _Cap)
    monkeypatch.setattr(cr, "reference_dir_for", lambda root, sc: tmp_path)
    monkeypatch.setattr(cr, "_model_init_for", lambda root, want: {})
    monkeypatch.setattr(sh, "_forecast", _forecast)
    assert okf.main(["replay", str(tmp_path), "--predict-id", "X"]) == 0
    text = capsys.readouterr().out
    assert "live = fills on" in text
    assert "today 4.00" in text and "tomorrow 24.00" in text and "tomorrow 36.00" in text
    cmd = ["replay", str(tmp_path), "--predict-id", "X", "--expect"]
    assert okf.main([*cmd, "on"]) == 0
    assert okf.main([*cmd, "off"]) == 1
    live[:] = 9.0
    assert okf.main(["replay", str(tmp_path), "--predict-id", "X"]) == 1


@pytest.mark.parametrize(("flag", "arms"), [("on", ["base"]), ("off", ["base", "s1"])])
def test_run_sets_the_flag_it_is_asked_for(monkeypatch, tmp_path, flag, arms):
    seen = {}

    def _main(argv):
        seen.update(on=model_mod.ORIGIN_KNOWN_FILLS, argv=argv)
        return 0

    monkeypatch.setattr(okf.wf, "main", _main)
    args = ["--start", "2026-03-01", "--end", "2026-03-02", "--out", str(tmp_path)]
    assert okf.main(["run", str(tmp_path), "--fills", flag, *args]) == 0
    assert seen["on"] is (flag == "on")
    assert seen["argv"][seen["argv"].index("--arms") + 1 :] == arms
    assert seen["argv"][seen["argv"].index("--out") + 1] == str(tmp_path / flag)


class _Frame:
    """Just what ``score`` reads of a capture frame."""

    weather = pd.DataFrame({"timestamp": pd.date_range(DAY, periods=48, freq="h"), "temp_c": 3.0})

    @staticmethod
    def actuals():
        return pd.Series(1.0, index=pd.date_range(DAY, periods=48, freq="h"))


def _score_setup(monkeypatch, res):
    monkeypatch.setattr(okf.CaptureFrame, "from_capture", lambda *a, **k: _Frame())
    monkeypatch.setattr(okf, "load", lambda out: pd.DataFrame({"day": [DAY]}))
    monkeypatch.setattr(okf.es, "em_score_rows", lambda *a, **k: res)
    monkeypatch.setattr(okf.es, "report", lambda r: "REPORT")
    monkeypatch.setattr(okf.ws, "attach_actuals", lambda rows, *a: rows)
    monkeypatch.setattr(okf.ws, "day_ahead", lambda rows: rows)
    table = pd.DataFrame(
        {"y": [31.0], "bias": [-6.0]}, index=pd.MultiIndex.from_tuples([("fills", DAY)], names=["arm", "day"])
    )
    monkeypatch.setattr(okf.ws, "day_table", lambda rows: table)


@pytest.mark.parametrize(("ref", "outcome"), [(1.8, "KEEP"), (1.7, "ROLLBACK?")])
def test_score_reference_is_day_plus_night_of_both_contexts(monkeypatch, tmp_path, capsys, ref, outcome):
    v = _verdict()  # score 7.0, so the four reference errors must add up to more than that
    for m in v["metrics"].values():
        m["ref"] = ref
    _score_setup(monkeypatch, {"reason": None, "verdicts": [v]})
    assert okf.main(["score", str(tmp_path), "--out", str(tmp_path), "--since", "2026-03-02"]) == 0
    text = capsys.readouterr().out
    assert f"HOLDOUT: {outcome}" in text and "-6.0" in text


def test_score_extends_without_a_complete_window(monkeypatch, tmp_path, capsys):
    _score_setup(monkeypatch, {"reason": "no complete decision window", "verdicts": []})
    assert okf.main(["score", str(tmp_path), "--out", str(tmp_path), "--since", "2026-03-02"]) == 0
    assert "HOLDOUT: EXTEND — no complete decision window" in capsys.readouterr().out
