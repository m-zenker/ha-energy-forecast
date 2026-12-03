"""#123 item 1: the walk-forward keeplag arm goes through the live KEEP_NAN_LAG_ROWS constant and matches the
simulated rule (backtest.experiments.hygiene_131_123.relaxed_dropna) it was decided on."""

import numpy as np
import pandas as pd

from backtest.capture_frame import CaptureFrame
from backtest.experiments.hygiene_131_123 import relaxed_dropna
from backtest.walkforward import ARMS, WfArm, run_arm, single_thread_lgbm
from tests.test_backtest_capture_frame import _payload

DAY = pd.Timestamp("2026-03-02")


def _frame_with_hole() -> CaptureFrame:
    payload = _payload()
    energy = payload["train_kwargs"]["energy_df"]
    hole = (energy["timestamp"] >= "2026-02-10 15:00") & (energy["timestamp"] < "2026-02-10 21:00")  # 6 h
    payload["train_kwargs"]["energy_df"] = energy[~hole].reset_index(drop=True)
    return CaptureFrame(payload)


def test_keeplag_arm_matches_simulated_rule(tmp_path):
    frame = _frame_with_hole()
    for d in ("live", "sim", "base"):
        (tmp_path / d).mkdir()
    with single_thread_lgbm(1):  # as walkforward.main: multi-threaded LightGBM is not bit-reproducible
        live = run_arm(ARMS["keeplag"], frame, DAY, DAY, tmp_path / "live")
        sim = run_arm(WfArm("keeplag", patch=lambda: relaxed_dropna("lag")), frame, DAY, DAY, tmp_path / "sim")
        base = run_arm(ARMS["base"], frame, DAY, DAY, tmp_path / "base")
    np.testing.assert_array_equal(live["p50"].to_numpy(), sim["p50"].to_numpy())
    assert not np.allclose(live["p50"].to_numpy(), base["p50"].to_numpy())


def test_keeplag_s1_arm_is_registered():
    assert {"keeplag", "s1", "keeplag_s1"} <= set(ARMS)
