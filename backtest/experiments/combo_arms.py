"""Combinations of the cold-bias arms, replayed on the live shadow window into a separate output folder.

    PYTHONPATH=apps:. python -m backtest.experiments.combo_arms <captures_dir> --out <data>/backtest/shadow_combo

Why these combinations (2026-12-01):
- ``droptp_nb`` changes the LightGBM feature set (no thermal-pressure, no heating-buffer features); ``shapecl`` and
  ``clrecent`` change the regime clustering. The mechanisms are independent, so ``dnb_shapecl`` and ``dnb_clrecent``
  can stack. On the first four shadow windows droptp_nb lowered the night over-forecast and the regime arms the day.
- ``shapecl_clrecent`` stacks two fixes of the same leak (pre-insulation level in the centroids); expect overlap.
- ``dnb_shapecl_clrecent`` is all three.

Later arms:
- ``dnb_nogate`` (2026-12-29): droptp_nb without the temperature gate on ``regime_kwh``.
- ``prev`` / ``prev_s1``: the live settings before the ``dnb_nogate`` flip, written out, and the same with another seed.
  A captured training carries the live settings, so after the flip ``base`` is ``dnb_nogate``: compare it with ``prev``.

The arms are registered in ``shadow.ARMS`` at runtime, so the hashed arm code (``shadow.py``, ``walkforward.py``,
``regime_arms.py``) stays unchanged and the rows carry the same ``code`` as the live shadow rows: score them together
with ``python -m backtest.em_score --out <shadow> --out <shadow_combo>``.
"""

from __future__ import annotations

import argparse
import contextlib
from collections.abc import Callable, Iterator
from pathlib import Path

import pandas as pd

from backtest import regime_arms
from backtest import shadow as sh
from backtest.env import lgbm_seed
from backtest.walkforward import ARMS as WF_ARMS
from backtest.walkforward import WfArm

CLRECENT_SINCE = pd.Timestamp("2026-03-01")  # same pre-registered date as the clrecent arm
PREV = {"drop_features": (), "regime_temp_gate": True}


Patch = Callable[[], contextlib.AbstractContextManager]


def stack(*factories: Patch) -> Patch:
    """One patch that enters *factories* in order. Each factory is called after the previous patch is active, so a
    later clustering patch wraps the earlier one (``shape_only`` then normalises the frame that ``centroids_since``
    filters)."""

    @contextlib.contextmanager
    def patch() -> Iterator[None]:
        with contextlib.ExitStack() as es:
            for make in factories:
                es.enter_context(make())
            yield

    return patch


def combo_arms() -> dict[str, WfArm]:
    dnb = WF_ARMS["droptp_nb"].train_kwargs
    shape = regime_arms.shape_only
    recent = lambda: regime_arms.centroids_since(CLRECENT_SINCE)  # noqa: E731
    return {
        a.name: a
        for a in (
            WfArm("dnb_shapecl", train_kwargs=dnb, patch=shape),
            WfArm("dnb_clrecent", train_kwargs=dnb, patch=recent),
            WfArm("shapecl_clrecent", patch=stack(recent, shape)),
            WfArm("dnb_shapecl_clrecent", train_kwargs=dnb, patch=stack(recent, shape)),
            WfArm("dnb_nogate", train_kwargs={**dnb, "regime_temp_gate": False}),
            WfArm("prev", train_kwargs=PREV),
            WfArm("prev_s1", train_kwargs=PREV, patch=lambda: lgbm_seed(1)),
        )
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m backtest.experiments.combo_arms")
    ap.add_argument("captures_dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--since", default="2026-11-24", help="first origin; same as the live shadow window")
    ap.add_argument("--arms", nargs="+", default=None)
    args = ap.parse_args(argv)
    arms = combo_arms()
    sh.ARMS.update(arms)
    status = sh.run(
        args.captures_dir,
        args.out,
        args.arms or list(arms),
        now=pd.Timestamp.now(tz=sh.TZ),
        since=pd.Timestamp(args.since),
        log=print,
    )
    print({k: (len(v) if isinstance(v, list | dict) else v) for k, v in status.items()})
    print("errors:", status["errors"])
    return 1 if status["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
