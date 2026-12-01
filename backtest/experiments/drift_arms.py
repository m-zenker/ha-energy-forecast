"""Generic drift arms (ROADMAP #106, later #131): shadow-window replay and the no-harm walk-forward.

    # shadow window (2026-11-24 on), scored with em_score next to the live arms
    PYTHONPATH=apps:. python -m backtest.experiments.drift_arms shadow <captures> --out <data>/backtest/shadow_drift
    # no-harm check on a period without a house change (walk-forward on a capture frame)
    PYTHONPATH=apps:. python -m backtest.experiments.drift_arms walkforward <captures> --start 2026-01-08 \
        --end 2026-03-31 --arms base jit hint --out <data>/backtest/wf_noharm

Arms:
- ``hint``: ``train(heating_intensity_feature=True)``. The trailing heating intensity (load above the warm-day base
  rate per heating degree-hour) lets the model follow a house change without install-specific dates.
- ``dnb_hint``: the same on top of ``droptp_nb`` (no thermal-pressure, no heating-buffer features).

The arms are registered at runtime, so the hashed arm code (``shadow.py``, ``walkforward.py``, ``regime_arms.py``)
stays unchanged and the live shadow window stays valid.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from backtest import shadow as sh
from backtest import walkforward as wf
from backtest.walkforward import WfArm


def drift_arms() -> dict[str, WfArm]:
    dnb = dict(wf.ARMS["droptp_nb"].train_kwargs)
    return {
        a.name: a
        for a in (
            WfArm("hint", train_kwargs={"heating_intensity_feature": True}),
            WfArm("dnb_hint", train_kwargs={**dnb, "heating_intensity_feature": True}),
        )
    }


def register() -> dict[str, WfArm]:
    arms = drift_arms()
    sh.ARMS.update(arms)
    wf.ARMS.update(arms)
    return arms


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m backtest.experiments.drift_arms")
    ap.add_argument("mode", choices=("shadow", "walkforward"))
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    args = ap.parse_args(argv)
    arms = register()
    if args.mode == "walkforward":
        return wf.main(args.rest)
    sp = argparse.ArgumentParser(prog="drift_arms shadow")
    sp.add_argument("captures_dir", type=Path)
    sp.add_argument("--out", type=Path, required=True)
    sp.add_argument("--since", default="2026-11-24", help="first origin; same as the live shadow window")
    sp.add_argument("--arms", nargs="+", default=list(arms))
    a = sp.parse_args(args.rest)
    status = sh.run(
        a.captures_dir, a.out, a.arms, now=pd.Timestamp.now(tz=sh.TZ), since=pd.Timestamp(a.since), log=print
    )
    print({k: (len(v) if isinstance(v, list | dict) else v) for k, v in status.items()})
    print("errors:", status["errors"])
    return 1 if status["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
