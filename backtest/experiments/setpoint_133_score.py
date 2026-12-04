"""#133 scorer: morning-step jump metric (primary) and the EM decision rule as accuracy guard (frozen rule).

    PYTHONPATH=apps:. python -m backtest.experiments.setpoint_133_score <captures> --out <sp133 rows> \
        [--out <shadow out> ...] --since 2026-11-10 --until 2026-12-03 [--noise base|s1]

Plan ``docs/superpowers/plans/2026-12-04-133-morning-setpoint-replay.md`` (Global Constraints → decision rule).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from backtest import em_score as es
from backtest import shadow as sh

CANDIDATES = ("spprofile", "tpcap")
DIAGNOSTIC = ("noss",)
STEP_RATIO = 0.5
OTHER_RATIO = 1.1
TIE_KWH = 0.2
MIN_DAYS = 14
BINDING_MIN = 0.05


def _good(rows: pd.DataFrame) -> pd.DataFrame:
    if "parity" not in rows:
        return rows
    bad = rows.loc[rows["parity"] == "FAIL", "origin"].unique()
    return rows[~rows["origin"].isin(bad)]


def jump_pairs(rows: pd.DataFrame) -> pd.DataFrame:
    """Per (arm, origin o) with o − 1 h present for that arm: |Δ next-day total|, |Δ rest-of-day| on common hours."""
    rows = _good(rows)
    out = []
    for arm, r in rows.groupby("arm"):
        by_origin = {o: g.set_index("ts")["p50"] for o, g in r.groupby("origin")}
        step = r.groupby("origin")["sp_step"].first() if "sp_step" in r else pd.Series(dtype=bool)
        for o, cur in by_origin.items():
            prev = by_origin.get(o - pd.Timedelta(hours=1))
            if prev is None:
                continue
            day = o.normalize()
            tom = day + pd.Timedelta(days=1)

            def total(s, lo, hi):
                return float(s[(s.index >= lo) & (s.index < hi)].sum())

            nxt = tom + pd.Timedelta(days=1)
            both = cur.index.intersection(prev.index)  # a 00:00 origin's predecessor ends one hour earlier
            d_tom = abs(total(cur[both], tom, nxt) - total(prev[both], tom, nxt))
            common = cur.index[(cur.index >= o) & (cur.index < tom)].intersection(prev.index)
            d_rest = abs(float(cur[common].sum() - prev[common].sum()))
            out.append(
                dict(
                    arm=arm,
                    origin=o,
                    d_tomorrow=d_tom,
                    d_rest=d_rest,
                    J=d_tom + d_rest,
                    sp_step=bool(step.get(o, False)),
                )
            )
    return pd.DataFrame(out)


def window_rows(rows: pd.DataFrame, since: pd.Timestamp, until: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(rows for the jump metric: origins on since−1 d … until, all their hours; rows for the EM rule: ts ≤ until)."""
    day = rows["origin"].dt.normalize()
    jump_rows = rows[(day >= since - pd.Timedelta(days=1)) & (day <= until)]
    em_rows = rows[rows["ts"].dt.normalize() <= until]
    return jump_rows, em_rows


def check_exp_code(rows: pd.DataFrame) -> None:
    """Refuse rows written by different versions of the arm code (shadow rows carry no ``exp_code``)."""
    if "exp_code" in rows:
        codes = rows["exp_code"].dropna().unique()
        if len(codes) > 1:
            raise ValueError(f"rows come from different exp_code: {', '.join(map(str, codes))} — re-run the replay")


def jump_summary(pairs: pd.DataFrame) -> pd.DataFrame:
    """Per arm: mean J at step origins (``step_J``) and elsewhere (``other_J``), with counts."""
    g = pairs.groupby("arm")
    return pd.DataFrame(
        {
            "step_J": g.apply(lambda x: x.loc[x["sp_step"], "J"].mean(), include_groups=False),
            "other_J": g.apply(lambda x: x.loc[~x["sp_step"], "J"].mean(), include_groups=False),
            "n_step": g["sp_step"].sum().astype(int),
            "n_other": (~pairs["sp_step"]).groupby(pairs["arm"]).sum().astype(int),
        }
    )


def binding_share(rows: pd.DataFrame, arm: str = "tpcap", tol: float = 1e-9) -> float:
    """Share of step origins where *arm*'s forecast differs from base at any hour (the cap changed the output)."""
    rows = _good(rows)
    steps = rows.loc[rows["sp_step"] & (rows["arm"] == "base"), "origin"].unique()
    if not len(steps):
        return float("nan")
    b = rows[(rows["arm"] == "base") & rows["origin"].isin(steps)].set_index(["origin", "ts"])["p50"]
    a = rows[(rows["arm"] == arm) & rows["origin"].isin(steps)].set_index(["origin", "ts"])["p50"]
    diff = (a - b.reindex(a.index)).abs().groupby(level="origin").max()
    return float((diff > tol).mean())


def _accuracy_ok(v: dict) -> tuple[bool, str | None]:
    days = v.get("days") or {}
    if len(days) < 2 or min(days.values()) < MIN_DAYS:
        return False, f"days {days} < {MIN_DAYS}"
    failed = [k for k, ok in v["checks"].items() if not k.endswith(":better") and ok is not True]
    return (not failed), (f"accuracy: {', '.join(failed)}" if failed else None)


def decide(jump: pd.DataFrame, verdicts: Sequence[dict], binding: dict[str, float]) -> dict:
    """The frozen #133 rule: jump PASS and accuracy accept → eligible; lowest score, tie < 0.2 kWh → spprofile."""
    by_arm = {v["arm"]: v for v in verdicts}
    base = jump.loc["base"]
    reasons: dict[str, list[str]] = {}
    eligible = []
    for arm in [a for a in jump.index if a != "base"]:
        r = reasons.setdefault(arm, [])
        j = jump.loc[arm]
        if not j["step_J"] <= STEP_RATIO * base["step_J"]:
            r.append(f"step_J {j['step_J']:.2f} > {STEP_RATIO}·base {base['step_J']:.2f}")
        if not j["other_J"] <= OTHER_RATIO * base["other_J"]:
            r.append(f"other_J {j['other_J']:.2f} > {OTHER_RATIO}·base {base['other_J']:.2f}")
        if arm == "tpcap" and not binding.get("tpcap", 0.0) >= BINDING_MIN:
            r.append(f"not binding ({binding.get('tpcap', 0.0):.1%} of step origins)")
        v = by_arm.get(arm)
        if v is None:
            r.append("no EM verdict")
        else:
            ok, why = _accuracy_ok(v)
            if not ok:
                r.append(why)
        if arm in DIAGNOSTIC:
            r.append("diagnostic arm: never recommended without a separate owner click")
            continue
        if not r and arm in CANDIDATES:
            eligible.append(arm)
    recommended = None
    if eligible:
        ranked = sorted(eligible, key=lambda a: by_arm[a]["score"])
        recommended = ranked[0]
        if recommended != "spprofile" and "spprofile" in eligible:
            if by_arm["spprofile"]["score"] - by_arm[recommended]["score"] < TIE_KWH:
                recommended = "spprofile"
    return {"eligible": eligible, "recommended": recommended, "reasons": reasons}


def load(out: Path) -> pd.DataFrame:
    out = Path(out)
    if (out / "rows").is_dir():
        return sh.load_rows(out)
    files = sorted(out.glob("rows_*.pkl"))
    return pd.concat([pd.read_pickle(f) for f in files], ignore_index=True) if files else pd.DataFrame()


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m backtest.experiments.setpoint_133_score")
    ap.add_argument("captures", type=Path)
    ap.add_argument("--out", type=Path, action="append", required=True)
    ap.add_argument("--since", type=pd.Timestamp, required=True)
    ap.add_argument("--until", type=pd.Timestamp, required=True)
    ap.add_argument("--noise", default="base")
    a = ap.parse_args(argv)
    from backtest.capture_frame import CaptureFrame

    frame = CaptureFrame.from_capture(a.captures)
    weather = frame.weather
    daily_temp = weather["temp_c"].groupby(pd.to_datetime(weather["timestamp"]).dt.normalize()).mean()
    rows = es.merge_rows([load(o) for o in a.out])
    check_exp_code(rows)
    if "sp_step" in rows:
        rows["sp_step"] = rows["sp_step"].fillna(False).astype(bool)
    n_origins = rows["origin"].nunique()
    n_fail = rows.loc[rows.get("parity", pd.Series(dtype=str)) == "FAIL", "origin"].nunique() if "parity" in rows else 0
    jump_rows, rows = window_rows(rows, a.since, a.until)
    pairs = jump_pairs(jump_rows)
    jump = jump_summary(pairs)
    binding = {"tpcap": binding_share(rows, "tpcap")} if "tpcap" in set(rows["arm"]) else {}
    arms = [x for x in rows["arm"].unique() if x not in ("base", a.noise)]
    res = es.em_score_rows(rows, frame.actuals(), daily_temp, a.since, "base", a.noise, arms)
    print(f"origins {n_origins}, parity FAIL origins {n_fail}")
    print("\nJump metric (kWh, mean J = |Δ tomorrow| + |Δ rest of today| between consecutive hourly origins):")
    print(jump.round(3).to_string())
    for k, v in binding.items():
        print(f"\n{k} binding share at step origins: {v:.1%}")
    print(f"\nEM rule (noise = {a.noise}):")
    print(es.report(res))
    if res["reason"] is None:
        d = decide(jump, res["verdicts"], binding)
        print("\nDecision:", d["recommended"] or "none eligible", "| eligible:", d["eligible"] or "—")
        for arm, rs in d["reasons"].items():
            print(f"  {arm}: {'; '.join(rs) or 'ok'}")
    return 0 if res["reason"] is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
