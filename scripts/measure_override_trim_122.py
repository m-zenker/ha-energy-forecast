"""#122 measurement: live override correction vs override-hour-leg-only, on live predict captures.

Usage: <live-env python> -I scripts/measure_override_trim_122.py <data_dir> [<out.pkl>]
Unpickles the repo's own captures (they hold physics_model objects), so apps/ must be importable: the bootstrap
below adds it. The optional 2nd argument writes the scored rows as a pickle.
"""

import gzip
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "apps")]  # unpickling needs energy_forecast; works under `python -I`

SCRIPT_META = {
    "lifecycle": "score",
    "purpose": "#122 override-trim measurement on live predict captures",
    "reads": "<data_dir>/pred_history.json, <data_dir>/captures/predict/*.pkl.gz",
    "writes": "optional 2nd argument (pickle)",
    "creds": [],
    "live_writes": False,
}

data = Path(sys.argv[1])
raw = json.loads((data / "pred_history.json").read_text())
assert raw.get("actuals_basis") == "target", raw.get("actuals_basis")
act = pd.Series(raw["actuals"], dtype=float)
act.index = pd.DatetimeIndex(pd.to_datetime(list(raw["actuals"])))
act = act.sort_index()
print(f"actuals {act.index.min()} .. {act.index.max()} ({len(act)} h), basis target")

rows, caps = [], []
for p in sorted((data / "captures" / "predict").glob("*.pkl.gz")):
    try:
        d = pickle.load(gzip.open(p))
    except Exception as e:  # noqa: BLE001
        print("skip", p.name, e)
        continue
    pm = d.get("physics_model")
    mp, pp = d.get("model_predictions"), d.get("published_predictions")
    if pm is None or mp is None or pp is None:
        continue
    ts = pd.DatetimeIndex(pd.to_datetime(pp["timestamp"])).tz_localize(None)
    model = pd.Series(mp["predicted_kwh"].to_numpy(), index=ts)
    pub = pd.Series(pp["predicted_kwh"].to_numpy(), index=ts)
    first = ts[0]
    committed = pm._schedule.get("committed_override") or {}
    ov_hours, keys = [], []
    leg = committed.get("legionella")
    if leg:
        ov_hours.append(pd.Timestamp(f"{leg[0]} {int(leg[1]):02d}:00"))
        keys.append(f"L {leg[0]} {int(leg[1]):02d}")
    cb = committed.get("comfort_boost")
    if cb:
        ov_hours.append(pd.Timestamp(f"{cb[0]} {int(cb[1]):02d}:00"))
        keys.append(f"C {cb[0]} {int(cb[1]):02d}")
    pending = [(h, k) for h, k in zip(ov_hours, keys) if h >= first and h <= ts[-1]]
    delta = pub - model
    nonzero = int((delta.abs() > 1e-9).sum())
    caps.append(dict(cap=p.name[:16], first=first, pending=len(pending), nonzero=nonzero))
    if not pending:
        continue
    mask = pd.Series(False, index=ts)
    for h, _ in pending:
        mask[h] = True
    trim = np.maximum(0.0, model + delta.where(mask, 0.0))
    pos = np.maximum(0.0, model + delta.clip(lower=0.0))  # side variant: keep positive legs only
    episode = pending[0][1]
    lead = ((ts - pd.Timestamp(d["now_local"]).floor("1h")) / pd.Timedelta(hours=1)).astype(int)
    for i, t in enumerate(ts):
        rows.append(
            dict(
                cap=p.name[:16],
                episode=episode,
                ts=t,
                lead=lead[i],
                y=act.get(t, np.nan),
                live=pub.iloc[i],
                trim=trim.iloc[i],
                none=model.iloc[i],
                pos=pos.iloc[i],
                delta=delta.iloc[i],
                ovh=bool(mask.iloc[i]),
            )
        )

caps = pd.DataFrame(caps)
df = pd.DataFrame(rows)
print(
    f"captures {len(caps)}, with pending override {int((caps.pending > 0).sum())}, "
    f"with nonzero applied delta {int((caps.nonzero > 0).sum())}"
)
print("episodes (pending override keys):", df.episode.nunique() if len(df) else 0)
print(df.groupby("episode").cap.nunique().to_string() if len(df) else "")

ARMS = ["live", "trim", "none", "pos"]
# delta anatomy
if len(df):
    off = df[~df.ovh & (df.delta.abs() > 1e-9)]
    on = df[df.ovh]
    print(
        f"\nDelta anatomy: override-hour leg mean {on.delta.mean():+.3f} kWh (n={len(on)}); "
        f"off-hour legs n={len(off)}, positive {int((off.delta > 0).sum())} "
        f"(mean {off.delta[off.delta > 0].mean():+.3f}), "
        f"negative {int((off.delta < 0).sum())} (mean {off.delta[off.delta < 0].mean():+.3f})"
    )
    for a in ARMS:
        print(f"  exact-0.0 published hours, {a}: {int((df[a] == 0).sum())}")

s = df.dropna(subset=["y"]).copy()
print(f"\nscored rows (hours with actuals) {len(s)} over {s.cap.nunique()} captures, {s.episode.nunique()} episodes")


def block_table(s):
    s = s.assign(block=s.ts.dt.floor("3h"))
    g = s.groupby(["cap", "block"])
    b = g[["y"] + ARMS].sum()
    b = b[g.size() == 3]
    b["episode"] = g.episode.first()[g.size() == 3]
    return b


def daily_table(s):
    # day-ahead: target day = capture-day + 1, complete 24 h only
    s = s.assign(day=s.ts.dt.normalize(), cday=s.groupby("cap").ts.transform("min").dt.normalize())
    s = s[s.day == s.cday + pd.Timedelta(days=1)]
    g = s.groupby(["cap", "day"])
    d = g[["y"] + ARMS].sum()
    d = d[g.size() == 24]
    d["episode"] = g.episode.first()[g.size() == 24]
    return d


def report(name, t):
    if t.empty:
        print(f"{name}: no rows")
        return
    out = {a: (t[a] - t.y).abs().mean() for a in ARMS}
    bias = {a: (t[a] - t.y).mean() for a in ARMS}
    print(f"{name} (n={len(t)}): " + "  ".join(f"{a} MAE {out[a]:.3f} bias {bias[a]:+.3f}" for a in ARMS))


def boot(t, a, b, n=4000, seed=0):
    err = ((t[a] - t.y).abs() - (t[b] - t.y).abs()).groupby(t.episode).agg(["sum", "count"])
    rng = np.random.default_rng(seed)
    k = len(err)
    draws = rng.integers(0, k, size=(n, k))
    est = err["sum"].to_numpy()[draws].sum(1) / err["count"].to_numpy()[draws].sum(1)
    return err["sum"].sum() / err["count"].sum(), np.percentile(est, [2.5, 97.5])


report("hourly, all leads", s)
report("hourly, lead 24-47", s[(s.lead >= 24) & (s.lead <= 47)])
B = block_table(s)
report("3h blocks, all leads", B)
D = daily_table(s)
report("daily day-ahead", D)
for a in ["trim", "none", "pos"]:
    m, ci = boot(B, a, "live")
    print(f"3h-block MAE {a} - live: {m:+.4f} kWh, 95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}] (episode bootstrap)")
    m, ci = boot(s, a, "live")
    print(f"hourly  MAE {a} - live: {m:+.4f} kWh, 95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}]")
# only rows where the arms actually differ
diff = s[(s.live - s.trim).abs() > 1e-9]
report("hourly, rows where trim != live", diff)
s.to_pickle(Path(sys.argv[2]) if len(sys.argv) > 2 else "/dev/null")
