"""#126 step 1: measured DHW reheat-cycle energy vs what hef models.

Detects reheat events from the tank temperature, then measures excess consumption over
the event window against a same-hour baseline from neighbouring non-event days, split into
heat pump (Kermi DHW+heating sub-meters) and non-HP load (appliance/EV-free total minus HP).
The auxiliary heater (WEZ) has no meter, so it shows up in the non-HP excess.
Usage: python -I scripts/measure_dhw_cycle_energy_126.py <data_dir> [<out.csv>]  (re-run due on or after 2027-01-08)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_META = {
    "lifecycle": "score",
    "purpose": "#126 step 1: measured DHW reheat-cycle energy vs what hef models",
    "reads": "<data_dir> CSVs (energy history, sub-meters, tank temperature, kermi_hourly_stats)",
    "writes": "optional 2nd argument (CSV)",
    "creds": [],
    "live_writes": False,
    "cadence": "re-run on or after 2027-01-08 (ROADMAP #126)",
}

D = Path(sys.argv[1])
START = pd.Timestamp("2026-08-15")
C_TANK = 400 * 1.163 / 1000  # kWh/K


def hourly(name, col=None):
    df = pd.read_csv(D / name)
    s = pd.Series(
        pd.to_numeric(df.iloc[:, 1], errors="coerce").to_numpy(), index=pd.to_datetime(df.iloc[:, 0], format="mixed")
    )
    s = s[~s.index.duplicated()].sort_index()
    return s


gross = hourly("energy_history.csv")
idx = gross[START:].index
apps_ = sum(
    hourly(f).reindex(idx).fillna(0)
    for f in [
        "sub_spulmaschine_energy_consumption.csv",
        "sub_tumbler_energy_consumption.csv",
        "sub_waschmaschine_energy_consumption.csv",
    ]
)
ev = hourly("ev_se_one_ev_charger_192_168_1_128_total_energy.csv").reindex(idx).fillna(0)
hp_dhw = hourly("sub_em_kermi_bridge_kermi_electricity_dhw.csv").reindex(idx)
hp_heat = hourly("sub_em_kermi_bridge_kermi_electricity_heating.csv").reindex(idx)
hp = hp_dhw.fillna(0) + hp_heat.fillna(0)
ks = pd.read_csv(D / "kermi_hourly_stats.csv", parse_dates=["timestamp"], date_format="mixed").set_index("timestamp")
ks = ks[~ks.index.duplicated()]
kel = ks.elec_kwh.reindex(idx)
both = pd.concat([hp, kel], axis=1).dropna()
print(
    f"cross-check sub-meters vs kermi_hourly_stats.elec: corr {both.corr().iloc[0, 1]:.3f}, "
    f"sums {both.iloc[:, 0].sum():.0f} vs {both.iloc[:, 1].sum():.0f} kWh over {len(both)} h"
)

flows = {
    n: hourly(n + ".csv").reindex(idx).fillna(0)
    for n in ["grid_export", "solar_production", "battery_charge", "battery_discharge"]
}
cons = (
    gross[START:]
    - flows["grid_export"]
    + flows["solar_production"]
    - flows["battery_charge"]
    + flows["battery_discharge"]
)
print(f"consumption min {cons.min():.2f}, share < -0.05: {(cons < -0.05).mean():.3%}")
target = (cons - apps_ - ev).clip(lower=0)
nonhp = target - hp
ev_hours = ev > 0.05

tank = hourly("dhw_em_kermi_bridge_kermi_hot_water_temperature.csv")[START:].reindex(idx).interpolate(limit=3)

# --- detect reheat events: contiguous rise >= 2.5 K
d = tank.diff()
events = []
i = 1
vals, times = tank.to_numpy(), tank.index
while i < len(vals):
    if d.iloc[i] > 0.4:
        s = i - 1
        while i < len(vals) and d.iloc[i] > 0.1:
            i += 1
        e = i - 1
        rise = vals[e] - vals[s]
        if rise >= 2.5:
            events.append(dict(start=times[s], peak_t=times[e], t0=vals[s], t1=vals[e], hours=e - s))
    i += 1
ev_df = pd.DataFrame(events)
ev_days = set(ev_df.start.dt.normalize())


def kind(r):
    return "legionella" if r.t1 >= 57.5 else ("high" if r.t1 >= 54.5 else "normal")


ev_df["kind"] = ev_df.apply(kind, axis=1)

# baseline: same hour, +-10 days, days without a high/legionella event and no EV in that hour
high_days = set(ev_df[ev_df.kind != "normal"].start.dt.normalize())


def baseline(series, ts):
    cands = [ts + pd.Timedelta(days=k) for k in range(-10, 11) if k != 0]
    cands = [c for c in cands if c in series.index and c.normalize() not in high_days and not ev_hours.get(c, False)]
    v = series.reindex(cands).dropna()
    return v.median() if len(v) >= 5 else np.nan


rows = []
for r in ev_df.itertuples():
    # window: rise hours (start+1 .. peak) plus 1 h after the peak (heater/HP tail)
    win = pd.date_range(r.start + pd.Timedelta(hours=1), r.peak_t + pd.Timedelta(hours=1), freq="h")
    if any(ev_hours.get(t, False) for t in win):
        continue
    if hp_dhw.reindex(win).isna().all():
        continue
    exc = {}
    for name, s in [("total", target), ("hp", hp), ("nonhp", nonhp)]:
        exc[name] = float(sum(s.get(t, np.nan) - baseline(s, t) for t in win))
    rows.append(
        dict(
            kind=r.kind,
            start=r.start,
            h=r.hours,
            t0=round(r.t0, 1),
            t1=round(r.t1, 1),
            heat_kwh=round((r.t1 - r.t0) * C_TANK, 2),
            hp_dhw=round(float(hp_dhw.reindex(win).sum()), 2),
            **{k: round(v, 2) for k, v in exc.items()},
        )
    )

res = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(res[res.kind != "normal"].to_string(index=False))
print()
g = res.groupby("kind")[["t0", "t1", "h", "heat_kwh", "hp_dhw", "total", "hp", "nonhp"]]
print(g.median().round(2).to_string())
print(res.kind.value_counts().to_string())

# placebo: same windows shifted by 2 days (noise of the excess measure)
pl = []
for r in res.itertuples():
    for k in (-2, 2):
        win = pd.date_range(r.start + pd.Timedelta(days=k, hours=1), periods=r.h + 1, freq="h")
        if win[0].normalize() in high_days or any(ev_hours.get(t, False) for t in win):
            continue
        pl.append(sum(target.get(t, np.nan) - baseline(target, t) for t in win))
pl = pd.Series(pl).dropna()
print(
    f"\nplacebo total excess (shifted windows): median {pl.median():+.2f}, IQR "
    f"[{pl.quantile(0.25):+.2f}, {pl.quantile(0.75):+.2f}], n={len(pl)}"
)

# heater model check for legionella: HP lifts to ~54 at COP, heater (COP 1) does the rest
leg = res[res.kind == "legionella"].copy()
hp_lim = 54.0
leg["heater_model"] = ((leg.t1 - np.maximum(leg.t0, hp_lim)).clip(lower=0) * C_TANK).round(2)
leg["hp_model_cop3"] = ((np.minimum(leg.t1, hp_lim) - leg.t0).clip(lower=0) * C_TANK / 3).round(2)
leg["split_model"] = leg.heater_model + leg.hp_model_cop3
print("\nlegionella vs split model (HP to 54 °C at COP 3, heater COP 1 above):")
print(leg[["start", "t0", "t1", "h", "total", "nonhp", "heater_model", "split_model"]].to_string(index=False))
res.to_csv(Path(sys.argv[2]) if len(sys.argv) > 2 else "/dev/null", index=False)

# --- hourly profile of the excess around each event (offset 0 = last low tank reading)
print("\nper-hour excess (total) by offset from event start, median [n]:")
prof = {}
for r in ev_df.itertuples():
    for off in range(-2, 5):
        t = r.start + pd.Timedelta(hours=off)
        if ev_hours.get(t, False):
            continue
        prof.setdefault((r.kind, off), []).append(target.get(t, np.nan) - baseline(target, t))
P = pd.Series({k: np.nanmedian(v) for k, v in prof.items()}).unstack().round(2)
print(P.to_string())
leg_ev = ev_df[ev_df.kind == "legionella"]
print("\nlegionella per-event excess by offset:")
for r in leg_ev.itertuples():
    xs = [
        target.get(r.start + pd.Timedelta(hours=o), np.nan) - baseline(target, r.start + pd.Timedelta(hours=o))
        for o in range(-1, 5)
    ]
    print(r.start, r.t0, "->", r.t1, " ".join(f"{x:+.2f}" for x in xs))

# --- fit: total = a * heat_below_lim + b * heat_above_lim, for several limits
L = res[res.kind != "normal"].copy()
for lim in (52, 53, 54, 55):
    lo = ((np.minimum(L.t1, lim) - L.t0).clip(lower=0) * C_TANK).to_numpy()
    hi = ((L.t1 - np.maximum(L.t0, lim)).clip(lower=0) * C_TANK).to_numpy()
    X = np.c_[lo, hi]
    coef, *_ = np.linalg.lstsq(X, L.total.to_numpy(), rcond=None)
    pred = X @ coef
    print(
        f"lim {lim}: kWh_el per kWh_heat below {coef[0]:.2f} (COP {1 / coef[0]:.1f}), above {coef[1]:.2f} "
        f"(COP {1 / coef[1]:.2f}); MAE {np.mean(np.abs(pred - L.total)):.2f}"
    )

# --- displacement: excess after the cycle window (natural reheats pushed later?)
print("\nexcess after the cycle (offsets +3..+36 h), total and HP-DHW sub-meter vs baseline:")
out = []
for r in ev_df[ev_df.kind != "normal"].itertuples():
    hrs = [r.start + pd.Timedelta(hours=o) for o in range(3, 37)]
    if any(ev_hours.get(t, False) for t in hrs):
        continue
    tot = np.nansum([target.get(t, np.nan) - baseline(target, t) for t in hrs])
    dhw = np.nansum([hp_dhw.get(t, np.nan) - baseline(hp_dhw.fillna(0), t) for t in hrs])
    out.append(dict(kind=r.kind, start=r.start, after_total=tot, after_hp_dhw=dhw))
after = pd.DataFrame(out)
print(after.groupby("kind")[["after_total", "after_hp_dhw"]].agg(["median", "count"]).round(2).to_string())
