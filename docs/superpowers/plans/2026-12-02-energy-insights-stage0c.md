# Energy Insights Stage 0c — gap fixes, SPC families, base load (record of work)

**Spec:** `docs/superpowers/specs/2026-12-01-energy-insights-vision.md` · **Follows:** `2026-12-01-energy-insights-stage0b.md` · **Branch:** `feat/energy-signature-analysis` (scripts only, offline; owner-authorised autonomous run 2026-12-02, no merge).

## What changed

| Area | Change | Why |
|---|---|---|
| Calibration | Season transitions (heating season — window mean < 12 °C — starting or ending between reference and current window) get their own pool; same-season rows share one pool | 2026-11-01 "53 % more than usual" came from judging an onset against a summer track record |
| Calibration | No calibration when the row's dT lies outside the pool's dT range | Extrapolated "usual" changes (−39 %) turned a raw +7.6 % into "+75 % more" (2026-03-01) |
| Calibration | An extrapolated comparison (current weather outside the reference range) never becomes an insight | April 2026 "+134 %" week: cold reference weeks, mild current week, signature extrapolated to near zero |
| Records | 7-day-sum records ("highest heating week"); lifetime / 365-day scopes need a full year of data | Heating meter exists since 2026-03-18: every cold day of the first winter was a "lifetime" record |
| New: SPC | Individuals chart on daily residual vs a signature fitted on the 8 weeks before the monitored 8 days: 3σ outlier, 2 of 3 beyond 2σ, 8-day shift, 6-day trend; ≥ 5 % effect; extrapolated days skipped | Six-sigma style process monitoring: catches single unusual days and sustained shifts the window comparisons miss |
| SPC | σ = max(moving-range σ, residual SD); shift needs run mean > 3σ/√n_eff, n_eff = n(1−ρ)/(1+ρ) | Night base load has lag-1 autocorrelation 0.65 — classic run rules fired on slow wander (85 → 28 signals) |
| New: base load | `base_w` = mean W over 01–05 h of gross − heating − DHW (appliances already out of gross); NaN unless all hours and both dense meters present | Standby drift is a vision candidate and independent of weather |
| Queue | Week shelf life 2 → 1 day | Vision: no short-term insight more than 1 day late (walk showed 2) |

## Correction to the stage-0b result

Stage 0b reported calibrated heating-season bias +0.08 (week) / −0.11 (month). Reproducible, but it was a mix: onset rows (strongly negative) and within-season rows (positive). With onset rows isolated, the within-season calibrated correlation is +0.39 (week) / +0.34 (month, after the dT-range guard; +0.57 before it). With one winter of history, calibration cannot fully remove the within-season weather dependence; the guards now make it decline instead of guess.

## Result (walk, real `data/` to 2026-11-29)

- Calibrated comparison insights on 6.2 % of days (was 28.9 %): week 4.8 %, month 1.5 %, year 0 % (calibrated rows 35 %).
- Queue over 398 days: 95 found, 55 shown → **13.8 % of days** (vision ≥ 90 %). Records 32, week 8, SPC 13, month 2 shown; max delay 1 day for every kind.
- SPC signals: base load 28, heating 4, total 1, rest 1.
- Today (2026-11-29): highest heating week and highest "rest" week so far this year.

## Rulings

- DST autumn day (25 h) arrives as 24 rows because `drop_dst_duplicates` drops the repeated hour; the day is ~4 % low once a year. Accepted — it cannot create a false high record, and a false low record would need an otherwise near-record day.
- Appliance add-back after `clip(0)`: 12 of 9 566 hours are clipped to 0 → negligible; accepted.
- `HEATING_TEMP_C = 12 °C` as the season threshold (same as the bias check). Cost if wrong: onset rows slightly mis-pooled.
- Appliances are not SPC-monitored (event-driven, not a process).

## Open questions for the owner

1. **Night base load stepped from ~135–160 W (Apr–Jul) to ~240–250 W from August 2026.** Real standby change, or an artefact of the target correction (battery/solar at night)? If artefact, `base_w` needs the correction removed before it can ship.
2. Do the remaining insights (e.g. 2026-03-23/24 "27 % less energy than usual", the base-load 2-of-3 alerts in November) match what you know about the house?

## Why coverage is still far from 90 %

Insights come in runs and are correctly de-duplicated, and the long-horizon kinds (month, year) that are meant to fill quiet days cannot calibrate in year 1. Next levers, in order: second winter of data (heating calibration, YoY), heating sensitivity vs last winter (needs that winter), weather-adjusted records, longer-shelf "digest" insights only if they pass the same significance bar.

## Independent review (2026-12-02, fresh reviewer on 0b + 0c)

No look-ahead found; tests exercise the features they name. Fixed:
- Queued texts said "Yesterday" but may be shown a day late → every queued sentence now names its date ("On 2026-11-29 …", "7 days to 2026-11-29: …").
- Nested record scopes produced the same record twice (lifetime today, "so far this year" tomorrow) → only the widest scope with a record is reported.

Deferred minors:
- 365-day scope maturity uses the dropna'd slice: a missing day exactly 364 days back silently drops the scope (missed record, never a false one).
- SPC baseline moving range and lag-1 autocorrelation treat rows across data gaps as consecutive days.
- 2-of-3 rule has no dedicated test; its effect check uses the 3-day mean, which can veto a real signal and dilutes the printed value.
- Trend rule has no autocorrelation guard (2 trend signals in the walk).

## Stage 0d — owner feedback 2026-12-02

Owner: the August base-load step is the known battery system loss (ha-energy-manager `project_baseline_scorer`: inverter low-power loss ~0.12 kWh/h while discharging); January 2026 was unusually cold; July 2026 was the PV installation (possible artefact); late-August holiday confirmed. Keep trivial records at low priority; add plain week/month comparisons.

- `KNOWN_BREAKS` (2026-07-26, battery night discharge) for `BREAK_COLS` (total, rest, base load): no comparison window, SPC baseline, record scope or calendar comparison spans it; a cut record scope says "since 2026-07-26". Sub-metered heating/DHW/appliances are unaffected. YoY on the total is therefore off until 2027-07.
- Record priority: lifetime/365-day records of total/heating stay top (3.x); all others 0.5 — they fill quiet days and age out.
- Calendar comparisons (not weather-adjusted): last Mon–Sun week vs the week before (on Sundays) and last calendar month vs the month before, ≥ 85 % day coverage, priority 0.7/0.8.
- Walk: 164 found, 118 shown → **29.6 % of days**; base-load SPC signals 28 → 4.
- Jan 20 (52.9 vs 35.9 kWh) is not an extrapolation (smoothed HDD 14.8 within baseline 8–20); left as a real alert.
- Still open: April 2026 "+72 %" week (cold reference weeks, likely method artefact); July 2026 "less than usual" weeks (installation period — exclude if confirmed).

### Stage 0d follow-up — owner 2026-12-02

- July 2026 installation weeks stay in (owner: don't exclude).
- Night base load includes the heating circulation pump (not on the heating sub-meter, owner hint). Data agree: heating nights median 203 vs 132 W before the battery break, 259 vs 238 W after. SPC now predicts `base_w` from daily heating energy (`SPC_PREDICTOR`) instead of its mean: base-load signals 4 → 2 (the autumn alerts Oct 23, Nov 14/15, Nov 26 are explained). HDD as predictor was tried and rejected — the onset weeks made the linear fit overshoot (2 false "below" shifts in November, 5 signals). Remaining: 2026-05-15 (350 vs 206 W) and 2026-05-20 (297 vs 163 W). Walk: 162 found, 119 shown → 29.9 % of days.

## Stage 0e — owner selection 2026-12-02 (after brainstorm + market scan)

Owner picked: month to date, heating need per degree-day (#4), heat-pump COP (#5) and thermostats (#6) "if they work well", drift/change alerts; breakdown shares (HA energy dashboard has them) and PV/battery/EV (out of hef scope) dropped.

- **Month to date (built):** hef's `pred_history.json` holds only short-horizon hourly forecasts since 2026-11-01 — no reliable prediction to the month end — so the measured month so far is compared with the same days of the previous month ("November so far (1–25): 479 kWh, 73% more than 1–25 October (6.5 °C vs 12.0 °C)"). From day 7, not on the month's last day, ≥ 5 % change, previous month must have the day, ≥ 85 % coverage, no break; priority 0.6, cooldown 3 days. Walk: 364 found, 176 shown → **44.2 % of days** (was 29.9 %).
- **#4 heating need per degree-day (not built, not reliable in year 1):** kWh/HDD rises with cold because the heat-pump COP falls (slope Oct 1.30 → Nov 2.04; ratio 0.87 → 1.23), so month vs month reports the weather. A temperature-matched comparison has no overlap within one season (Oct vs Nov share 5 + 2 days in a common HDD band). Viable as same month vs last winter at matched temperatures from autumn 2027 (heating meter since 2026-03-18).
- **#5 COP (not built):** `kermi_cop_heating_live` has 964 hourly values, 2026-10-11 … 2026-11-17 only — no 8-week baseline; the series stops 2026-11-17 (check the sensor/pull).
- **#6 thermostats (not built):** setpoints are stable schedules with whole-house +2 °C days (Oct 31, Nov 1/8/13/14). House-mean daily setpoint moves only ±0.3 °C on those days; adding it to the heating model: R² 0.90 → 0.91, ~2.9 kWh/°C — explains ~0.8 of the 2.9 kWh Nov 13 excess. Too weak to explain alerts.
- **Appliance per-run drift (not built):** hourly 0.1 kWh quantisation and split runs — dishwasher eco 0.39 ± 0.21 kWh/run over 134 runs, washing machine cottons 0.39 ± 0.35 — drift below ~40 % undetectable. DHW drift stays covered by SPC.

## Stage 0f — heat-pump COP from HA statistics (owner 2026-12-02)

- The local `physics_cop_*.csv` ends 2026-11-17 because hef retired its COP cache (51467a7, v0.12.0) — not a sensor fault; the live COP sensor and all energy counters update normally (checked read-only on HA 2026-12-02).
- `--fetch-ha-stats` reads (read-only, websocket) HA hourly long-term statistics of `kermi_lifetime_heat` / `kermi_lifetime_electricity` into `data/kermi_hourly_stats.csv` (from 2026-03-24, no gaps; electricity = heating + DHW sub-meters within 0.01 kWh/day). Statistics are mapped by id — HA does not keep the requested order (caught in exploration).
- Daily heating COP = heat ÷ electricity over heating-only hours (heating ≥ 0.2 kWh, DHW ≤ 0.02 kWh; ≥ 6 h, ≥ 1.5 kWh): 60 days, median 4.77; COP ≈ 3.60 + 0.178·T, R² 0.86, residual SD 0.23, lag-1 0.32; spring and autumn on the same curve.
- SPC on `cop` against outdoor temperature, baseline = all earlier COP days (≥ 20), because heating-only days are sparse. History: 0 signals (no false alarms). Injected drops on the real data from 2026-11-16: sustained ≥ 5 % flagged within 1–2 days; single-day 10–20 % caught on 4–6 of 14 days (misses are the cold days outside the baseline temperature range, not judged by design).
- Value: a guardrail (efficiency loss, defrost trouble, settings change) — adds no insight in a year where the heat pump behaved; coverage unchanged at 44.2 %.
- #4 revisited with thermal heat: heat per HDD (heat − 3 × DHW electricity) Oct 5.06 vs Nov 5.55 (elec-based 0.94 vs 1.23) — far less confounded than electricity per HDD, still ±10 % between months; stays deferred.

### Data issue found on the way (live hef, not changed)

`battery_discharge.csv` (hef's correction cache on HA) misses 36.6 kWh in 98 hours 2026-07-27 … 2026-10-16 (hef 0 kWh where HA statistics show discharge, at the battery counter's reset hours 20–23 h / 06 h). The reset-aware fix 3fc9265 (alpha-25, deployed 2026-10-16) only applies to newly fetched hours; older cached rows were never recomputed. Effect: training target (and this analysis's total) ~0.45 kWh/day low on those days; night base load unaffected. Repair needs the cache rebuilt from HA hourly statistics (raw history only keeps 10 days) — a live-data change, left to the owner.

## Independent review of 0d–0f (2026-12-02)

No critical findings; breaks, month-to-date windows, no look-ahead, DST alignment of HA statistics vs sub-meter CSVs and the read-only `--fetch-ha-stats` path verified. Fixed:
- Trend text said "relative to the weather" for base load / COP → names the predictor (`test_render_spc_trend_names_the_predictor`).
- The repeated hour at the autumn clock change came as two rows from HA statistics → summed per local hour (`test_stats_frame_sums_the_repeated_dst_hour`).
- Diagnostic comparison table in `main` ignored `KNOWN_BREAKS` → passes them.

Deferred minor: 7-day records right after a break compare against rolling sums that still contain pre-break days (can hide a "lowest week since …", never create a false record).

## Stage 1 verdict (owner, 2026-12-02)

Owner marked all 176 replayed messages on the verdict artifact: **175 right, 1 wrong, 0 not interesting** — no family rejected. Notes and what changed:
- "Month so far … too frequent, max one per week" → cal_mtd cooldown 3 → 7 days, regardless of sign.
- "Temperature comparison unclear" (weather-adjusted week/4 weeks) and "include kWh" → "7 days to 2026-03-23: 123 kWh, 20% less energy than usual for this weather (about 153 kWh). Average 6.2 °C, vs 6.6 °C in the 4 weeks before."
- "Too many of the same record — wait some days if the trend moves towards another record" and "weekly record too frequent, one per week" → records are held 2 days (a newer record of the same kind replaces the held one, so a streak is shown once, as its latest) and cool down 7 days per kind. Records may now arrive up to 3 days late (vision: ≤ 1 day for short-term) — owner's call.
- The one "wrong" — 2026-11-08 "highest appliances energy day so far this year (4.1 kWh)", "wasn't there a higher one before?" — the value is real (dishwasher eco + power wash + eco + maintenance, 2.7 kWh, plus washer and dryer; next highest 2026 day 2.4 kWh), but appliance meters start 2026-03-08, so "so far this year" claimed Jan–Feb without data. Year-scope records now say "since <first data day>" when the data starts more than 7 days into the year.
- Walk: 364 found, 131 shown → **32.9 % of days** (was 44.2 %): month so far 62 → 34 shown, records 44 → 27. Lower coverage is the price of the owner's frequency limits; the interim target allows it.
