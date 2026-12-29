# Forecast Accuracy Roadmap

Current: **main v0.12.2** (2026-12-26) · **dev v0.13.0-alpha-2** (2026-12-29) · last full review 2026-12-24 · finished items and older status notes: [`docs/roadmap/completed.md`](docs/roadmap/completed.md) · versions: `CHANGELOG.md`

---

## Next Steps (as of 2026-12-28)

Start here. Everything below this section is detail; finished work is in [`docs/roadmap/completed.md`](docs/roadmap/completed.md).

**The situation in one paragraph.** On hourly MAE the forecast sits at its day-ahead noise floor (audit 2026-11-13), so changes are judged on 3 h blocks and daily bias. The open accuracy problem is the cold-day over-forecast: the cold-day gate failed on 2026-12-02 (+21.9 %, limit −12 … +6 %). The first fix, origin-known fills (#123 item 3), is live since 2026-12-10, passed its 14-day holdout on 2026-12-26 (KEEP) and the cold-day gate on 2026-12-28 (−7.0 %). In parallel, a full code review (2026-12-22) produced a stack of correctness fixes that ships in packages.

**v1.0 gate (owner 2026-12-23, replaces the gate review of 2027-01-20):** v1.0 = config schema, service signatures (`get_scenario`, `set_dhw_schedule`) and sensor names unchanged for 4 weeks after **v0.15.0** on `main`, so about May/June 2027. `recalibrate_physics` leaves the list because the local review removes it (plan 07).

| # | Step | When | Status |
|---|---|---|---|
| 9a | #123 item 3 holdout: KEEP, EXTEND or ROLLBACK (C-123-HEF-2) | done 2026-12-26 | **KEEP** (14 days: score 7.91 kWh, bias −4.4 %, better than fills off on all six measures); live since v0.12.2-alpha-3 (2026-12-10); no-harm check January to March 2026 PASS (bias −3.7 % vs −6.8 %) |
| 9 | Shadow arms re-scored on top of the fills with the **EM decision rule** (`backtest/README.md`): `droptp_nb` (#120, C-123-HEF-4), then `noss` (#133) and `hint` (#106) (C-2026-12-25-HEF-RESCORE), regime-fix arms (C-2026-12-25-HEF-REGIME). At most one PASS arm is planned, in its own window | right after 9a | on the old code every arm failed (2026-12-10: `droptp_nb` 7.76, `noss` 9.05, `hint` 9.68 kWh); **2026-12-26, 14 new days on the fills:** `droptp_nb` PASS (6.19; live captures 8.43), `noss` FAIL (9.57), `hint` FAIL (8.47); **final regime reading 2026-12-29, 14 of 14 days:** all five arms PASS, `dnb_nogate` 6.04 before `droptp_nb` 6.60. Owner 2026-12-29: plan `dnb_nogate` (`docs/superpowers/plans/2026-12-29-regime-temp-gate-flag.md`, approved); spring replay of 77 days: go; setting deployed v0.13.0-alpha-2 2026-12-29 (default: no change); the flip waits for look 1 (step 17), C-2026-12-29-HEF-GATE |
| 8 | Cold-day gate after the fills (C-123-HEF-3) | done 2026-12-28 | **PASS**, −7.0 % over 16 cold days (FAIL 2026-12-02: +21.9 %); the 2026-12-26 reading missed 7 cold days without weather data |
| 16 | **Local review, package 1** (plans 00, 01, 02, 05, 11, 15: settings and entities, units, outages and state files, safe storage) | live by 2026-12-30, after steps 9a and 9 are read | deployed v0.13.0-alpha-1 2026-12-26, dawn check passed 2026-12-27. Starts a new epoch of the two-tier test (step 17) |
| 20 | **Fixes for v0.13.0**, only for installs whose stored histories were converted to another unit: (a) convert `pred_history.json` too, or start it anew (today the accuracy sensors can be wrong for up to 30 days); (b) refuse a rollback to a model trained before the conversion (today it is refused only until the first new training, afterwards the old model can be restored). Then upgrade guide and a public pre-release for testers | start week of 2027-01-04, pre-release about 2027-01-10 | built 2026-12-27, not merged (merge question 2027-01-15). Own branch from `dev`; not deployed on the live install before look 1 (step 17) |
| 21 | **Thermal pressure sensor: bridge short thermostat dropouts.** Since v0.13.0-alpha-1 the sensor is `unknown` when no thermostat has a reading at the hourly update. Keep the last reading of each room for up to about 20 minutes (start value; dropouts of the Netatmo integration last about 11 minutes), then `unknown` as now. A room that is switched off stays left out. Display only, the forecast does not change | after look 1 (step 17), with the next app deploy | to do. Seen 2026-12-26: about half of the hourly updates of the last 10 days fell into such a dropout |
| 17 | Two-tier daily anchor, holdout B, look 1 (C-2026-12-15-HEF-2TB-1); look 2 only on CONTINUE | about 2027-01-14; look 2 about 2027-02-11 | pre-registered; no other app change between package 1 and look 1 |
| 12 | #121 block and daily bands: shadow verdict (C-121-HEF-1), then an owner decision on the flip | 2027-01-05 | shadow since v0.12.1-alpha-5 (2026-12-02), `INTERVAL_CALIBRATION_LIVE = False` |
| 18 | **Local review, later packages**, one forecast-changing package per window: 10 appliance profiles, 03 gaps, 04 weather alignment, then 07 hot-water correction, 14 heating season, 08 charging without a meter, 12 meters, 09 away | after look 1; plan 04 must be live before the clock change 2027-03-28 | built on stacked local branches; plans 13 and 06 not started |
| 19 | #126 cycle-energy re-run with the frozen rule | on or after 2027-01-08, at ≥ 4 post-fix legionella cycles | see #126 |
| 13 | Energy insights shadow period (`scripts/analyze_energy_signature.py`, stage 0 closed and stage-1 verdict 2026-12-02: 175/176 right, owner rules applied, 32.9 % of days). Weekly run by PM (policy A.9: `pull_ha_data.py`, then `--fetch-tail --fetch-ha-stats --digest 7`); owner checks the digest against reality | PM weekly / owner | from 2026-12-02, every weekly sweep until the app ships | none |
| 14 | Energy insights app MVP spec (`apps/energy_insights/`, one sensor, all verdict-approved families; vision `docs/superpowers/specs/2026-12-01-energy-insights-vision.md`). Later: heating need per degree-day and year-over-year comparisons, revisit in **autumn 2027** (they need a second winter) | after v0.13.0 is on `main` (owner 2026-12-23) | waits for step 13 and v0.13.0 |

**Public releases (plan approved 2026-12-23; each release is its own decision):**

| Version | Content | Target |
|---|---|---|
| v0.12.2 | the live code of v0.12.2-alpha-7 | **released 2026-12-26** |
| v0.13.0 | local review package 1, with an upgrade guide | about 2027-01-20..25 |
| v0.14.0 | plans 10, 03, 04 | before 2027-03-28 |
| v0.15.0 | the remaining packages | about April 2027 |
| v1.0.0 | 4 weeks after v0.15.0 without a config, service or sensor-name change | about May/June 2027 |

**Rules that apply to all of it.**
- Judge changes on 3 h-block MAE and daily bias; hourly MAE is secondary (Design Decisions).
- One forecast-changing step per deploy window.

**Parked:** #111 horizon-consistent model (2026-11-13; reopen only on a 3 h-block win on the capture frame), #131 battery-discharge cache repair (2026-12-03; no forecast benefit), #96 cooling mode (2026-11-09), #104 (built in the local review, plan 14), #105 `UA_eff` (closed 2026-11-16, continues offline only), HACS items #46/#16/#18. Details: `docs/roadmap/completed.md` or the backlog below.

---

## Current Status (as of 2026-12-29)

- **dev:** v0.13.0-alpha-2 (2026-12-29, deployed; setting `regime_temp_gate`, default on), awaiting the dawn check (C-2026-12-29-HEF-GATE). v0.13.0-alpha-1 (2026-12-26, local review package 1): dawn check passed 2026-12-27. Awaiting, for the lag-NaN warning of v0.12.2-alpha-7, C-2026-12-21-HEF-2 (first legionella candidate walk, about 2026-12-29 06:00).
- **main:** v0.12.2 (2026-12-26). Version history: `CHANGELOG.md`.
- **Accuracy:** cold-day gate FAIL 2026-12-02 (+21.9 %), PASS 2026-12-28 (−7.0 %, 16 cold days); fills live since 2026-12-10. On two high-load days in mid-December the day-ahead forecast was 7 to 10 kWh too low. The replay shows the fills raise the forecast on those days, so they are not the cause; the lead is the regime feature, which was served lower than it was trained (arms in step 9).
- **Waiting for an event:** #132 (weather-outage frame) has not met a real provider outage yet (C-132-HEF-1); the alert test of the shadow container is deferred by the owner.

---

## Design Decisions

| Topic | Decision |
|---|---|
| Primary goal | **Forecast accuracy** + visibility/dashboards |
| Primary accuracy metric | **3 h-block MAE and daily bias**; hourly MAE is secondary (2026-11-13; hourly MAE rewards under-forecasting, and `ha-energy-manager` consumes 3 h blocks) |
| Point forecast | **Median-like** (current log-space fit), decided 2026-11-13. Known cost: summed hourly values under-count energy by about 5–7 % (winter replay bias −2.4 kWh/day) |
| Arm decision rule | **EM decision rule** (2026-12-01): judge model changes on the windows ha-energy-manager acts on, day 09–18 h and night 18–09 h \|error\| plus 3 h MAE of the 06 h and 18 h runs, against base and the `s1` seed noise floor; daily bias and block P90 are guardrails. EM reads only 3 h blocks, and a correct daily total with opposite day/night errors misleads both its surplus and its drain decisions (`wf_score.em_verdict`) |
| Cold-day bias gate | Pooled cold-day bias within **−12 % to +6 % of mean daily consumption over ≥ 14 cold days**, on appliance-free actuals; fewer days = inconclusive (2026-11-13, replaces [−3, +1] kWh/day; #118) |
| Solar PV | Live since 2026-07-16 (SolarEdge) — target correction active (v0.8.0, live-path fix 2026-07-16); solar forecast feature out of scope |
| Home battery | Live since 2026-07-16; charge/discharge in target correction (direction verified). SoC as feature unblocked but deferred until residuals show SoC correlation (#40) |
| Tariff | Fixed flat rate — price optimisation **out of scope** |
| Load shifting | **Out of scope** — handled by a separate system |
| Audience | Personal-first; HACS nice-to-have, never at cost of accuracy |

> **Critical definition:** *Consumption* = `grid_import − grid_export + solar_production − battery_charge + battery_discharge`. Not net load, not grid-only import.

---

## Deployment Workflow

1. Feature branch → implement, tests pass (`python -m pytest tests/ -v`), code review
2. Merge into the release train (`train/next`), full suite there
3. Deploy the train to the local HA instance as `dev` with an alpha tag; check the log and the sensors
4. Stable on `dev` → merge to `main`, update CHANGELOG.md, tag, release

---

## Backlog

### #118 — Replace the Cold-Day Bias Gate

**Priority:** High. **Status:** decided 2026-11-13; `wf_score.cold_gate()` exists for walk-forward rows; the gate on live `pred_history.json` is implemented in `backtest/live_gate.py` (shipped alpha-41 2026-11-15, plan `docs/superpowers/plans/2026-11-14-audit-batch-3-relative-cold-day-gate.md`); first reading 2026-12-01: INCONCLUSIVE at 13 of 14 cold days, pooled cold-day bias +19.9 %; **formal reading 2026-12-02: FAIL, 14 cold days, +21.9 %** (see Next Steps step 8). The tool fetches the weather since the end of the cache (at most 92 days; since 2026-12-28). Cold day = daily mean ≤ 10 °C, as in the audit (owner, 2026-11-14); the old script's < 13.5 °C is dropped.

New gate: pooled cold-day bias within −12 % to +6 % of mean daily consumption, over at least 14 cold days, on appliance-free actuals (#117). Fewer days is INCONCLUSIVE. It replaces [−3, +1] kWh/day, which was shaped around an expected −2 kWh/day residual from fix C. Reasons: load roughly doubles from autumn to winter; a median-like forecast is expected to sit 5–7 % low; daily error is about 2 kWh, so a 7-day mean has a standard error near 0.75 kWh/day, and the retrain jitter alone moves daily |bias| by up to 13 %. Current code replayed: about +3 % on 16 cold days in 10-01..11-03; about +9 % on 7 cold days in 11-04..11-12 (inconclusive).

**Work:** update `scripts/check_cold_onset_gate.py` (local) and the sequencing below; the bias sensors from #114 should report the relative value.

### #120 — Drop the Thermal-Pressure Feature Family

**Priority:** Medium. **Status:** flag (`drop_feature_groups`, default off) and shadow tooling (`droptp` / `droptp_nb` arms, `wf_score.shadow_verdict`) shipped alpha-41 (2026-11-15), default off; shadow running since 2026-11-25: the `hef-shadow` container (`python -m backtest.shadow`) logs the frozen `droptp` / `droptp_nb` arms and the other arms every 6 h on live captures, parity PASS, training verified 2026-11-27 (`memory/project_shadow_runner.md`); reading 2026-12-26 on 14 new days: `droptp_nb` PASS (live score 8.43 kWh, walk-forward 6.19 kWh, C-123-HEF-4), no app change before look 1. Plan: `docs/superpowers/plans/2026-11-14-audit-batch-5-drop-feature-flag.md`. The shadow needs ≥ 14 capture days after 2026-11-25 (earliest 2026-12-10): `droptp` was already scored on 11-08..24 in the over-forecast diagnosis, so those days are no longer a blind holdout (owner, 2026-11-25).

`thermal_pressure`, `_max`, `_std`, `_cop`, `_net` and `infiltration_pressure`: the served values have about zero correlation with the values later trained on (−0.06 at 24–47 h, −0.03 at 1–5 h), and a 0.4 K projected room deficit moved one day's forecast by 6.4 kWh. Dropping them: hourly +0.2 % (CI −1.0..+1.3) and 3 h −0.4 % pooled over dev; holdout hourly −0.8 %, cold-day bias +0.95 against +1.76; spread of the next-day total across the previous day's four forecasts 1.25 → 0.57 kWh (Sep), 1.41 → 1.33 (Oct), 2.44 → 1.39 (holdout). Not testable on last winter (no climate data then).

**Plan:** `train()` flag, default off; shadow ≥ 14 days. Success: hourly and 3 h MAE non-inferior at 2 %, swing at least 25 % lower, cold-day bias not higher. **Superseded 2026-12-01 by the EM decision rule (Next Steps step 9):** hourly MAE is no longer a criterion, swing is a guardrail (≤ base), the flip needs a PASS on the day/night window metrics. Second arm: also drop `heating_buffer_temp` (served value correlates −0.68 with the trained one at day-ahead lead; the NB fallback from #109). If this ships, #108 is moot.

### #121 — Block and Daily Band Calibration (rescoped 2026-12-02)

**Priority:** Medium. **Status:** phase 1 deployed v0.12.1-alpha-5 2026-12-02 (shadow; `INTERVAL_CALIBRATION_LIVE = False`; live log `status=warming_up` 22:08Z), awaiting shadow verdict; plan `docs/superpowers/plans/2026-12-02-121-block-band-calibration.md`. Shadow verdict after ≥ 14 days with status `shadow` (due 2027-01-05, moved from 2026-12-28 by the #123 ship), PM check `C-121-HEF-1`. Week gate amended before any data: weeks with ≥ 4 scored days. Findings: `memory/project_121_interval_recalibration_2026_12_02.md`; scripts `data/backtest/interval_121_2026_12_02/`.

**Rescoped from "hourly calibration" to the block and daily bands.** The hourly quantile models are roughly right (recalibrating them gains about 2 % interval score). The real problem is aggregation: block and daily bands are sums of hourly P10 / P90, and quantiles do not add. On walk-forward rows (winter Jan–Mar, Oct, Nov) plus 9 shadow days that match live, 3 h blocks cover 92–97 % in the heating season (P10 undershot 0.5–1 %, P90 exceeded 2–6 %; target 10 % each), and daily bands cover 100 % at 26–42 kWh width. EM reads the block bands (SOC predictor kwh10/kwh90, appliance scheduler, EV planner, price-timing load P90), so too-wide bands make it hold back surplus.

**Method (simulated):** per 3 h block, conformal calibration on served day-ahead errors, normalised by the summed band: s_up = (y − p50) / (hi − p50), s_dn = (p50 − y) / (p50 − lo); bound = p50 ± Q0.9(s) · half-width. Trailing 28 days, samples from the `pred_history` mosaic (the stored first forecast at ≤ 25 h lead, ≈ 24–25 h; the sim used the first at ≥ 24 h), per-slot quantile shrunk 50/50 toward the pooled one. Day and rest-of-today bands combine calibrated block half-widths by root-sum-of-squares.

| 3 h blocks, all segments | shipped | calibrated |
|---|---|---|
| coverage / above P90 | 95 % / 3.7 % | 78 % / 8.9 % |
| width | 4.38 kWh | 2.73 kWh |
| pinball P10 / P90 | 0.207 / 0.270 | 0.165 / 0.211 |
| interval score | 4.77 | 3.76 (−21 %) |
| shadow days only, interval score | 5.54 | 4.22 (above P90 10.4 %) |

Day band (RSS of calibrated blocks): interval score 34.5 → 13.8, width 34 → 8 kWh, coverage 74 %. Rest of today: 17.1 → 8.3. Robust to shrink 0.3–0.7 and a 21 or 28-day window.

**Risks:** single-tail weekly rates swing 0–26 % with point bias (one week of 15 had P90 exceedance 18 %, above the EM guardrail of 15 %); needs ≥ 10 days of stored bands before it can calibrate (falls back to the summed bands until then). Also fixed in the plan: the published P50 carries the DHW override delta, P10 / P90 did not.

**Rollout:** phase 1 ships compute-only (shadow: calibrated bands in the predict capture, published bands unchanged except the override shift). Phase 2 flips a code constant after a pre-registered verdict on ≥ 14 days with status `shadow` (≈ deploy + 26 days, after a ~11-day warm-up) (`python -m backtest.interval_shadow`), in its own deploy window. No new config key or sensor, so the v1.0 clock is unaffected. Open owner choice before the flip: P90 level 0.90 or more conservative.

### #123 — Training-Data Hygiene

**Priority:** **High for item 3** (owner 2026-12-10), low for the rest. **Status:** item 3 deployed v0.12.2-alpha-3 2026-12-10 (plan `docs/superpowers/plans/2026-12-10-123-origin-known-fills.md`, owner-approved 2026-12-10), no-harm check January to March 2026 PASS (bias −3.7 % vs −6.8 %), 14-day holdout **KEEP** 2026-12-26 (C-123-HEF-2), item 3 closed. The 2026-11-13 estimate "inside the noise floor" was measured on October data and does not hold in the cold season.

**Measured 2026-12-09, item 3** (`docs/analysis/2026-12-09-feature-projection-audit.md`): filling unknown inputs only with values known at the forecast origin passes the EM rule on 11-10..12-08. Planned version (held `rolling_std_24h` + recursive short lags; the audit's sub-meter hold was dropped after an ablation, addendum §7): score 9.11 → 7.17 kWh, cold-day bias +19.2 → +3.6 %, 3 h MAE −15.4 % (95 % CI −19.9..−7.4), next-day swing range 5.52 → 3.89 kWh. Same cold onset as the #133 work, not a blind holdout. Hourly P10–P90 coverage drops 0.73 → 0.67.

**Measured 2026-12-02** (`docs/analysis/2026-12-02-131-123-hygiene-sims.md`): **item 1** keep-NaN-lag rows passes the EM rule on 10-08..12-01 (3 h MAE −5.3 %, cold-day bias +12.9 → +8.3 %, night windows better, day windows +0.07 kWh worse) — plan `docs/superpowers/plans/2026-12-02-123-keep-nan-lag-rows.md` (default-off constant; flip only on out-of-sample check C-2026-12-02-HEF-3 ≥ 2026-12-18) — **HEF-3 FAIL 2026-12-18**: keeplag non-inferiority fails (tomorrow@18 night_abs +0.443, ci_hi +0.815 > margin 0.200); `KEEP_NAN_LAG_ROWS` stays off. **Item 2 closed**: at the live retrain cadence (max gap 2.19 d) live's 3-day tail is bit-identical to a contiguous frame; stalled weekly retrains cost +0.006 kWh 3 h MAE, below the noise floor. **Item 1 status 2026-12-03:** plan approved by owner; constant `KEEP_NAN_LAG_ROWS` shipped **off** in v0.12.1-alpha-6 (2026-12-03, `feat/123-keep-nan-lag-rows`), walk-forward arm `keeplag` uses it. Flip = owner click after confirmation C-2026-12-02-HEF-3 PASS (allow-listed 2026-12-03), own `/pm evening` window, after any step-9 change. Retrain-cadence side finding closed 2026-12-03 (phase sweep: none robust).

1. **NaN-lag cascade:** `dropna` on lag columns (`model.py:731`) deletes 1 675 of 9 139 rows (23–27 % of each winter month) because one missing hour blanks up to nine later rows. LightGBM handles missing values; keep the rows.
2. **Weather look-backs:** temperature lags and rolling sums are row shifts over the frozen tail plus a 3-day live frame (`model.py:1109-1119`, `3250-3282`), so they land on the wrong day once the model is older than 3 days (0.3–0.5 kWh/day). Make them time-based or fetch a longer live tail.
3. **Imputation:** short lags are filled with same-hour means, `lag_24h` and the sub-meter lags with medians (heating `lag_24h` served 0.001 against 0.185 trained), and `rolling_std_24h` is served as exactly 0 from 24 h ahead. Use one rule: only values known at the origin (plan above).
4. **Dead features:** 13 have zero gain (`physics_kwh` (removed 2026-11-16, physics heating removal), `hours_ahead`, `heating_active`, `is_away`, `people_home`, the three holiday features, `likely_ev_hour`, `season`, `month_cos`, two sub-meter columns). `away_df` holds 10 days of zeros.
5. **Weather source:** SRG wind runs about 45 % above the archive wind used in training, and SRG sunshine at 0–40 % of it. Accuracy effect 1–2 %; record only.

### #126 — Legionella / High-Target DHW Cycle Energy (Auxiliary Heater)

**Priority:** Medium-low. **Status:** steps 1–2 done 2026-12-02, backtest code shipped v0.12.1-alpha-5 (2026-12-02); **no live change yet — re-run due on or after 2027-01-08** (≥ 4 more post-fix legionella cycles).

**Step 1 (measured 2026-12-02, `memory/project_126_cycle_energy_measurement_2026_12_02.md`):** legionella cycles add a median 4.4 kWh (n = 13; heater ≈ 2.9 kWh unmetered), comfort boosts to ≈ 55 °C 2.2 kWh with no heater; hef adds ≈ 1.0 kWh for both. Energy does not depend on the start temperature, so the split-at-a-heat-pump-ceiling model does not fit; no displacement of later reheats.

**Step 2 (simulated 2026-12-02, `python -m backtest.experiments.cycle_energy data --captures data/captures/predict`, plan `docs/superpowers/plans/2026-12-02-126-learned-cycle-energy-simulation.md`):** a per-kind correction learned walk-forward from tank-verified past commits (total = median window sum, shape = mean normalised profile over offsets 0..3, ≥ 3 cycles else physics) against the physics leg. Legionella: 3 h-block error −0.46 kWh [−0.73, −0.19] per commit (15 episodes; with EV hours kept −0.41 [−0.67, −0.16], 18), real model output in the capture era better on all 3 runs (11-09 1.89 → 0.91, 11-18 1.26 → 0.25, 11-27 1.50 → 1.16). The pre-registered rule still says **do not recommend**: sign test p = 0.073 / 0.151 (losses are the 6 of 18 capped runs that stopped at 49.5–56 °C, unknowable at commit time) and the hourly MAE bound +0.13 kWh > +0.05. Phantom break-even rate p* ≈ 0.46–0.49 (pre-fix rate ≈ 25 %, post-fix n = 1). Comfort boosts: no effect (−0.04 [−0.19, +0.13]) → keep physics. Re-run the same frozen rule once ≥ 4 more post-fix legionella cycles have run; ship only on PASS. Lever for the capped runs: EM knows forced vs opportunistic cycles (a hint in `set_dhw_schedule` changes its signature → after the v1.0 gate).

**Problem (general).** The DHW physics model treats every override as heat-pump work: the override hour bills `dhw_power_w / COP` and the tank jumps to the target. Many heat pumps cannot reach a legionella target (≈ 60 °C) on their own. They stop at a maximum flow/tank temperature and an auxiliary electric heater (COP 1) covers the rest, or the whole cycle when the tank already starts above the heat pump's limit. The heater is often unmetered. For those installs hef under-forecasts each cycle and puts the energy in one hour; installs whose heat pump reaches the target, or that have no auxiliary heater, must stay exactly as today.

**Evidence (this install, one example).** Heat pump stops at ≈ 57 °C flow / ≈ 54 °C tank; the electric heater has no sensor, so neither the DHW nor the heating counter sees it. Total-consumption excess over the cycle window: 11-09 ≈ 5.1 + 1.8 kWh (13–14 h, committed 12 h), 11-18 ≈ 2.8 + 2.7 kWh (09–10 h), i.e. ≈ 4–5 kWh over ≈ 2 h; `ha-energy-manager`'s independent whole-house-excess calibration gives 3.3–4.0 kWh. hef adds ≈ 1 kWh in one hour. The training replay (#124) has the same gap: ≈ 3 kWh per cycle stays in the target as unexplained load (≈ 0.4 kWh/day on a 9-day cadence). Measurement: `memory/project_122_override_trim_measurement_2026_11_23.md`.

**Investigation, before any design.**
1. Quantify on captures and history how far the override cycle energy and duration are off, for legionella and for comfort-boost targets near the heat pump's limit, using total-consumption excess (not sub-meters, which may miss the heater).
2. Decide the general model: e.g. split the cycle at an optional heat-pump DHW ceiling (heat pump at COP below it, auxiliary heater at COP 1 above it, heater power bounding the duration), or learn per-install cycle energy from past verified cycles (#124's tank check already identifies them). Prefer learned/derived values over new required config; any new key is optional with a default that reproduces today's behaviour.
3. Apply the same model to serving (override correction, see #122) and training (override replay), so the two stay consistent.

**Constraints.** Forecast-changing → own deploy window. A new optional `physics:` key extends the config schema: check against the v1.0 gate (schema unchanged for 4 weeks after v0.15.0) before shipping. Measure on captures first, like #122.

### #132 — Weather-Provider Outage: Reuse the Last Good Forecast Frame

**Source:** 2026-12-02 network outage. Predict capture `20261202T210124052155Z`: SRG and Open-Meteo both failed and the frame had 0 rows, so the model ran on training-median weather and computed less than a third of the total forecast an hour earlier for tomorrow. **Fix implemented 2026-12-03** on `fix/weather-outage-cached-frame` (plan `docs/superpowers/plans/2026-12-03-empty-weather-hold.md`, reviewed): the last good frame is reused for up to 24 h while it covers tomorrow. Otherwise the median path runs as before, kept out of the accuracy history. Rides the train; post-deploy check is trigger-gated on the next real outage.

**Status:** shipped v0.12.1-alpha-6 2026-12-03 (restart 21:46Z), awaiting the first live provider outage (check C-132-HEF-1).

---

### #133 — Morning Setpoint Step Inflates the Whole 48 h Forecast (added 2026-12-04)

**Priority:** High (it feeds EM's dawn plan every day). **Status:** R1 replay 2026-12-04 (`docs/analysis/2026-12-04-133-setpoint-replay.md`): **no candidate eligible** — A `spprofile` halves the jump but fails the cold-day gate, B `tpcap` does not remove it; the diagnostic `noss` (deficit fades to 0) passes the EM rule (score 7.83 vs base 9.94 kWh, cold bias +18.2 → +10.9 %) and halves the jump. **2026-12-10 final reading on the old code (14/14 days): `noss` FAIL** (9.05 kWh, fails today@06 daytime). Re-score on 14 new days on the #123 fills, 2026-12-26: `noss` FAIL (9.57 kWh, bias −15.3 %). **Closed without shipping (owner 2026-12-26)**; `droptp_nb` (#120) removes these inputs.

**Source:** the PM digest of 2026-12-04 (alpha-6 dawn check) and the owner-requested investigation (`memory/project_forecast_jumps_snapshot_broadcast.md`, section "2026-12-04 recurrence"). Every morning the Netatmo schedule raises the setpoints at 03:00 local: wohnzimmer 19 → 21, esszimmer and badezimmer 19 → 20. The first update after that (03:01Z) adds +1.0..+8.7 kWh to `today` and +1.4..+7.7 to `tomorrow` (11-27..12-04). The jump reverses only when the setpoint drops back; on days the comfort setpoint stays, it stays all day.

**Evidence:**
- Captures `20261204T020106Z` → `T030105Z` replay exactly. Only `climate_recent` matters (48 h total −20 % when swapped back), and the `thermal_pressure*` family carries it (−20 % when zeroed).
- `_project_indoor_temps` holds the comfort setpoint for all 48 h and fades the hour-0 deficit only to the 24 h steady deficit at that setpoint (wohnzimmer 1.0 K, esszimmer 0.5 K). So the #107 fade (alpha-28) removed the transient, but the night setback is ignored.
- `today` at 02:30Z vs 05:30Z against target actuals, 11-25..12-03: MAE 2.4 vs 3.7 kWh; the post-jump error is positive on all 9 days. This is likely a sizeable share of the step-8 cold-day over-forecast.

**Candidates (replay first, frozen rule in the plan):**
- (A) `spprofile`: project each room's on-hour setpoint from its 7-day hour-of-day profile, with the steady deficit per setpoint level.
- (B) `tpcap`: clip the thermal-pressure features at the served model's training-frame 0.99 quantile.
- Diagnostic only: `noss` (steady deficit 0).
- Primary metric: the step-origin jump (≤ 50 % of base, other hours ≤ +10 %). Accuracy guard: the step-9 EM decision rule (non-inferior + guardrails).

**Relation to #120 / step 9:** `droptp` / `droptp_nb` remove the whole family. #133 closed unshipped 2026-12-26. The R2 reading compared all four arms on the same yardstick. Any #133 fix is forecast-changing and needs its own window.

---

### #134 — Wire the Live Outdoor Temperature Into the Forecast (added 2026-12-12)

**Priority:** Low. **Status:** test running, verdict due 2027-01-11 (check C-2026-12-25-HEF-134). Built 2026-12-26 as an offline replay (`backtest/livetemp.py`, plan `docs/superpowers/plans/2026-12-26-134-livetemp-replay.md`) instead of the shadow arm planned on 2026-12-12: the arm needs no training, and the station's hourly history covers the stored captures. Judged on fresh days from 2026-12-13 by a rule fixed beforehand. Used window 2026-11-15..12-12 with the real station (information only): 3 h MAE over 0–5 h −2.7 %, −16.6 % where station and forecast differ by more than 2 °C. Ship only after v1.0 and the higher-value queue (`droptp_nb`, keep-NaN-lag flip).

**Source:** 2026-12-12 bias investigation. `_retrain` passes `outdoor_df=None` (since v1.0.0), so `outdoor_temp_live` / `temp_bias` are never trained. The bias-fade blend (`_build_prediction_temp_df`, `SENSOR_FULL_TRUST_HOURS` / `SENSOR_BLEND_HOURS`) therefore never runs: replaying capture `20261212T200105Z` with `live_temp` −5 / +5 / None changes the 48 h forecast by exactly 0.0. The configured sensor is also the wrong one. Kermi reads +3.2 °C warm against MeteoSwiss station KOP (`swissweather` integration), Netatmo outdoor +1.0 °C, and Open-Meteo training temperatures sit within 0.1 °C of KOP (`memory/reference_outdoor_temp_sources.md`).

**Value estimate (2026-12-12, 737 hourly captures 11-15..12-12, current model, no retrain):** the live value corrects the served Open-Meteo `temp_c` for the first 6 h (full trust 0–2 h, fade to 6 h). As the "sensor" it uses the Open-Meteo archive temperature (tracks KOP, MAE 0.5 °C). The temperature-forecast error at the origin averaged +0.3 °C (MAE 1.05; 11 % of origins off by > 2 °C).

| Arm | 3 h MAE, 0–5 h | Hourly MAE, 0–2 h | Day-ahead 3 h MAE | Day-ahead daily abs error |
|---|---|---|---|---|
| base | 0.816 | 0.535 | 0.860 | 2.93 |
| blend (live correction) | 0.803 (−1.6 %) | 0.528 (−1.4 %) | 0.859 | 2.94 |
| oracle (perfect 48 h temperatures) | 0.805 | 0.529 | 0.857 | 2.88 |

On the 84 origins with a > 2 °C temperature miss, the blend cuts the 0–5 h 3 h MAE from 0.916 to 0.841 (−8 %) and the 6 h bias from +0.73 to +0.49 kWh. Elsewhere it changes nothing (0.788 → 0.786).

**Reading:** temperature accuracy is not a bottleneck. Even perfect temperatures gain only about 1–2 %, and the day-ahead numbers do not move. The gain is limited to intraday forecasts on days with a large temperature miss, such as 2026-12-12, which matters for EM's same-day plan only.

**If picked up:** apply the correction to `temp_c` at serve time (no new features, no retrain). Use a calibrated live source (KOP via `swissweather`, or Kermi minus a learned offset), and either remove the dead `outdoor_temp_live` path or train it. Judge on the EM decision rule (step 9) with the intraday origins. It is forecast-changing, so it needs its own window. A new config key for the source would touch the v1.0 config schema, so not before v1.0.

### #83 — Add `predicted_day_total` Feature (Temperature Regression)

**Priority:** Low (lowered 2026-11-13).

**2026-11-13:** in the audit a degree-day daily-total model was worse than current code in winter (hourly +6 %) and blending it in gained nothing outside the noise floor. Retest on the capture frame (#119) before building.

**Context**: Empirical analysis (2026-04-22) shows non-EV daily totals vary almost threefold across seasons, strongly temperature-driven. After #82, clean regime clusters will capture shape. A separate `predicted_day_total` feature from a lightweight regression (`heating_deg_sum_24h`, `temp_ewma_24h`, `is_away`, `people_home` → daily total kWh) would give the main model an explicit scale signal independent of the regime shape.

**Note**: May not add much if the cleaned `regime_kwh` already encodes enough scale information. Evaluate after #82 is live and SHAP importance is re-checked.

**Effort:** ~3 h. **Impact:** MEDIUM.

---

### #15 — HVAC / Boiler State: Projected Flow Setpoint

**Priority:** escalate if sub-sensor bouncing persists after 2026-04-20; otherwise long-term.

**Signal:** Derive a `flow_setpoint` feature from the Kermi heating curve — this allows accurate 48-hour forward projection using forecast outdoor temps, rather than relying on stale sensor values.

**Projection formula (per future hour h):**
```
flow_setpoint(h) = np.interp(outdoor_temp[h], curve_x, curve_y)
                   + parallel_shift          # current HA entity value, projected flat
                   - 2  if 21 ≤ hour < 24
                       or  0 ≤ hour < 6     # night setback
                   → NaN if outdoor_temp[h] ≥ 20  # heating cutoff
```

**Heating curve breakpoints (from Kermi UI):**

| Outdoor °C | Flow °C |
|---|---|
| -20 | 55.5 |
| -15 | 52.5 |
| -10 | 49.5 |
| -5 | 46.0 |
| 0 | 43.0 |
| 5 | 39.5 |
| 10 | 35.5 |
| 15 | 31.0 |
| 20 | 25.0 |

**Config keys:**
```yaml
heating_curve_sensor: sensor.kermi_parallel_shift
heating_curve_points:
  - [-20, 55.5]
  - [ -5, 46.0]
  - [  5, 39.5]
  - [ 20, 25.0]
heating_cutoff_temp: 20
night_setback_delta: -2
night_setback_start: 21
night_setback_end: 6
```

**Effort:** ~3 h. **Impact:** HIGH for heat pump buildings.

---

### #10 — School Holiday Feature

Swiss Schulferien dates are canton-specific but stable year-to-year. During school holidays daytime consumption rises. Implement a static lookup table per canton via `apps.yaml`; add `is_school_holiday` to `_FEATURES_BASE`.

**Effort:** ~4 h. **Impact:** MEDIUM.

---

### #46 — Dashboard: Replace Personal Entity IDs

`dashboard/dashboard.yaml` and `dashboard/energy-today.yaml` contain user-specific entity IDs (`sensor.skoda_enyaq_*`, `sensor.kermi_*`, etc.) that will break on other installs. Required before HACS or wider sharing:

- Replace personal entity IDs with commented-out placeholders.
- Add `# EDIT: replace entity IDs below with your own` header comment in each file.

**Effort:** ~30 min. **Impact:** UX / sharing pre-requisite.

---

### #16 — HACS Support

Make the app installable via [HACS](https://hacs.xyz/) (AppDaemon category). No code changes needed — `apps/energy_forecast/` is already in the correct location.

Required:
- Add `hacs.json` at repo root.
- Add `info.md` (HACS install panel; must warn that `apps.yaml` setup is still manual).
- Add "Install via HACS" section to README.
- Set repo topics: `appdaemon`, `home-assistant`, `hacs`.

**Effort:** ~1 h. **Prerequisite:** #46 (entity ID cleanup).

---

### #18 — Custom Component Config Flow *(long-term)*

A full HA custom component with UI-driven setup wizard (entity picker, lat/lon auto-populated, optional fields). Writes `apps.yaml` and patches AppDaemon add-on dependencies via Supervisor API. Significant effort; only path to zero-manual-step install.

**Effort:** 8+ h. **Impact:** UX / install.

---

### #87 — Recent Consumption Trend Feature (`trend_deviation`)

**Priority:** Low (lowered 2026-11-13) — retest before building.

**2026-11-13:** the inputs are degenerate at day-ahead lead (`rolling_std_24h` is served as exactly 0, `rolling_mean_24h` as a constant fill), so this feature can only carry signal inside the first 24 h. The 2026-06-21 simulation predates that finding.

**Context:** Simulation (2026-06-21) on last-30-day holdout shows ~18% daily MAE improvement from adding `trend_deviation = rolling_mean_24h − rolling_mean_7d` to the feature set. The feature ranks 14th of 19 in importance — it adds signal the model cannot derive by itself from individual rolling stats because tree splits on pair-wise differences are expensive to find without an explicit feature. Confirmed by LightGBM simulation without weather features (weather-only simulation; absolute numbers not directly comparable to live model).

**Design:**
```python
# In _engineer_features(), after rolling stats are computed:
df["trend_deviation"] = df["rolling_mean_24h"] - df["rolling_mean_7d"]
df["trend_z_score"]   = df["trend_deviation"] / (df["rolling_std_24h"].clip(lower=0.05))
```
Both columns added to `_FEATURES_BASE`. At prediction time, `trend_deviation` and `trend_z_score` are derived from already-computed rolling stats, so no new data fetching is needed.

**Note:** Does not fix the thermal-transition cluster (Jun 4-12 type days) — those require shorter halflife or a temperature-similarity weighting scheme (see #88). Adds signal on ordinary days.

**Effort:** ~1 h (code + 2 tests). **Impact:** LOW-MEDIUM (+18% daily MAE in simulation; smaller real-world gain expected with weather features present).

---

### #96 — Cooling Mode / AC Support (Tropical/Hot-Climate Thermal Pressure)

**Priority:** Low — long-term, community-contribution candidate.

**Source:** [GitHub Discussion #20](https://github.com/m-zenker/ha-energy-forecast/discussions/20), opened 2026-08-17 by @gabrieldelboniz.

**Problem**: The physics thermal-pressure model (`setpoint − indoor_temp`) is heating-only. In cooling-dominated climates, thermal pressure goes negative once AC engages, which effectively disables the thermal signal exactly when cooling load is highest. Passive cooling is already modeled via `infiltration_pressure` (#57); active AC is not.

**Proposed additions (from the discussion)**:
- `cooling_system_active_entity` — config flag/entity marking active cooling mode
- Inverted thermal pressure while cooling: `indoor_temp − setpoint` (positive once above setpoint)
- Cooling-degree metrics, mirroring the existing heating-degree-hour features (`heating_deg_sum_24h/168h`, #50)
- Cooling-specific hysteresis config (`cooling_temp_on`/`cooling_temp_off`, paralleling existing heating hysteresis)

**Maintainer response (2026-08-18)**: acknowledged, added to roadmap; deprioritized behind scenario-API work (see #93), no timeline committed; open to community PRs.

**Note**: doesn't fit the current Design Decisions — this deployment and its calibration (τ, `UA_eff`, hysteresis defaults) are tuned for a heating-dominated Swiss climate. Should land as an opt-in mode behind a config flag so heating-mode behavior for existing users is provably unaffected, not a default-on branch in the shared thermal-pressure calculation.

**Effort:** unscoped — likely 1 day+ (new features, config, dual hysteresis paths, tests, docs). **Impact:** N/A for the primary personal deployment (heating-dominated); relevant mainly for community/HACS adoption in hot climates.

---

### #99 — Heating-Season Projection Follow-ups

Deferred from #98's final whole-branch review (plan `docs/superpowers/plans/2026-09-25-heating-season-projection.md`, local). None block correctness on the live system; most matter for other users.

1. **Closed 2026-12-24** — cold-weather bias is now judged by the #118 gate. History: **Bias recheck (~2026-10-03):** confirm the 5–15 °C forecast bias ≈ 0 and `mae_7d` < ~0.24 after a clean week. Confounders: any other deploy in the window. **Partial (2026-10-06):** `mae_7d` 0.196 (target met; 0.298 on 09-25); 10–15 °C bias +0.205 → +0.065–0.085 (n=77–80); 5–10 °C bin has n ≤ 3 post-deploy. Still open: no day since the deploy had a daily mean < 13.5 °C, so the cold-weather behaviour is untested. Rerun once one occurs, and look at the 5–10 °C bin and 01–09 h bias. The residual +0.07 at 10–15 °C with heating off points at something besides `heating_active` (physics `heating_buffer_temp`, lag features, solar correction).
2. **Zero-width threshold band:** the learner's grid allows `on == off`, and ties resolve to the lowest/narrowest pair (the switch label learned 10.5/11.0 in the backtest). Add a minimum band width (e.g. 1 K) or break ties toward the widest band, so the projection can't flip daily around a single threshold.
3. **Fixed in the local review (plan 14, `feat/lr-heating-season`, not shipped).** **Stale config override:** `_retrain` persists the *resolved* thresholds, so a removed `heating_temp_on/off` override is reloaded at init until the next retrain. Persist `learned_thresholds` instead.
4. **Unavailable entity prior:** an `unknown`/`unavailable` switch falls back to prior 0; use the last recorded `heating_active` value (already fetched hourly).
5. **Skip learning when unused:** users with no sub-meter and no switch still learn, save and log default thresholds on every retrain.
6. **Test gaps:** no `_retrain` wiring test per label tier; no serve-gate test for a meter-only user without a switch; `test_thresholds_default_when_unset` reads the real `models/heating_thresholds.json` (conftest only redirects writes).
7. **Docs:** the CHANGELOG says the frost override is < 4 °C, but `docs/examples/heating_season_automation.yaml` uses 3 °C. The CHANGELOG also mentions the gitignored `scripts/backtest_heating_feature.py`.

**Effort:** 2–3 h total; items 2–4 are small TDD fixes in `heating_season.py` / `energy_forecast.py`.

---

### #100 — Source Cumulative-kWh History from HA Long-Term Statistics *(long-term)*

**Source:** GitHub Issue #24 (2026-09-27). A grid-import sensor updating every ~10 s produced ~120k recorder states; the 30-day `get_history` resync exceeded AppDaemon's hard 10 s HA REST timeout and silently returned nothing, which let partial-hour cache rows survive three retrains and collapse the forecast to ~0. The short-term fix (shipped in v0.11.15, GitHub reply posted 2026-10-06; plan `docs/superpowers/plans/2026-09-28-partial-bucket-cache-poisoning.md`, local) never caches the open bucket and splits the fetch into 2-day chunks. The payload still grows with sensor update rate, though: about 8.6k states/day for such a sensor, when the app only needs 24 hourly values.

**Proposal:** for `total_increasing` kWh sensors (grid import, solar, export, battery, EV, sub-meters), read hourly `sum`/`state` from HA's recorder long-term statistics instead of raw states. The recorder already aggregates these hourly, so 30 days is ~720 rows regardless of update rate. Statistics are also kept indefinitely, while raw states are purged after `purge_keep_days` (default 10), so a fresh install could backfill far more than 30 days.

**Open questions:**
- AppDaemon 4.5 has no statistics API. It would need the `recorder/statistics_during_period` websocket command, either through the HA plugin's internal websocket or a separate client using the existing long-lived token. Spike this first.
- The hourly granularity rules out the 15-minute cache (`fetch_energy_history_15m`). Keep raw-state fetches there, or use 5-minute short-term statistics (kept only ~10 days).
- Sensors without `state_class` have no statistics, so the raw-state path must stay as a fallback.
- Statistics buckets are labelled by hour start in UTC. Verify they align with the naive-local `timestamp` convention and the DST handling in `_check_dst_duplicates`.

**Effort:** ~1 day after a ~2 h feasibility spike. **Impact:** removes the whole class of history-size/timeout failures for high-frequency meters and speeds up retrain fetches for all users.

---

### Deferred

| # | Item | Reason |
|---|------|--------|
| #22 | EV SoC / charging state feature | EV hours are subtracted from training target — SoC has no signal to learn. Revisit if EV load is re-included. |
| #40 | Home battery SoC as feature | Unblocked (battery live since 2026-07-16); revisit if residuals show SoC correlation. |
| #24 | Electricity spot price feature | Fixed flat tariff — out of scope. |

---

## Pending Summary

| # | Item | Impact | Effort | Priority |
|---|------|--------|--------|----------|
| 83 | `predicted_day_total` scale feature | medium | 3 h | low — degree-day total model was worse in winter in the 2026-11-13 audit; retest on #119 first |
| 87 | `trend_deviation` feature (recent vs baseline) | low-medium | 1 h | low — inputs degenerate at day-ahead lead; retest first |
| 15 | HVAC flow setpoint | high (heat pump) | 3 h | escalate if bouncing |
| 10 | School holidays | medium | 4 h | long-term |
| 46 | Dashboard entity ID cleanup | UX / sharing | 30 min | mostly done: the YAML uses `sensor.your_*` placeholders marked `← EDIT`; re-check before HACS |
| 16 | HACS support | distribution | 1 h | long-term |
| 18 | Config flow | UX / install | 8+ h | long-term |
| 22 | EV SoC | high (EV) | 4 h | deferred |
| 40 | Battery SoC | medium (battery) | 1 h | deferred |
| 24 | Spot price | n/a | — | out of scope |
| 96 | Cooling mode / AC support (tropical climates) | n/a for personal use; HACS-relevant | 1 day+ | long-term — community PR candidate, see Discussion #20 |
| 99 | Heating-season follow-ups (deferred review minors) | low-medium | 2–3 h | item 1 closed (superseded by the cold-day gate); item 3 fixed in the local review (plan 14, not shipped); rest opportunistic |
| 100 | Cumulative-kWh history from HA long-term statistics | robustness for high-frequency meters (community-reported) | ~1 day + 2 h spike | long-term — after the GitHub #24 short-term fix; spike websocket access first |
| 104 | Pooled valve-closed τ estimator | low (τ only matters in heating-off hours) | 1 day | built 2026-12-23 in the local review (plan 14), not shipped yet |
| 106 | `heating_intensity_7d` ML feature behind `heating_intensity_feature` flag | cold-day bias | 1 day | built (`feat/106-heating-intensity-default`); FAIL on the old code 2026-12-10 and on the #123 fills 2026-12-26 (8.47 kWh); **closed, not shipped** (owner 2026-12-26) |
| 108 | Extend the last climate state to the current hour while the entity is available (`fetch_recent_climate`) | train/serve consistency; 0 of 4372 stale room-hours had a deficit, so no measured effect | ~½ day | low; moot if #120 (drop thermal-pressure features) ships |
| 118 | Cold-day gate: −12 % to +6 % of daily consumption, ≥ 14 cold days | trustworthy gate | S | **high** — tool live; FAIL 2026-12-02; PASS 2026-12-28 after the fills (step 8) |
| 120 | Drop thermal-pressure features behind a flag | next-day swing −43 % on the holdout | S–M | medium — flag shipped off; `droptp_nb` PASS 2026-12-26 on 14 new days; planned as part of `dnb_nogate` (step 9, owner 2026-12-29), no app change before look 1 (step 17) |
| 121 | Block and daily band calibration | 3 h block interval score −21 %, width −38 %; daily width 34 → 8 kWh | S–M | medium — in shadow since 2026-12-02, verdict 2027-01-05 (step 12) |
| 123 | Training-data hygiene | item 3 (fills): EM score −21 %, cold-day bias +19.2 → +3.6 % | item 3 S–M, rest M | **item 3 live 2026-12-10**, KEEP 2026-12-26; item 1 FAIL 2026-12-18 (stays off); item 2 closed; items 4–5 low |
| 125 | NaN-robust indoor averaging (would switch the training override subtraction on for 34 overrides and move the target) | forecast-changing | S | follow-up of physics heating removal (2026-11-16); low, own ship window |
| 126 | Legionella / high-target DHW cycle energy with an auxiliary heater (hef models about 1 kWh in one hour; measured 4–5 kWh over about 2 h on one install) | override delta accuracy | S–M | medium-low — learned profile better, but the pre-registered rule was not met; re-run on or after 2027-01-08 (step 19) |
| 127 | Open-window down-weighting on/off backtest | verifies the 0.5x weight pays off | S | follow-up of physics heating removal (2026-11-16); low |
| 128 | DHW draw calibration (`Q_dhw_daily` 2.79 vs sub-meter about 0.83 kWh/day) | DHW tank model accuracy | S–M | low; closes when the local review removes the tank simulation (plan 07) |
| 129 | Move open-window detection into `model.py` and decouple `model.py` from `physics.py` | structure only | M | follow-up of physics heating removal (2026-11-16); low |
| 132 | Weather-provider outage: reuse the last good frame | robustness | — | live since v0.12.1-alpha-6; waits for the first real outage |
| 133 | Morning setpoint step inflates the 48 h forecast | dawn plan of `ha-energy-manager` | — | **closed, not shipped** (owner 2026-12-26): `noss` FAIL; `droptp_nb` (#120) removes these inputs |
| 134 | Wire the live outdoor temperature into the forecast | intraday 3 h blocks −1.6 % (−8 % on big temperature misses), day-ahead none | S | low — offline replay running, verdict 2027-01-11; ships after v1.0 |
