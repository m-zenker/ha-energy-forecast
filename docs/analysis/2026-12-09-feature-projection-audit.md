# Feature projection audit — 2026-12-09

Question (owner, 2026-12-09): which features correlate with consumption in training but are poorly projected at
inference, and what does fixing them buy? Read-only analysis; nothing under `apps/` was changed. Live code:
dev 4219262 (v0.12.2-alpha-2). Scripts and result pickles: `data/backtest/feature_projection_2026_12_09/`
(gitignored, kept on disk).

## 1. Verdict

1. **Most of the current over-forecast is a serve-time fill problem, not a model problem.** Over 755 hourly
   forecasts × full target days (11-10..12-09), daily |error| is 4.44 kWh/day as served and 2.76 with every
   feature at its realized value; bias +3.28 vs −0.18 kWh/day (mean consumption 23.9 kWh/day).
2. **Three fills explain most of the gap, and all three can be fixed with values known at the origin:**
   - `rolling_std_24h` decays linearly to **exactly 0** from lead 24 h (flat fill of unknown hours); realized
     ≈ 0.73 at every lead. Alone worth −1.9 kWh/day of bias.
   - Short lags `lag_1h/2h/6h/12h` beyond the known horizon are same-hour means (sd 0.47 vs 0.80 realized,
     correlation 0.49).
   - Day-ahead sub-meter features (`…heating_lag_24h`, `…dhw_active_24h`) are **0** from lead 24 and
     `lag_24h_tgated` is a whole-year HOW median (0.29 vs 0.82 realized): the fill medians span the summer.
3. **Walk-forward confirmation (fresh daily retrains, real intervals, owner-approved EM rule):** the combined
   serve-side fix (`fullfix`) **PASSES**: EM score 9.11 → 7.17 kWh, daily |error| 4.64 → 2.61, cold-day bias
   +19.2 % → +1.8 % (inside the #118 gate), 3 h MAE −13.1 % (95 % CI −17.7..−2.7), next-day swing range
   5.52 → 4.00 kWh. The one-line `rolling_std_24h` fix alone also passes (score 8.23, bias +8.4 %).
4. **This contradicts #123's "expected effect inside the noise floor".** The 2026-11-13 audit measured item 3 on
   Oct data; in the cold season the model leans on `rolling_std_24h` (2.6 % gain) and the effect is large.
5. **Not fixable by projection, already tracked:** the thermal-pressure family (served-vs-realized correlation
   ≈ 0 at 6–47 h; with perfect values it would still only buy 0.3 kWh/day) → #120 / #133, step 9 on 12-10.
   `dhw_buffer_temp` is served as a constant 50 °C (a merge-on-exact-hour bug means even lead 0 misses the
   last reading); dropping it FAILS the EM rule, so it stays (see §5).

## 2. Method

- **Served:** every hourly predict capture 11-08..12-09 (803 used, 22 without a reference model), rebuilt with
  current code and fed to the model that served it (`backtest.audit_features.served_features` path).
- **Realized:** the feature matrix of a retrain at the newest capture (12-09 18:01Z), i.e. the same target hours
  as the model later trained on them. Paired by target hour: 37 176 rows, 721 target hours.
- **Counterfactual per feature:** replace one feature with its realized value and re-predict; Δ prediction and
  Δ |error| per lead bucket and per full target day.
- **Fix arms (replay):** serve-side substitutions that use only values known at the origin (§4).
- **Walk-forward:** `backtest.walkforward` on the 12-09 retrain capture, target days 11-10..12-08, daily 18:00
  retrains, 4 origins/day, arms `base`, `jit` (noise floor), and the fixes patched into serve only
  (`wf_run.py`, `wf_run2.py`). Scored with `wf_score` and `em_score.em_score_rows` (noise = `jit`).
- **Caveats:** 28–29 target days, all in the cold onset (26 cold days); same season the #133 investigation used,
  not a blind holdout. Walk-forward uses archive weather (1–2 % optimistic). The realized matrix is one retrain's
  view (late revisions included).

## 3. Per-feature projection quality

Sorted by how far the forecast moves when the realized value replaces the served one (lead 24–47 h; full table
`table.csv`, day totals `day_table.csv`). `corr` = served vs realized; `err_sd` = mean |served − realized| in
training SDs; Δday = mean |Δ| of a full-day total, kWh.

| feature | gain % | corr | err_sd | shift_sd | Δpred kWh/h | Δday | Δ day MAE | how it is served |
|---|---|---|---|---|---|---|---|---|
| `lag_1h` | 5.5 | 0.49 | 0.69 | −0.15 | 0.145 | 1.13 | −0.29 | same-hour 7-day mean |
| `rolling_std_24h` | 2.6 | 0.23 | 3.67 | −3.67 | 0.110 | 1.93 | **−1.11** | decays to 0 by lead 24 |
| `dhw_buffer_temp` | 3.2 | — | 0.83 | +0.36 | 0.105 | 1.85 | −0.11 | constant 50 °C |
| `regime_kwh` | 29.4 | 0.96 | 0.19 | −0.07 | 0.062 | 1.21 | +0.03 | fine |
| `lag_2h` | 3.9 | 0.49 | 0.69 | −0.15 | 0.057 | 0.47 | +0.03 | same-hour mean |
| `thermal_pressure_cop` | 8.6 | −0.01 | 0.89 | −0.13 | 0.051 | 0.95 | −0.32 | 48 h setpoint projection (#133) |
| `infiltration_pressure` | 1.3 | 0.03 | 0.78 | −0.10 | 0.047 | 0.84 | −0.20 | same projection |
| `dhw_pressure` | 1.8 | — | 0.19 | −0.19 | 0.033 | 0.57 | −0.04 | from the 50 °C constant |
| `…dhw_active_24h` | 0.5 | 0.01 | 1.52 | −1.52 | 0.032 | 0.51 | −0.30 | 0 from lead 24 |
| `…heating_lag_24h` | 0.7 | 0.03 | 0.96 | −0.96 | 0.026 | 0.16 | 0.00 | 0 from lead 24 (whole-year median) |
| `lag_24h_tgated` | 0.9 | 0.31 | 0.82 | −0.74 | 0.020 | 0.17 | +0.02 | whole-year HOW median 0.29 vs 0.82 |
| `heating_buffer_temp` | 1.1 | 0.72 | 0.57 | −0.13 | 0.022 | 0.41 | −0.02 | 24 h mean held flat (#109) |
| weather (`temp_*`, `heating_deg_*`) | — | 0.94–0.99 | ≤ 0.27 | ≤ 0.07 | ≤ 0.009 | ≤ 0.17 | ≈ 0 | SRG forecast; fine |
| `humidity`, `wind_kmh` | 1.1 | 0.63–0.84 | 0.43–0.80 | −0.5 / +0.24 | ≤ 0.008 | — | ≈ 0 | SRG vs archive offset (#123 item 5) |

Per lead (mean served / realized): `rolling_std_24h` 0.69/0.73 at lead 0, 0.25/0.72 at 18, **0.00**/0.73 from 24;
`…heating_lag_24h` 0.59/0.59 up to lead 23, **0.00**/0.60 from 24; `dhw_buffer_temp` 50.0/48.4 at every lead.

All features at realized values (ceiling, partly unknowable, e.g. `lag_1h` at 30 h):

| lead | MAE served | MAE realized | bias served | bias realized (kWh/h) |
|---|---|---|---|---|
| 1–5 h | 0.538 | 0.463 | +0.052 | −0.016 |
| 6–23 h | 0.573 | 0.484 | +0.098 | −0.019 |
| 24–47 h | 0.586 | 0.492 | +0.156 | −0.019 |

The served bias grows with lead exactly where the fills degenerate.

## 4. Fix arms

| arm | serve-side change (origin-known values only) |
|---|---|
| `std_persist` / `stdfix` | `rolling_std_24h` = the origin's trailing 24 h std for all 48 rows |
| `sub_yday` | from lead 24: `…heating_lag_24h`, `lag_24h_tgated` = the row 24 h earlier (an actual at t−48 h); `…dhw_active_24h` = origin value |
| `stdsub` | `stdfix` + `sub_yday` |
| `fullfix` | `stdsub` + `lag_1h/2h/6h/12h` filled recursively from the model's own point forecast |
| `dhw_mean` / `dhw_last` | `dhw_buffer_temp` 48.5 (training mean) / last reading held (replay only) |
| `dropdhw` | retrain without `dhw_buffer_temp`, `dhw_pressure` (walk-forward) |

### 4.1 Capture replay (served models, 755 forecast × day pairs, 29 days)

| arm | day MAE | day bias | Δ day MAE (95 % CI) | 3 h MAE | same-day spread sd |
|---|---|---|---|---|---|
| base | 4.44 | +3.28 | — | 0.965 | 2.79 |
| std_persist | 3.36 | +1.38 | −1.05 (−1.57..−0.57) | 0.902 | 2.34 |
| sub_yday | 4.25 | +2.97 | −0.18 (−0.32..−0.05) | 0.953 | 2.81 |
| dhw_mean | 3.63 | +1.47 | −0.79 (−1.28..−0.30) | 0.931 | 2.66 |
| dhw_last | 4.76 | +3.26 | +0.49 (−0.39..+1.49) | 1.027 | 3.45 |
| recursive_combo (= fullfix) | **2.99** | **+0.16** | −1.43 (−2.23..−0.69) | **0.858** | **1.86** |
| all realized (ceiling) | 2.76 | −0.18 | −1.64 | 0.798 | 0.78 |

EM contexts, full day: tomorrow@18 4.12 → 3.19 (ceiling 3.00); today@06 night window 0.90 → 0.84.

### 4.2 Walk-forward (fresh daily retrains; EM rule, noise arm `jit`)

| arm | EM verdict | score kWh | daily abs | cold-day bias | 3 h MAE vs base (CI) | hourly MAE | swing step / range | hourly P10–P90 cover |
|---|---|---|---|---|---|---|---|---|
| base | — | 9.11 | 4.64 | +19.2 % | — | 0.567 | 3.03 / 5.52 | 0.73 |
| jit | (noise) | — | 4.45 | +18.5 % | +1.2 % (−2.8..+6.9) | 0.575 | 3.15 / 5.79 | 0.72 |
| stdfix | PASS | 8.23 | 3.09 | +8.4 % | −11.7 % (−15.5..−4.8) | 0.553 | 2.81 / 5.01 | 0.68 |
| stdsub | PASS | 8.17 | 3.13 | +5.6 % | −10.0 % (−14.7..+0.8) | 0.559 | 2.86 / 5.18 | 0.67 |
| **fullfix** | **PASS** | **7.17** | **2.61** | **+1.8 %** | **−13.1 % (−17.7..−2.7)** | 0.555 | **2.09 / 4.00** | 0.68 |
| dropdhw | FAIL (today@06 day window) | 8.55 | 3.87 | +11.9 % | −3.3 % (−7.7..+4.8) | 0.568 | 2.62 / 4.63 | 0.73 |
| stdfix_dropdhw | FAIL (same) | 7.90 | 2.92 | +3.3 % | −9.9 % | 0.558 | 2.58 / 4.59 | 0.70 |

`fullfix` per EM window (day / night |error|, kWh): today@06 1.45 / 2.24 (base 1.34 / 3.88); tomorrow@18
1.74 / 1.74 (base 1.57 / 2.32). Better beyond noise: night windows and 3 h MAE in both contexts. Day windows are
0.1–0.2 kWh worse but non-inferior. Bias by lead is flat (≈ 0 at every lead, base +0.18 kWh/h at 24–47 h).

**Intervals:** hourly P10–P90 coverage drops 0.73 → 0.68. Base reached 0.73 only because it sits high; both
are under 0.80. Block P90 exceedance stays 0.05–0.07 (guard ≤ 0.15). #121 block/day calibration covers this.

## 5. Recommendations (in order)

> Recommendation 1 was narrowed on 2026-12-10: see the addendum in §7.

1. **Reprioritise #123 item 3 (imputation) from Low to High and implement it as the `fullfix` rule** — one serve
   rule, "only values known at the origin":
   - `rolling_std_24h` (and the rolling mean family): hold the origin's trailing window value; never extend the
     series with a flat fill.
   - Day-ahead sub-meter lags and `lag_24h_tgated` at lead ≥ 24: the actual 48 h before (row 24 earlier),
     `<sub>_active_24h` = origin value; whole-year medians only as the last fallback (they span the summer).
   - Short lags beyond the known horizon: recursive fill from the point forecast, lead by lead (48 one-row
     predictions; also feeds the quantile models).
   Serve-only, no retrain needed, takes effect at the first forecast after deploy; behind a default-on constant
   so rollback is one flag. **Forecast-changing → own `/pm evening` window**, not together with step 9 / #120,
   the #123 item 1 flip (HEF-3, ≥ 12-18) or #133 `noss`. If only one line ships first: `stdfix` alone passes.
2. **Sequencing vs step 9 (12-10):** fullfix removes most of the cold-day bias (+19 % → +2 %) that the #120 / #133
   arms are being judged against. Re-score `droptp*` / `noss` on top of `fullfix` before choosing between them;
   a verdict on the current base may not hold once the fills are fixed.
3. **Fix the `dhw_buffer_temp` serve merge** (exact-hour merge, so the last reading never reaches lead 0) and
   decide the fill on evidence: the training mean (48.5 °C) instead of 50 °C moved the replay by −0.8 kWh/day,
   holding the last reading made it worse, dropping the feature fails the EM rule. Low-medium; needs its own
   walk-forward arm (fill = training mean, and lead-0-only last reading).
4. **#111 (horizon-consistent training) stays parked.** fullfix gets within 0.2 kWh/day of the all-realized
   ceiling on tomorrow@18 (3.19 vs 3.00), so the remaining headroom from retraining on degraded features is small.
5. **Thermal-pressure family:** no projection fix is worth it (realized values would buy 0.3 kWh/day); keep the
   #120 / #133 track. The evening-setback swing (2026-12-09) is the same mechanism.

## 6. Reproduce

```bash
cd ha-energy-forecast   # env: /home/jovyan/my_envs/ha-energy-forecast-live
D=data/backtest/feature_projection_2026_12_09
PYTHONPATH=apps:. python $D/feat_proj.py data/captures OUT        # per-feature records (≈ 15 min)
python $D/feat_proj_report.py OUT                                   # §3 tables
PYTHONPATH=apps:. python $D/feat_proj_save.py data/captures OUT     # served/realized matrices
PYTHONPATH=apps:. python $D/fix_arms.py OUT && python $D/arms_report.py OUT/arms.pkl   # §4.1
PYTHONPATH=apps:. python $D/wf_run.py  <arm> data/captures WF 2026-11-10 2026-12-08    # base jit dropdhw stdfix stdfix_dropdhw
PYTHONPATH=apps:. python $D/wf_run2.py <arm> data/captures WF 2026-11-10 2026-12-08    # stdsub fullfix
```

## 7. Addendum 2026-12-10: the day-ahead hold is not worth it

Three more walk-forward arms on the same capture and days (`wf_run3.py`, `wf_run4.py`, scored with `score3.py`,
`da2.py`): `s1` (the EM rule's own seed-noise arm; §4.2 used `jit`), `fullfix_all` (the hold rule on every sub-meter)
and `fullfix_nohold` (held `rolling_std_24h` + recursive short lags only).

| arm | EM verdict (noise `s1`) | score | hourly MAE | 3 h MAE | daily abs | cold-day bias | swing range |
|---|---|---|---|---|---|---|---|
| base | — | 9.11 | 0.567 | 0.990 | 4.64 | +19.2 % | 5.52 |
| fullfix | PASS | 7.17 | 0.555 | 0.861 | 2.61 | +1.8 % | 4.00 |
| fullfix_all | PASS | 7.17 | 0.556 | 0.866 | 2.71 | +2.5 % | 4.03 |
| **fullfix_nohold** | **PASS** | **7.17** | **0.548** | **0.837** | **2.46** | +3.6 % | **3.89** |

- Copying the sub-meter lags and `lag_24h_tgated` from 24 rows earlier makes 3 h MAE 2.8 % worse (95 % CI
  +0.5..+6.5, worse on 19 of 28 days). The EM windows barely reach 24 h ahead, so the EM score does not show it.
- All PASS verdicts in §4.2 also hold with `s1` as the noise arm.
- **Recommendation 1 changes:** implement the held std and the recursive lags, leave out the sub-meter hold. The
  thermal and sub-meter medians stay as they are. Plan: `docs/superpowers/plans/2026-12-10-123-origin-known-fills.md`.
