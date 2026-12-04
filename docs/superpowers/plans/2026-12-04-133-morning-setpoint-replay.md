# #133 Morning-Setpoint Thermal-Pressure Jump — Replay of Two Fixes — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Decide, on frozen rules and live captures, whether a predict-side fix removes the daily +2..+9 kWh jump caused by the morning room-setpoint step, without hurting the EM window accuracy. Candidate A projects each room's setpoint from its recent hour-of-day profile. Candidate B caps the thermal-pressure features at the served model's training range. This plan builds and runs the replay only; live code is not touched.

**Architecture:** One experiment module `backtest/experiments/setpoint_133.py` replays every hourly predict capture against the model that served it (`capture_replay.reference_dir_for`), as `base` (must reproduce live) and under each arm's predict-time patch. It writes shadow-format rows to its own folder, stamped with the shadow `code`/`app_code`, so they also merge with the live shadow rows for the step-9 reading. A scorer `backtest/experiments/setpoint_133_score.py` computes the jump metric (primary) and the existing EM decision rule (`wf_score.em_verdict`, accuracy guard). No arm retrains a model except B's one-off training-frame read, whose model is discarded.

**Tech Stack:** Python 3.13, pandas, numpy, LightGBM (live env), pytest; `backtest.capture_replay`, `backtest.shadow` row format, `backtest.wf_score`.

**Spec:** the investigation in `memory/project_forecast_jumps_snapshot_broadcast.md`, section "2026-12-04 recurrence", and ROADMAP #133. The key facts:
- Captures `20261204T020106Z` → `T030105Z`: `replay_predict` reproduces both exactly.
- Swapping back only `climate_recent` gives 75.26 → 60.15 kWh (48 h). Zeroing the `thermal_pressure*` family gives 80.7 → 64.3 (02Z: 62.0).
- `_project_indoor_temps` (`apps/energy_forecast/model.py:2835`) holds the 03:00-local comfort setpoint for all 48 h. It fades the deficit only to the 24 h steady deficit at that setpoint (wohnzimmer 1.0 K, esszimmer 0.5 K).
- Today at 02:30Z vs 05:30Z against target actuals, 11-25..12-03: MAE 2.4 vs 3.7 kWh, with the post-jump error positive on every day.

OWNER-APPROVED docs/superpowers/plans/2026-12-04-133-morning-setpoint-replay.md 2026-12-04 (execution: native)

**Base branch:** `dev`. Branch: `feat/133-setpoint-replay`. Backtest-only (no `apps/` change), tag `NONE`.

## Global Constraints

- **Arms (frozen; do not tune after seeing results):**
  - `base`: no patch.
  - `spprofile` (A): projected on-hour setpoint from the room's hour-of-day profile, details in Task 1.
  - `tpcap` (B): clip each thermal-family column of the prediction X at the served model's training-frame 0.99 quantile, details in Task 2.
  - `noss` (diagnostic only): steady deficit forced to 0, done by patching `model.DEFICIT_STEADY_MIN_ROWS` to `10**9`. It is reported but cannot be recommended without a separate owner click.
- **A parameters:** `PROFILE_DAYS = 7`, `PROFILE_MIN_VALUES = 5`. Hours `i < SENSOR_FULL_TRUST_HOURS` (2) keep the live setpoint. The steady deficit per profile setpoint level uses the live `DEFICIT_STEADY_WINDOW_H` (24) and `DEFICIT_STEADY_MIN_ROWS` (3).
- **B parameters:** columns = `walkforward._DROP_TP` (the `thermal_pressure` feature group) ∩ the served model's `feature_cols`. Quantile `TPCAP_Q = 0.99` over all rows of that model's training frame. "Binding" = the cap changes at least one value at ≥ 5 % of step origins; otherwise B is reported **not binding** and gets no recommendation.
- **Model files:** every arm forecasts with the served model (`cr.reference_dir_for(root, sidecar)`). A capture without a reference model, or whose `base` differs from live by more than `shadow.PARITY_TOL_KWH` (1e-6 kWh/h), is excluded and counted.
- **Window (R1):** target days 2026-11-10..2026-12-03 (complete target-basis actual days). All hourly origins with `now_local` in 2026-11-09 18:00 .. 2026-12-03 23:59 local.
- **Noise arm:** for R1 it is `base`, because the arms are deterministic given the served model, so there is no seed noise to net out. This was decided before any result. For R2 (merge with `data/backtest/shadow` at the step-9 reading, ≥ 2026-12-10) the shadow `s1` rows are the noise arm.
- **Rows** use the shadow row format (`arm, ts, p50, lo, hi, origin, cutoff, lead, logged_at, blind, code, app_code`). They are stamped `code = shadow.code_hash()` and `app_code = shadow.app_hash()`, and add `parity` (base) and `sp_step` (bool, per origin).
- **Run** with the live env: `PYTHONPATH=apps:. /home/jovyan/my_envs/ha-energy-forecast-live/bin/python -m ...`. Data comes from the main checkout `M=/home/jovyan/work/ha-energy-forecast`: `$M/data/captures` and output `$M/data/backtest/sp133/`. Run a fresh `scripts/pull_ha_data.py` first.
- **Decision rule (frozen; Task 4 implements it, Task 5 applies it):**
  - **Jump PASS:** `step_J(arm) ≤ 0.5 · step_J(base)` **and** `other_J(arm) ≤ 1.1 · other_J(base)`.
  - **Accuracy accept:** `em_verdict(..., noise="base")` has every check that does not end in `:better` True (non-inferiority on day/night/3 h in both contexts plus the P90, #118 and swing guardrails), and ≥ 14 origin days per context. "Better" is reported, not required.
  - **Eligible** = jump PASS and accuracy accept. Among eligible A/B, the lower EM `score` is recommended; a difference < 0.2 kWh counts as a tie and goes to A (it is training-consistent). No eligible arm → recommend closing #133 in favour of step 9.
- **Order with #120 / step 9:** #120 (`droptp`, `droptp_nb`) removes the whole family. If step 9 adopts either one, #133 closes unshipped. R2 reports the jump metric for `droptp`/`droptp_nb` beside A/B, so the owner compares them on one yardstick.
- **No live change in this plan.** A recommended arm becomes an owner click for a separate implementation plan: forecast-changing, own `/pm evening` window, after step 9.

## Review Focus

1. **A room with fewer than `PROFILE_MIN_VALUES` readings at some hour of day** (new room, sensor gap): that hour uses the live room setpoint, never NaN. Test in Task 1.
2. **An all-NaN room** stays an all-NaN frame under A, as in base, so the training-area denominator is unchanged. Test in Task 1.
3. **Heating not active at hour 0** (`on_arr[0]` False): A must equal base exactly; only the on-at-hour-0 branch changes. Test in Task 1.
4. **The physics path** (`physics.py:574`) also calls `_project_indoor_temps`. The arm patch must cover every name the replay resolves at call time, or the arms differ in only half the code. Test in Task 3.
5. **Origins with a missing predecessor hour** (gap, skipped capture, parity FAIL): no jump pair is formed across a gap > 1 h, and the counts are reported. Test in Task 4.

---

### Task 1: Arm A projection (`spprofile`) and the `noss` patch

**Files:**
- Create: `backtest/experiments/setpoint_133.py`
- Test: `tests/test_backtest_setpoint_133.py`

**Interfaces:**
- Produces:
  - `setpoint_profile(cdf: pd.DataFrame, now: pd.Timestamp, days: int = PROFILE_DAYS, min_values: int = PROFILE_MIN_VALUES) -> dict[int, float]`: median valid setpoint per local hour-of-day over `[now − days·24 h, now)`, only hours with ≥ `min_values` values.
  - `project_indoor_temps_profile(...)`: same signature and return as `model._project_indoor_temps`.
  - `arm_patch(name: str) -> contextlib.AbstractContextManager` for `"base" | "spprofile" | "noss"` (Task 2 adds `"tpcap"`).
- Algorithm of `project_indoor_temps_profile`: identical to `_project_indoor_temps`, except that when `on_arr[0]` is True and the room is not stale:
  - On-hours `i ≥ SENSOR_FULL_TRUST_HOURS`: `setpoint_arr[i] = profile.get(hour_of(future_timestamps[i]), room_setpoint)`.
  - Floor deficit: `floor_deficit[i] = d_ss(setpoint_arr[i]) + (d0 − d_ss(room_setpoint)) · exp(−i / DEFICIT_RECOVERY_TAU_H)`. Here `d_ss(sp)` is the median `max(0, setpoint − current_temp)` of the 24 h-window rows with `|setpoint − sp| < 0.05`, and 0 with fewer than `DEFICIT_STEADY_MIN_ROWS` rows.
  - The live/hyst deficit blend stays as it is (its hyst side now sees the profile setpoint).
  - Implement it by copying the function body and changing only those lines. A comment names the live function and the commit it was copied from.

- [ ] **Step 1: Failing tests**
  - `test_profile_median_per_hour`: 7 days of hourly rows, setpoint 21 at hours 3–7 and 19 otherwise → `profile[4] == 21.0`, `profile[23] == 19.0`.
  - `test_profile_skips_sparse_hours`: hour 12 present on only 4 of 7 days → `12 not in profile`.
  - `test_spprofile_returns_to_night_setpoint`: the 2026-12-04 03:01 shape (live setpoint 21, current 19.5, profile 21 at 3–7 h and 19 otherwise), heating on → `setpoint[i]` is 21 for hours 3–7 local and 19 at 23 h; the deficit at 23 h is ≤ that room's steady deficit at 19.
  - `test_spprofile_sparse_hour_falls_back_to_live`: profile missing hour 23 → `setpoint` at 23 h `== 21.0` (live), not NaN. *(Review Focus 1)*
  - `test_spprofile_all_nan_room_stays_nan`: a room whose rows are all NaN → all-NaN frame with all four columns. *(Review Focus 2)*
  - `test_spprofile_equals_base_when_heating_off_at_h0`: `heating_active_series` 0 at hour 0 → `assert_frame_equal` with `model._project_indoor_temps` for every room. *(Review Focus 3)*
  - `test_spprofile_equals_base_for_flat_profile`: a profile equal to the live setpoint at every hour → frames equal to base (`atol=1e-12`).
  - `test_noss_patch_zeroes_steady_deficit`: inside `arm_patch("noss")`, the wohnzimmer deficit at hour 24 is 0.0; outside the patch it is > 0.
- [ ] **Step 2:** `/home/jovyan/my_envs/ha-energy-forecast/bin/python -m pytest tests/test_backtest_setpoint_133.py -v` → FAIL (module missing).
- [ ] **Step 3:** implement the three functions in `backtest/experiments/setpoint_133.py`.
- [ ] **Step 4:** same command → PASS. Full suite `-m pytest tests/ -q` → all pass.
- [ ] **Step 5:** commit `test+feat(#133): spprofile projection and noss patch (backtest only)`.

### Task 2: Arm B caps (`tpcap`) from the served model's training frame

**Files:**
- Modify: `backtest/experiments/setpoint_133.py`
- Test: `tests/test_backtest_setpoint_133.py`

**Interfaces:**
- Consumes: `cr.replay_train(root, retrain_id, scratch, ...)` and `cr.reference_dir_for`.
- Produces:
  - `training_caps(root: Path, retrain_id: str, q: float = TPCAP_Q) -> dict[str, dict]`: `{feature: {"q": float, "max": float, "share_pos": float}}` for each thermal-family column in the model's `feature_cols`.
  - `caps_for(root, sidecar, cache_dir) -> dict[str, float]`: the `q` values, cached as `cache_dir/caps_<retrain_id>.json`.
  - `arm_patch("tpcap", caps=...)`: wraps `EnergyForecastModel._prepare_prediction_X` so the returned X has those columns clipped at their caps.
- Training frame: while `replay_train` runs into a scratch dir, a context manager wraps `model._engineer_features` and keeps the last frame built inside `train()`. Quantiles are taken over all its rows. The scratch model is deleted.

- [ ] **Step 1: Failing tests**
  - `test_tpcap_clips_only_thermal_columns`: synthetic X with `thermal_pressure_max` 1.5 and `temp_c` 30, cap 0.72 → `thermal_pressure_max == 0.72`, `temp_c == 30`.
  - `test_tpcap_skips_columns_absent_from_model`: caps hold `thermal_pressure_cop`, the model was trained without it → no KeyError, X unchanged.
  - `test_training_caps_quantile`: a stub frame with `thermal_pressure` values `[0]*98 + [0.5, 1.0]` → `q ≈ 0.505` (numpy linear), `max == 1.0`, `share_pos == 0.02`.
  - `test_caps_for_uses_cache`: the second call reads the JSON and does not call `replay_train` (mocked, `call_count == 1`).
- [ ] **Step 2:** run → FAIL.
- [ ] **Step 3:** implement.
- [ ] **Step 4:** run → PASS; full suite → pass.
- [ ] **Step 5:** commit `feat(#133): tpcap arm from training-frame quantiles (backtest only)`.

### Task 3: Runner — shadow-format rows for every hourly capture

**Files:**
- Modify: `backtest/experiments/setpoint_133.py` (add `main`)
- Test: `tests/test_backtest_setpoint_133.py`

**Interfaces:**
- Consumes: `shadow._forecast(model_dir, payload, init)`, `shadow._naive_local`, `shadow.code_hash()`, `shadow.app_hash()`, `cr._model_init_for`, and Tasks 1–2.
- Produces:
  - CLI `python -m backtest.experiments.setpoint_133 <captures> --out <dir> [--since YYYY-MM-DD] [--until YYYY-MM-DD] [--arms base,spprofile,tpcap,noss]`.
  - One `rows_<capture_id>.pkl` per capture. Incremental: an existing file is skipped. At the end it prints `processed N, skipped_no_ref N, parity_fail N`.
  - `sp_step_flag(climate_recent: dict, origin: pd.Timestamp) -> bool`: True when any room's latest valid row is ≥ `origin − 2 h` and its setpoint is ≥ 0.5 K above that room's previous valid row.

- [ ] **Step 1: Failing tests**
  - `test_patch_reaches_physics_path`: inside `arm_patch("spprofile")`, every module attribute that `physics.py` resolves for `_project_indoor_temps` at call time is the profile function (assert by identity after import). *(Review Focus 4)*
  - `test_base_rows_match_live_on_fixture_capture`: on the synthetic capture from `tests/_backtest_synth.py`, base `parity == "PASS"` and the row columns ⊇ the shadow format plus `parity`, `sp_step`.
  - `test_sp_step_flag`: latest setpoint 21 vs previous 19 at origin−1 h → True; the same step 5 h earlier → False; a 0.3 K step → False.
  - `test_runner_is_incremental`: a second run writes nothing new (file mtimes unchanged).
- [ ] **Step 2:** run → FAIL. **Step 3:** implement. **Step 4:** run → PASS; full suite → pass.
- [ ] **Step 5:** commit `feat(#133): setpoint_133 replay runner (shadow row format)`.

### Task 4: Scorer — jump metric and EM accuracy guard

**Files:**
- Create: `backtest/experiments/setpoint_133_score.py`
- Test: `tests/test_backtest_setpoint_133_score.py`

**Interfaces:**
- Consumes: the rows from Task 3; `em_score.merge_rows`; `wf_score.attach_actuals`, `em_windows`, `day_table`, `day_ahead`, `next_day_swing`, `em_verdict`. Actuals and daily temperature are loaded as `shadow.score` does (`CaptureFrame.from_capture(root)`).
- Produces:
  - `jump_pairs(rows: pd.DataFrame) -> pd.DataFrame`, with one row per (arm, origin o) where origin o − 1 h exists for that arm (no pair across a gap): `d_tomorrow = |Σp50(day(o)+1)@o − Σp50(day(o)+1)@(o−1h)|`, `d_rest = |Σp50(ts ∈ [o, day end))@o − same ts @(o−1h)|`, `J = d_tomorrow + d_rest`, `sp_step`.
  - `jump_summary(pairs) -> pd.DataFrame`: per arm `step_J`, `other_J`, `n_step`, `n_other`.
  - `decide(jump, verdicts) -> dict`: implements the frozen rule from Global Constraints and returns `{"eligible": [...], "recommended": arm | None, "reasons": {...}}`.
  - CLI `python -m backtest.experiments.setpoint_133_score <captures> --out <dir> [--out <shadow dir> ...] --since 2026-11-10 --until 2026-12-03 [--noise base|s1]` prints the jump table, `em_score.report`-style verdict lines, the binding share for `tpcap`, and the decision.

- [ ] **Step 1: Failing tests**
  - `test_jump_pairs_skip_gaps`: origins 03:00 and 05:00 only → no pair at 05:00. *(Review Focus 5)*
  - `test_jump_pairs_values`: two origins where p50 at o is +0.5 on all 48 h → `d_tomorrow == 12.0`, `d_rest` = 0.5 × remaining hours.
  - `test_decide_jump_pass_needs_both`: step_J halves but other_J +20 % → not eligible, reason `other_J`.
  - `test_decide_accuracy_ignores_better_checks`: every non-`:better` check True and every `:better` check False → accuracy accept.
  - `test_decide_tie_goes_to_spprofile`: both eligible, scores 7.10 vs 7.00 → `recommended == "spprofile"`; 7.30 vs 7.00 → `"tpcap"`.
  - `test_decide_noss_never_recommended`: `noss` eligible with the best score → `recommended` is not `noss`; the reasons record it as diagnostic.
  - `test_decide_tpcap_not_binding`: binding share 0.03 → `tpcap` not eligible, reason `not binding`.
- [ ] **Step 2:** run → FAIL. **Step 3:** implement. **Step 4:** run → PASS; full suite → pass.
- [ ] **Step 5:** commit `feat(#133): jump metric + frozen decision scorer`.

### Task 5: Run R1, write the analysis, raise the decision

**Files:**
- Create: `docs/analysis/2026-12-XX-133-setpoint-replay.md` (date of the run)
- Modify: `ROADMAP.md` (#133 status line only), `CHANGELOG.md` `[Unreleased]` (backtest tooling line, via the `/changelog` skill)

- [ ] **Step 1:** fresh data: from `.worktrees/train`, run `/home/jovyan/my_envs/ha-energy-forecast/bin/python -I scripts/pull_ha_data.py` → exit 0.
- [ ] **Step 2:** replay R1: `cd <branch worktree>; PYTHONPATH=apps:. <live env>/bin/python -m backtest.experiments.setpoint_133 $M/data/captures --out $M/data/backtest/sp133 --since 2026-11-09 --until 2026-12-03`. Expected: `parity_fail` ≤ 2 % of processed, else stop and report.
- [ ] **Step 3:** score R1: `... -m backtest.experiments.setpoint_133_score $M/data/captures --out $M/data/backtest/sp133 --since 2026-11-10 --until 2026-12-03 --noise base`. Record the full output.
- [ ] **Step 4:** write the analysis doc: the jump table, the verdict lines, the tpcap binding share and training caps vs served values at step origins, the decision line, and per-day `today@06` error base vs arms.
- [ ] **Step 5:** update the ROADMAP #133 status to the one-line outcome and a link. Run the full suite. Commit `docs(#133): R1 replay verdict`. Merge-to-train ask per workflow (owner click).
- [ ] **Step 6:** raise to the owner, without acting on it:
  - recommended arm → "Write the #133 implementation plan for `<arm>` (forecast-changing, own window, after the step-9 decision)?"
  - none → "Close #133 in favour of step 9?"
  - Also queue the R2 run (`--out sp133 --out $M/data/backtest/shadow --noise s1 --since 2026-11-26`) for the step-9 reading as a PM check entry, only on the owner's word.
