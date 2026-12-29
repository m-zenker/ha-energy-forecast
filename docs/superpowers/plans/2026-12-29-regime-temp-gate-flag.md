# Regime temperature gate flag, and the `dnb_nogate` flip

OWNER-APPROVED docs/superpowers/plans/2026-12-29-regime-temp-gate-flag.md 2026-12-29

Status: approved with an independent review first (done 2026-12-29: 2 critical, 6 important, 4 minor findings, all addressed below). Size S. Base: `train/next`. Branch: `feat/regime-temp-gate-flag`.
Merge and default-on ship: 2026-12-29 (owner), before two-tier look 1. The first plan said after look 1; the look's code shows that a
ship by 2026-12-30 leaves at least 14 days in the newest epoch. Later than that: after look 1. The flip waits for look 1 in any case.

## Goal

Make `dnb_nogate` available live behind settings, then switch it on in its own forecast-changing window.
`dnb_nogate` = `drop_feature_groups: [thermal_pressure, heating_buffer]` (exists) + no temperature gate on `regime_kwh` (new).

## Evidence

EM decision rule, 14 new days (2026-12-13..12-26), 58 origins with live forecast weather: `dnb_nogate` PASS 6.04 kWh,
`droptp_nb` PASS 6.60 kWh. The selection window ranked them the same way. A gap up to 0.26 kWh is noise between two captures.

Not covered by this evidence:
- **Spring.** The gate exists to stop too-high forecasts when it turns warmer. All evidence is from November and December.
  Task 1 tests this first; it can stop the plan.
- **January to March for the dropped inputs.** Room-climate data starts 2026-03-31, the buffer sensor 2026-06-30.
- `dnb_nogate` runs slightly lower than `droptp_nb`. The live check watches for a growing under-forecast.

## Tasks

### 1. Spring check (offline, before any code change)

Run at commit 954e9d1 from a detached worktree (the runner patches the gate line in the source). Runner `run_arms.py`, capture
`20261228T200310804539Z`, `--start 2026-02-15 --end 2026-05-15 --archive-weather`, arms `base s1 nogate droptp_nb dnb_nogate`,
one arm per process, at most 3 at a time, never split by date (each day's model starts from the previous one), output
`data/backtest/regime_spring_1229`. Scorer: `score_spring.py` in that folder, frozen before the first run, sha256 `12b79e028e69dc5e…`.

Day-ahead day totals, days every arm scored. E = mean absolute day error (kWh). Set A = all days. Set W = days at least 4.0 °C warmer
(mean archive temperature) than the day 7 days earlier. An arm passes if all three hold:
1. A: E(arm) − E(base) ≤ max(3 % of E(base), 0.2 kWh, |E(s1) − E(base)|).
2. W: E(arm) − E(base) ≤ max(3 % of E(base), 0.5 kWh, |E(s1) − E(base)|).
3. W: bias of the arm in % ≤ max(+6 %, the same figure for base).

- **Go:** `dnb_nogate` passes. **No go, `droptp_nb` passes:** stop, recommend `droptp_nb`. **Neither:** stop, ask the owner.
- Fewer than 10 days in W, or a missing arm: INCONCLUSIVE, ask the owner.
- W is two warm spells (late February, early April), so Go means "no visible harm in spring", not proof. Room-climate data starts
  2026-03-31: February mostly tests the gate, only April tests the thermal inputs.

### 2. `apps/energy_forecast/model.py`
- `train(..., regime_temp_gate: bool = True)`, passed to `_engineer_features(..., regime_temp_gate=True)`.
- One condition at each of the two gate sites; no shared helper. `feat/lr-weather-alignment` rewrites both lines: on conflict keep its
  `_warmer_168h` line under the condition. Whichever ships second re-runs the parity check of Task 4.
- Store `_regime_temp_gate` where `_drop_features` is set after a successful training, save it in `meta`, load it next to
  `drop_features` with default `True`. Serving uses the **trained model's** value, never the setting.
- The "Model trained" log line names the gate state. `lag_*_tgated` stay untouched.

### 3. `apps/energy_forecast/energy_forecast.py`
- Read `regime_temp_gate` with a small `settings.as_bool`: missing or blank = `True`, a real boolean = itself, anything else stops
  startup with an error. Pass it in `_retrain()`; add it to the "Config validated" line.

### 4. Backtest
- `backtest/experiments/combo_arms.py` (not hashed, registers arms at runtime): add `dnb_nogate` (`droptp_nb` + gate off), `prev`
  (`drop_features: ()`, gate on = today's config, written out) and `prev_s1` (the same with LightGBM seed 1). Separate `--out` folder.
- `walkforward.py`, `shadow.py`, `regime_arms.py`, `capture_replay.py` and `env.py` stay byte-identical: an edit there makes the
  shadow rows of all arms unusable across the change. `shadow.code_hash()` must be unchanged.
- `backtest/data.py` `train_defaults`: add `drop_features` and `regime_temp_gate`, so backtests keep following the live settings.
- Parity, same capture, dates and seed, one thread, largest difference 0 in p50, lo, hi: (a) `base` at the base commit and on the
  branch, which proves that the ship changes no forecast; (b) `dnb_nogate` with the source patch at the base commit and with the new
  argument on the branch.

### 5. Tests
- Gate off on a warmer week changes `regime_kwh` in training **and** in serving, one test per site; gate on: as today
  (`TestRegimeGolden` stays green without regenerating); tgated lags are the same either way.
- Save and load keeps the value; old `meta` without the key loads as `True`; `rollback_model()` across the setting restores the
  archived model's value; a skipped or failed training keeps the served model's value.
- `_retrain()` passes the setting; `as_bool` for missing, blank, true, false and the text "false" (error).
- `replay_train` on a capture without the argument keeps the gate on; with `False` captured, `prev` sets it back to `True`.
- Full suite green.

### 6. Docs
README settings table, `backtest/README.md` (after the flip `droptp_nb` equals `base`; use `prev` as the reference), CHANGELOG, ROADMAP.

## Rollout

1. **Ship by 2026-12-30, or after look 1 is read**, and soon after the merge: until the first live retrain the shadow guard can
   name `regime_temp_gate` as a difference. Default on, so no forecast change, but the ship starts a two-tier epoch.
2. **Before the flip:** score `dnb_nogate` on live captures with `combo_arms`, at least 14 days since the last forecast-changing ship:
   PASS and bias within −12..+6 %.
3. **Flip:** own window, own owner click. Live `apps.yaml` gets `drop_feature_groups: [thermal_pressure, heating_buffer]` and
   `regime_temp_gate: false`; restart, then send `RELOAD_ENERGY_MODEL` (a changed setting alone does not start a retrain). Done only
   when a new "Model trained" line names the gate as off. Pass the flip date as `--extra-epoch` to the two-tier looks.
4. **Order.** Look 1 PASS or FUTILE: flip; `feat/lr-weather-alignment` in a separate window before 2027-03-28; the v0.13.0
   fixes (C-2026-12-26-HEF-013-FIXES) are due in the same period. Look 1 CONTINUE: flip after look 2 (about 2027-02-10). The owner decides the order.
5. **Rollback:** remove both keys, restart, send `RELOAD_ENERGY_MODEL`, confirm in "Model trained" that the gate is on. Do this **before**
   a code rollback: older code serves a gate-off model with the gate on. After a code rollback do not use the model rollback until a
   new model is trained; captures with the new argument cannot be replayed by older code.

## Risks

- `forecast-changing` at the flip only. EM's dawn plan and the hot-water scoring read this forecast.
- Without the thermal inputs the model no longer reacts to room setpoint changes (this is also what removes the morning jump).

## Post-deploy check

- **After the ship**, next `/pm` after 08:00 local: setup `ok`, 0 ERROR, "Config validated" and "Model trained" show the gate on, no jump
  beyond the usual startup retrain. Fail: raise to owner.
- **After the flip + 14 origin days per context:** `combo_arms --arms prev prev_s1 --since <flip date> --out <data>/backtest/shadow_gate`,
  plus the `base` rows of the same days (`base` is then the live config). Then `em_score --ref prev --noise prev_s1 --arms base
  --since <flip date + 1 day> --origin-since "<first retrain after the flip>"`. Pass: verdict PASS, or every non-inferiority check and
  guardrail holds. Fail: one does not, raise the rollback. Fewer than 14 days: due +3 days.
