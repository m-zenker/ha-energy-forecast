# Regime temperature gate flag, and the `dnb_nogate` flip

Status: DRAFT, waiting for owner approval. Size S. Base: `train/next`. Branch: `feat/regime-temp-gate-flag`.
Do not merge before two-tier look 1 is read (C-2026-12-15-HEF-2TB-1, about 2027-01-14): it changes app and shadow code.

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

### 1. Spring check of the gate alone (offline, no app change)
- Runner: `data/backtest/regime_fix_1214/run_arms.py`, arms `base s1 nogate`, newest retrain capture, 2026-02-15..2026-05-15,
  `--archive-weather` (no live captures exist for that period), new output folder. Split the range over at most 3 processes.
- Report separately: all days, and days at least 4 °C warmer than the same day a week before (there the gate acts).
- **Go:** on both sets the day-ahead absolute day error of `nogate` is not worse than `base` by more than the `s1`-`base` gap.
- **No go:** stop and ask the owner: `droptp_nb` instead, or the gate off only in the heating season.

### 2. `apps/energy_forecast/model.py`
- `_apply_regime_temp_gate(df)`: one helper for the two identical blocks (in `_engineer_features` and `_prepare_prediction_X`).
- `train(..., regime_temp_gate: bool = True)`, passed to `_engineer_features(..., regime_temp_gate=True)`.
- Store `_regime_temp_gate` on the model where `_drop_features` is set after a successful training, save it in `meta`, load it with
  default `True`. Serving uses the **trained model's** value, never the setting, so training and forecast cannot disagree.
- `lag_*_tgated` stay untouched.

### 3. `apps/energy_forecast/energy_forecast.py`
- Read `regime_temp_gate` (default `true`). Other booleans use plain `bool(...)`, which reads the text "false" as true; here that
  would silently keep the gate on. Add a small `settings.as_bool` for this key; anything unclear raises at startup.
- Pass it to `train()`; add it to the "Config validated" line.

### 4. Backtest
- `walkforward.py`: arm `dnb_nogate` with train kwargs only (`drop_features` + `regime_temp_gate: False`), no source patch.
- `shadow.py`: add it to `ARMS` and `ARM_NAMES`. Old captures have no such kwarg and must replay with the gate on.
- Parity: the new arm must give the same rows as the patched runner for 3 days of `regime_fix_1229` (difference 0).

### 5. Tests
- Default: features with the gate on are identical to today's. Off: `regime_kwh` is not reduced on a warmer day, tgated lags are.
- Save and load keeps the value; old `meta` without the key loads as `True`.
- Setting changed without a retrain: the forecast keeps the trained value.
- Setting parsed from `false`, `"false"` and missing. Full suite green.

### 6. Docs
README settings table, `backtest/README.md` arm list, CHANGELOG, ROADMAP #120 and step 9.

## Rollout

1. Ship with the default (gate on): no forecast change.
2. Own window, own owner click: live `apps.yaml` gets `drop_feature_groups: [thermal_pressure, heating_buffer]` and
   `regime_temp_gate: false`, then restart and retrain. No other forecast change in the same window.
   Order against `feat/lr-weather-alignment` (must ship before 2027-03-28) and a possible two-tier PASS: owner decides after look 1.
   If look 1 says CONTINUE, the flip starts a new epoch and look 2 needs at least 14 days in it.
3. Rollback: remove both keys, restart, retrain. The old model stays in use until that retrain. Before a **code** rollback, remove
   `regime_temp_gate` too and retrain: older code would serve a gate-off model with the gate on.

## Risks

- `forecast-changing` at the flip only. EM's dawn plan and the hot-water scoring read this forecast.
- Without the thermal inputs the model no longer reacts to room setpoint changes (this is also what removes the morning jump).

## Post-deploy check

- After the ship, next `/pm` after 08:00 local: setup `ok`, 0 ERROR, "Config validated" shows `regime_temp_gate=True`, forecast
  inside its band and no jump beyond the usual startup retrain. Pass: all. Fail: raise to owner.
- After the flip + 14 days: `backtest.em_score` on live captures since the flip. Pass: 3 h error and night error not worse than
  the shadow `base` arm. Fail: worse than `base`, or the day error grows on warm-up days: raise the rollback.
