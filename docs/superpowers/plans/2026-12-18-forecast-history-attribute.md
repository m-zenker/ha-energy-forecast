# Plan: publish forecast history on the hourly sensor (2026-12-18)

Base: `train/next`. Size: S. Status: DRAFT, not approved (no `OWNER-APPROVED` line, policy §4). Risk tags: UI (new sensor attribute), BEHAVIOUR none, CONFIG-STEP none. hef deploys before the EM dashboard change that reads it (`docs/superpowers/plans/2026-12-18-apex-forecast-charts.md` in EM).

## Why
The EM dashboard consumption chart should show, for past hours, the actual consumption and the 24 h-prior forecast (the one `mae_7d`/`mae_30d` score). The actual is a composite (grid import + PV + battery + EV/sub-meter corrections, `apps.yaml` target correction), so no single HA sensor can plot it; the 24 h-prior forecast exists only in `pred_history.json`. Both are already in memory in `EnergyForecast`: `pred_history` (keep-first at <=25 h horizon, `_accumulate_pred_history`) and `actuals_history` (target basis, `_actuals_on_target_basis`).

## Change
- `apps/energy_forecast/energy_forecast.py` (hourly publish block, ~line 3040): add attribute `history` = last 48 complete hours as `[{"start": ISO local, "forecast_24h": kWh|null, "actual": kWh|null}, ...]` built with `accuracy._hourly_series` on both dicts (same flooring as `paired_errors`, so the chart equals what MAE scores). Hours without an actual yet or without a stored prediction are `null`, not 0. Extend `_HOURLY_SENSOR_ATTRS` for the non-MQTT path. Attribute size: 48 entries, far below the HA 16 kB attribute limit (check in a test).
- Actuals basis: only publish `actual` when `_actuals_on_target_basis` is true; else null with `history_basis: "raw"` so the chart never mixes bases.
- Tests (`tests/`): history built from synthetic pred/actual dicts (keep-first, missing hours null, DST hour, basis flag), attribute published via both the MQTT and set_state paths, size bound; existing hourly sensor tests unchanged.
- No model, training or forecast change; `forecast` attribute untouched.

## Post-deploy check (queue as HEF-HISTORY-1)
After deploy + 1 h: `sensor.ha_energy_forecast_hourly` attribute `history` has 48 entries, the last complete hour has an actual, `forecast_24h` of yesterday's hours equals `pred_history.json` values (spot-check 3 hours), mean |forecast_24h - actual| over the shown hours is within 10 % of `mae_7d`. Fail → raise to owner (rollback = previous tag; attribute is additive).
