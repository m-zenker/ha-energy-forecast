# Plan: publish forecast history on the hourly sensor (2026-12-18)

Base: `train/next`. Size: S. Status: approved. OWNER-APPROVED docs/superpowers/plans/2026-12-18-forecast-history-attribute.md 2026-12-18 (independently reviewed, findings applied below). Risk tags: UI (new sensor attribute), BEHAVIOUR none, CONFIG-STEP none. hef deploys before the EM dashboard change that reads it (EM `docs/superpowers/plans/2026-12-18-apex-forecast-charts.md`).

## Why
The EM dashboard consumption chart should show, for past hours, what happened and what was forecast. The stored actuals are **baseline consumption on the training-target basis** (sub-meters and wallbox EV kWh subtracted, `_scoring_actuals` energy_forecast.py:3937-3961; EV-excluded hours are evicted, so they are `null`), not what the house drew in total. The forecast is the **first stored forecast for that hour, at most 25 h ahead** (`_accumulate_pred_history` :4196-4216, keep-first), the same stored value `mae_7d`/`mae_30d` score (`accuracy.paired_errors`, `_compute_live_mae`). No single HA sensor can provide either, so hef publishes them. The EM chart must label the actual "Basisverbrauch (ohne EV, Geräte)".

## Change
- Build in the update path, next to the `aggregated["mae_7d"]` assignments (~energy_forecast.py:2598), into `aggregated["forecast_history"]`; `_publish` (:2959, hourly block :3041-3060) reads `data.get("forecast_history")` like `hourly_records` and adds `history` to `hourly_attrs` only when not None. Never read `self._pred_history` inside `_publish`. Wrap the build in try/except + WARNING (pattern of `_accuracy_windows`, :2604-2607) so history can never stop the forecast publish.
- Content: attribute `history` = `[{"start": ISO with UTC offset, "forecast_day_ahead": kWh|null, "actual": kWh|null}, ...]`, last 48 complete hours (anchor: `now.floor('1h')` exclusive, the actuals cutoff :2483; fewer than 48 available → shorter list, never padded, never zero-filled), plus `history_basis: "target"` (or `"raw"` and every `actual` null while `_actuals_on_target_basis` is False). Pairing via `accuracy._hourly_series` (same flooring as `paired_errors`). NaN → `None`.
- `start` is localized with the existing `_hourly_records(p_times, p_vals, tz)` rule (`tz_localize(..., nonexistent="NaT", ambiguous=True)`, NaT dropped, :4016-4032): the spring-forward hour is dropped; the autumn 02:00 collapses to one key (known caveat :4282-4286) — keep that hour but state it in the docstring.
- Extend `_HOURLY_SENSOR_ATTRS` (:4008) for the non-MQTT path. No discovery/config change (`json_attributes_topic` already set, :1123). Verified: the only consumer of `energy_forecast_hourly` is EM, reading only `forecast`; an extra attribute is inert.
- No model, training or `forecast` attribute change.

## Tests
- History from synthetic pred/actual dicts: keep-first, hour with actual but no stored pred → `forecast_day_ahead` null, EV-excluded hour → `actual` null with the forecast still present, fewer than 48 hours → shorter list, no zero-fill, NaN → null.
- Basis: `history_basis` "raw" and all actuals null when `_actuals_on_target_basis` is False.
- DST: spring and autumn day, assert the UTC offsets of `start` and the dropped/collapsed hour.
- Publish: via MQTT and `set_state` paths; `forecast_history` absent from `data` → no `history` key (old-data path); a raise in the history build leaves `forecast` published; total `len(json.dumps(hourly_attrs))` < 12 kB (the 16 kB HA limit is for all attributes together; expected ~7-8 kB).
- Existing hourly tests (assert `attrs["forecast"]` only, test_energy_forecast.py:1902, 1924) stay unchanged.

## Post-deploy check (queue as HEF-HISTORY-1)
After deploy + 1 h: `sensor.ha_energy_forecast_hourly` attribute `history` has 48 entries (or fewer on a fresh install), `history_basis` "target", the last complete hour has an actual. **Exact check:** recompute the last 48 hours from `data/pred_history.json` (+ the actuals) and require equality to 3 decimals with the attribute (spot-check 3 hours: `forecast_day_ahead` = JSON `pred` at `ts.floor('h')`, keys are naive `ts.isoformat()`). Loose sanity only: mean |forecast_day_ahead - actual| within 30 % of `accuracy_7d.mae` (48 h vs 168 h windows are not comparable at 10 %). Fail → raise to owner (rollback = previous tag; the attribute is additive).
