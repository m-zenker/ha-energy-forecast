# Hourly Consumption Forecast Sensor — Design

**Date:** 2026-12-08
**Repos:** `ha-energy-forecast` (hef, part A) and `ha-energy-manager` (em, part B)
**Replaces:** GitHub PR #27 (`btomala:update-v0.12.1`). We build it ourselves and close the PR with thanks and a
link to the release.
**Review:** multi-stakeholder review 2026-12-08 (energy systems, data science, software, simplicity).

## 1. Intent

hef computes 48 hourly predictions every cycle but publishes only `next_1h`, `next_3h`, daily totals and 3 h
blocks. Anyone planning against hourly tariffs (the PR author, and em's price-timing battery planner) has to
split each 3 h block into three equal hours. em does exactly that today
(`util.price_timing_resample_load_to_hourly`: `kwh / 3.0`, "a coarse approximation").

Goal: expose the hourly forecast hef already has, and let em use it to split each block across its hours, while
block totals and bands stay the source of truth.

## 2. Goals, non-goals, anti-goals

**Goals**
- G1. One new hef sensor carrying the 48 h hourly P50 forecast as timestamped records.
- G2. em uses it to split every 3 h block across its hours (P50 by the forecast shape, P10/P90 by a blend of
  that shape and the even split), falling back to the even split when hourly data is missing. G2 ships only if
  the backtest in §5.4 shows the shape beats the even split.
- G3. Zero extra model work: records come from the `predictions` frame `_update_sensors` already has.

**Non-goals**
- No model-horizon change (stays 48 h; no 49-hour DST expansion as in PR #27).
- No hourly P10/P90 from hef: hourly quantiles don't sum to block quantiles, and band calibration (#121) is
  block-level.
- No new attributes on `sensor.energy_forecast_today` / `_tomorrow`; no change to existing sensors, the
  Scenario API, accuracy sensors or `pred_history`.
- em: `appliance_scheduler` (`/ 3.0` ~L953) and `consumption_forecast_app._sum_horizon` keep the even split.

**Anti-goals**
- Block totals or block bands seen by em change. Every block's three hours must sum exactly to its `kwh`,
  `kwh10` and `kwh90`.
- em breaks or degrades with an older hef (no hourly sensor), or an older em breaks with a newer hef.
- Recorder growth that users can't switch off.

## 3. Approaches considered

| | Approach | Verdict |
|---|---|---|
| A | PR #27: `forecast` attribute on `today` + `tomorrow`, horizon 48 → 49 on DST days | Rejected: threads `horizon_hours` through model/heating/away/people-home for ~2 runs a year; two entities; non-excludable recorder growth on core sensors |
| B | Same attributes, 48 h horizon (first proposal in chat) | Rejected: still two entities and non-excludable recorder growth |
| C | **One dedicated sensor `sensor.energy_forecast_hourly`** with all 48 records | **Chosen**: one read for em, recorder-excludable, core sensors untouched |

## 4. Part A — hef: `sensor.energy_forecast_hourly`

### 4.1 Entity

| Field | Value |
|---|---|
| unique_id | `energy_forecast_hourly` |
| entity_id | native: `sensor.energy_forecast_hourly`. MQTT: HA derives it from the device name + discovery `name` (`_build_sensor_discovery_payload` sets no `object_id`), so the discovery `name` **must be exactly `Hourly`** → `sensor.ha_energy_forecast_hourly` (verified free on the live install) |
| state | `forecast_generated_at`, ISO 8601 with offset, `device_class: timestamp`; **no** `unit_of_measurement`, no `state_class` |
| icon | `mdi:chart-timeline-variant` (builder may pick another) |

The state is a timestamp because it changes every cycle (so `listen_state` fires) and kWh would duplicate
`next_1h`.

### 4.2 Attributes

```yaml
attribution: ...      # as the other sensors
model_engine: ...
last_trained: ...
forecast:             # chronological; normally 48 records
  - start: "2026-12-08T14:00:00+01:00"
    kwh: 0.412
  - start: "2026-12-08T15:00:00+01:00"
    kwh: 0.398
```

- **Source:** built inside `_aggregate` from the same `p_times`/`p_vals` arrays that `_sum` and
  `_blend_today_totals` use. That frame is already floored at 0 (`model.predict`) and post-DHW-override, and it
  is the one the blocks are summed from, so the records match the blocks exactly. The first record is the
  current hour (`floor(now)`), the same hour as `next_1h`.
- **Keys:** `start` and `kwh` only (`end` = `start` + 1 h, stated in the README). `kwh` rounded to 3 decimals;
  NaN/Inf → 0.0 (NaN survives `np.maximum`).
- **Timestamps:** the model works in naive local time. Localize with
  `tz_localize(tz, nonexistent="NaT", ambiguous=True)` and drop NaT rows before `.isoformat()`:
  - spring-forward: the nonexistent naive 02:00 row is dropped (47 records; it still counts in the daily and
    00–03 block totals, as today);
  - fall-back: the single naive 02:00 row maps to the first 02:00 (`+02:00`); the second 02:00 has no record.
  (`ambiguous="infer"` raises on a single ambiguous label, so keep `True`.)

### 4.3 Publishing

- `_aggregate` returns `hourly_records` and `forecast_generated_at`; `_publish` reads them with `data.get(...)` so
  tests that call `_publish` with hand-built data keep passing.
- Native mode: own `set_state` call with explicit attributes (`device_class`, `friendly_name`, `unique_id`,
  `icon`, `attribution`, `model_engine`, `last_trained`, `forecast`). Do not reuse `base_attrs` (it carries
  `unit_of_measurement: kWh`) or `safe_set` (it coerces to float).
- MQTT mode: discovery in `_mqtt_publish_all_discovery` with `device_class="timestamp"`, `state_class=None`,
  a `json_attributes_topic`, and **no unit key**: `_build_sensor_discovery_payload` must omit
  `unit_of_measurement` when `unit is None` (leave `""`, used by Setup Status, unchanged). State via `_mqtt_set_sensor_raw`, attributes via
  `_mqtt_publish_sensor_attributes`.
- No forecast published (untrained, setup error) → same unavailable behaviour as `next_1h`.
- Same cadence as the other forecast sensors. No new timers, model calls or HA reads.

### 4.4 Docs

README: sensors-table row, sensor-count table (~L1231/L1239, 36 → 37), and a short "Hourly forecast" section with
the YAML above and these notes:
- join by `start`, never by list position (a positional list shifts by one hour on spring-forward day);
- the first record is a full-hour value for an hour that has already started;
- values are the EV-free baseline (sub-meters excluded in `baseline_mode`), not total house load;
- values are median-like: hourly sums undercount energy by about 5–7 %;
- no hourly bands; bands derived from block ratios understate per-hour spread;
- recorder: one ~2.6 KB attribute row per update (~60 KB/day, ~0.6 MB at the default 10-day purge); live
  consumers like em read state, not history, so excluding it is safe:

```yaml
recorder:
  exclude:
    entities:
      - sensor.energy_forecast_hourly       # native mode
      - sensor.ha_energy_forecast_hourly    # MQTT mode
```

CHANGELOG `[Unreleased]` → Added.

### 4.5 Tests (hef)

- Records: 48 in → 48 out on a normal day; rounding, NaN → 0.
- DST: spring-forward drops exactly the nonexistent hour; fall-back emits one `+02:00` 02:00; every `start`
  carries an offset.
- Consistency (non-DST fixture): for each tomorrow block, sum of its records == `blocks_tomorrow[slot]`.
- Publish: native and MQTT paths set an ISO timestamp state, the attributes, no unit; MQTT discovery name
  `Hourly`.
- Existing tests that compare full `set_state` output across two runs,
  `tests/test_energy_forecast_capture.py::test_published_output_identical_with_flag_on` (~L266) and
  `test_published_output_identical_with_real_intervals` (~L430), must freeze `now` (or drop the hourly sensor's state) so the wall-clock state doesn't
  break them.

## 5. Part B — em: shape blocks with the hourly forecast

### 5.1 Ingest (`forecast/consumption_forecast_app.py`)

- Entity: `f"{block_pct_prefix}hourly"`, no config key (same pattern as the block P10/P90 sensors).
  `block_pct_prefix` is the right base in both modes: on MQTT installs new hef sensors land under
  `sensor.ha_energy_forecast_`, while `prefix` is the old double-prefixed scheme; in native mode
  `block_pct_prefix` defaults to `prefix`. Add `block_pct_prefix: sensor.ha_energy_forecast_` to em's
  `config.example.yaml`, which lacks it today.
- `listen_state` on it, routed to the existing debounced `_on_source_change`. hef's state changes every cycle and
  each write restarts the 1.5 s debounce, so em publishes once after the whole burst regardless of order.
- In `_do_publish`, read the entity once. If the `forecast` attribute parses as a list of `{start, kwh}`, index
  records by `(local date, local hour)` in em's timezone; otherwise use none. No clock-based freshness check:
  the join is by absolute hour, so stale records only miss hours or land on elapsed ones.
- For each block from `_read_block_dict(day, slot)`, compute `shares` (§5.2) from the records for its three
  wall-clock hours and store `"shares": [s0, s1, s2]` on the block. Omit the key when the block has no matching
  record, so without hef data the `blocks` list is byte-identical to today's.
- Visibility: each `*_3h_blocks` sensor gets `load_shape: hourly | even` (`hourly` when any block carries
  `shares`). Log the fallback at DEBUG only.

### 5.2 Shares (`util.block_hourly_shares(hourly, kwh)`)

`hourly` is the three record values for the block, `None` where there's no record (elapsed hours of today's
current block, the dropped spring-forward hour). `kwh` is the block P50.

```
known   = sum(v for v in hourly if v is not None)
missing = [i for i, v in enumerate(hourly) if v is None]
filled  = [v if v is not None else max(kwh - known, 0) / len(missing) for v in hourly]
total   = sum(filled)
shares  = [f / total for f in filled] if total > 0 else [1/3, 1/3, 1/3]
```

For today's current block, `kwh` = elapsed actuals + future predictions, so the missing (elapsed) slots share
the elapsed actuals and future hours keep their predicted values.

### 5.3 Resample (`util.price_timing_resample_load_to_hourly`)

- Signature unchanged. Hour `offset` of a block gets `block["kwh"] * shares[offset]`, with
  `shares = block.get("shares") or (1/3, 1/3, 1/3)`.
- P50 call sites pass `load_forecast` unchanged so `shares` flows through. This includes
  `price_timing_allocator.py` ~L804 (`_pt_compute_daily_plan_armed`, called by `compute_daily_plan`) and ~L980 (`_pt_build_refresh_candidate`), which today
  rebuild `{"start","kwh"}` and would drop the key, and `adaptive_default_mode.py` ~L940/L1142.
- P90 call sites (~L807, ~L983; there are no P10 resample sites) build
  `{"start": b["start"], "kwh": max(b.get("kwh90", b["kwh"]), b["kwh"]), "shares": band_shares(b)}` with
  `band_shares = 0.5 * shares + 0.5 * (1/3)` per hour (even split when `shares` is absent). The blend keeps the
  real daily ramp but stays cautious about peak timing: hef's intra-block timing of heat-pump/DHW cycles has
  little day-ahead signal (ROADMAP #111–#114), and the planner's `Σ max(0, pv_p10 − load_p90)` rewards peaked
  P90 splits. It also keeps a 0 kWh P50 hour from getting a 0 P90.
- Shares always sum to 1, so every block's hourly P50/P90 sums to its block value.
- `price_timing_resample_pv_to_hourly` is untouched.

### 5.4 Acceptance backtest (gates G2)

One-off script in em's or hef's `backtest/` (builder's choice), run once on the em branch before merge:
- Forecast: `published_predictions` from the `predict/` captures (the same frame the sensor publishes). Use one
  capture per target hour at a fixed day-ahead lead (the run nearest 24 h before), so each hour counts once.
  `backtest/interval_shadow.py` shows how to load captures and actuals (its run selection differs).
- Actuals: the `actuals` key of the pulled `pred_history` JSON (target basis: appliance- and EV-free).
- Per complete 3 h block, take the **actual** block total and compare hourly MAE of
  `actual_total × shape_shares` vs `actual_total / 3`. This isolates the shape. Also report the 50/50 blend
  (information only, checks the P90 decision).
- Pass: shaped MAE at least 3 % below even, pooled over ≥ 14 days. Fail → ship hef only; em stays on the even split.
  Record the result in the em plan.

### 5.5 Tests (em)

- `block_hourly_shares`: full, partial (elapsed slots), all-missing, zero `kwh`, zero total.
- Resampler: without `shares` the output is identical to today's (golden test on an existing fixture); with
  `shares` each block's hours sum to `kwh`.
- Ingest: missing or malformed entity → no `shares`, `load_shape: even`; entity derived from
  `block_pct_prefix`; DST fall-back and spring-forward days map to the right wall-clock slots.
- Allocator: both P50 and P90 are shaped in `compute_daily_plan` and `_pt_build_refresh_candidate`; P90 uses
  the blended shares.

## 6. Compatibility

No or malformed hef sensor → no `shares` → even split, as today. Older em ignores the sensor. Blocks without
`shares` are byte-identical to today's, so `soc_predictor`, `appliance_scheduler` and dashboards reading
`blocks` are unaffected.

## 7. Decisions (owner)

1. Dedicated sensor instead of attributes on `today`/`tomorrow` (deviates from the first chat proposal).
2. No hourly P10/P90 from hef (deviates from the first chat proposal).
3. P10/P90 split by a 50/50 blend of the P50 shape and the even split (owner, 2026-12-08).
4. em's switch is gated by the §5.4 backtest (owner, 2026-12-08).

## 8. Accepted risks

- The shaped load also moves `adaptive_default_mode`'s first-surplus hour and dawn SoC, and the price-timing
  refresh mode may flip once on deploy day: within the goal; note in em's CHANGELOG.
- Around midnight em may shape day D's blocks with day D+1 records for one cycle (shape only; totals correct).
- P90 in today's current block is skewed by elapsed actuals in its shares (elapsed hours are never planned).
- Spring-forward day: the phantom 02:00 kWh is dropped by em's resampler, as today.
- In a strongly peaked block an hour's blended P90 can be below its P50 (only visible in the `load_p90_kwh`
  diagnostic; the planner's `Σ max(0, pv_p10 − load_p90)` is unaffected in any way that matters).
- MQTT installs without `block_pct_prefix` stay on the even split (their block P10/P90 reads already fall back
  the same way); `load_shape: even` makes it visible.
- Native-mode em does not read hef's native block-percentile sensors (pre-existing, out of scope).

## 9. Delivery

- Branches from `dev`: `feature/hourly-forecast-sensor` (hef) and `feature/hourly-load-shape` (em). hef ships
  first; em merges only after the §5.4 backtest passes. Each goes to its repo's `train/next`; no direct deploy.
- After the hef release: close PR #27 with thanks and a pointer to the sensor.
- Left to the builder: helper names and placement, the icon, test fixtures, backtest location and logging wording.
