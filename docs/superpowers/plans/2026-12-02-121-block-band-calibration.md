# #121 Block and Daily Band Calibration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the published 3 h block, day and next-3 h P10/P90 bands, which today are sums of hourly quantiles and far too wide, with bands calibrated on served day-ahead errors. Ship compute-only (shadow) first, then flip after a pre-registered 14-day verdict.

**Architecture:** A new pure module `interval_calibration.py` fits per-slot normalised conformal quantiles from the last 28 days of `pred_history` (point), a new parallel band history (lo/hi), and `_actuals_history`. `_aggregate` uses the fit to build calibrated bands next to the shipped ones. A code constant `INTERVAL_CALIBRATION_LIVE` decides which set is published. Both sets go into the predict capture, so `backtest/interval_shadow.py` can score the shadow offline.

**Tech Stack:** Python 3.13, numpy, pandas, AppDaemon 4.x; tests in pytest via `/home/jovyan/my_envs/ha-energy-forecast/bin/python`; the scorer runs in `/home/jovyan/my_envs/ha-energy-forecast-live` (unpickles captures).

**Spec:** ROADMAP.md "#121 — Block and Daily Band Calibration (rescoped 2026-12-02)" + `memory/project_121_interval_recalibration_2026_12_02.md`. The simulation that fixes every constant below: `data/backtest/interval_121_2026_12_02/sim2.py` (`mosaic_scores`, `apply` with `mode='shrink'`), `sim4.py` (RSS combination), `sim5.py` (half-width floor guard). All scripts and their input pickles live in `data/backtest/interval_121_2026_12_02/` (gitignored, main checkout).

**Plan review 2026-12-02** (independent agent) — findings folded in: verdict due date (10-day warm-up), `_FakeUpdateSensors` attribute, scorer actuals source, degenerate half-width guard, try/except around `_calibrated_bands`, PM §8 allow-list, sim artifacts persisted, pruning anchor, `initialize()` anchor, real-intervals identity test, flag patch target, status values, scorer sample definition.

**Branch:** `feat/121-block-band-calibration` (from `dev` 145eb84), worktree `.worktrees/121-band-cal`. End of plan = merge `--no-ff` into `train/next`, no tag, no deploy.

## Global Constraints

- No new config key, no new or renamed sensor, no change to service signatures (v1.0 clock, earliest 2026-12-20).
- Published values are unchanged while `INTERVAL_CALIBRATION_LIVE = False`. The **only exception** is Task 2's override shift of P10/P90, which is a bug fix that moves bands at override hours only. Label it BEHAVIOUR in the CHANGELOG.
- Constants in `apps/energy_forecast/const.py`, verbatim: `INTERVAL_CALIBRATION_LIVE = False`, `INTERVAL_CAL_WINDOW_DAYS = 28`, `INTERVAL_CAL_MIN_DAYS = 10`, `INTERVAL_CAL_LEVEL = 0.9`, `INTERVAL_CAL_SHRINK = 0.5`, `INTERVAL_CAL_MIN_SLOT_SAMPLES = 8`, `INTERVAL_CAL_MIN_HALF_WIDTH = 1e-3`, `INTERVAL_CAL_MIN_HALF_WIDTH_FRAC = 0.05`, `INTERVAL_CAL_Q_WARN = 5.0`.
- **Half-width floor (deviation from sim2, validated by sim5):** everywhere a half-width is used (fit scores and `calibrated_band`), `floor = max(INTERVAL_CAL_MIN_HALF_WIDTH, INTERVAL_CAL_MIN_HALF_WIDTH_FRAC · p50)` with p50 the block (or piece) sum. No effect on clean data (IS 3.760 → 3.760); with 15 % degenerate history (hi == p50, as after the 2026-11-23 retrain, PM check C-2026-11-23-HEF-2) it keeps IS at 4.59 instead of 200.
- **Known sample drift from the sim (accepted):** live pred_history is keep-first at ≤ 25 h lead (≈ 24–25 h, shorter after downtime) while the sim used the first forecast at ≥ 24 h; live p50 and bands include the DHW override delta, the sim's did not; live actuals exclude EV ±1 h hours. Lead had almost no effect in the sim.
- Calibration must never break a forecast update: every new call site is wrapped like the existing `_accuracy_windows` call (log a warning, carry on with shipped bands).
- Timestamps: all history keys are naive local `pd.Timestamp` floored to the hour, the same as `_pred_history` / `_actuals_history`.
- Full suite after every task: `/home/jovyan/my_envs/ha-energy-forecast/bin/python -m pytest tests/ -q` (baseline on dev 145eb84: 1609 passed).

## Review Focus

1. **Old `pred_history.json` without a `bands` key** (first start after deploy): loads without warnings, calibration reports `warming_up`, and published bands are exactly as before. Test in Task 2.
2. **DST days / missing hours:** a block with fewer than 3 hours present in all three histories is skipped by the fit, not counted as a 2-hour block. Test in Task 1.
3. **Degenerate bands** (hi == p50, lo == p50, or lo > p50 after quantile crossing; live had the point above P90 in 7 of 8 blocks after the 2026-11-23 retrain): no division by zero or inf, quantiles stay bounded, and the calibrated band always satisfies 0 ≤ lo ≤ p50 ≤ hi. Tests in Task 1.
4. **Quantile models untrained (`intervals is None`):** `_aggregate` returns no band keys, as today, and `bands.status == "unavailable"`. Test in Task 3.
5. **Override delta and band timestamps with different tz-awareness:** the shift must actually land (no silent all-NaN reindex). Defensive only: `forecast_df` is already naive today (energy_forecast.py ~1985). Test in Task 2.

---

### Task 1: Calibration module

**Files:**
- Create: `apps/energy_forecast/interval_calibration.py`
- Modify: `apps/energy_forecast/const.py` (append the seven constants from Global Constraints)
- Test: `tests/test_interval_calibration.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class BlockCalibration: q_up: dict[int, float]; q_dn: dict[int, float]; q_up_pool: float; q_dn_pool: float; n_days: int; n_blocks: int`. Keys of `q_up` / `q_dn` are the block start hours 0, 3, …, 21, and all 8 are always present.
  - `fit_block_calibration(pred: Mapping[pd.Timestamp, float], bands: Mapping[pd.Timestamp, tuple[float, float]], actuals: Mapping[pd.Timestamp, float], now: pd.Timestamp, *, window_days: int = INTERVAL_CAL_WINDOW_DAYS, min_days: int = INTERVAL_CAL_MIN_DAYS, level: float = INTERVAL_CAL_LEVEL, shrink: float = INTERVAL_CAL_SHRINK, min_slot_samples: int = INTERVAL_CAL_MIN_SLOT_SAMPLES) -> BlockCalibration | None`
  - `calibrated_band(p50: float, lo: float, hi: float, q_up: float, q_dn: float) -> tuple[float, float]`
  - `rss_band(parts: Sequence[tuple[float, float, float]]) -> tuple[float, float]`, where `parts` are `(p50, lo, hi)` of already-calibrated pieces.

**Algorithm for `fit_block_calibration`** (matches `sim2.apply(mode='shrink')` on mosaic samples):
1. Candidate blocks are clock-aligned `[s, s+3h)` with `s.hour % 3 == 0`, `s + 3h <= now.floor("h")` and `s + 3h > now.floor("h") - window_days`.
2. Keep a block only if all 3 hours are present in `pred`, `bands` and `actuals`. Sum `y`, `p50`, `lo`, `hi`.
3. `floor = max(MIN_HALF_WIDTH, MIN_HALF_WIDTH_FRAC·p50)`; `up = max(hi − p50, floor)`, `dn = max(p50 − lo, floor)`; `s_up = (y − p50)/up`, `s_dn = (p50 − y)/dn`.
4. If the distinct `s.normalize()` days number fewer than `min_days`, return `None`.
5. `q_up_pool = np.quantile(s_up, level)`, the same for `dn` (numpy default method).
6. Per slot with ≥ `min_slot_samples` blocks: `q = shrink·q_slot + (1 − shrink)·q_pool`. Otherwise use `q_pool`.

`calibrated_band`: same `floor`, `up = max(hi − p50, floor)`, `dn = max(p50 − lo, floor)`; return `(max(0, min(p50, p50 − q_dn·dn)), max(p50, p50 + q_up·up))`. Negative q values are allowed: the band edge then sits at p50 (the min/max clamp).

`rss_band`: `P = Σp50`; return `(max(0, P − sqrt(Σ(p50−lo)²)), P + sqrt(Σ(hi−p50)²))`. An empty sequence returns `(0.0, 0.0)`.

- [ ] **Step 1: Write the failing tests** in `tests/test_interval_calibration.py`. Helper `_hist(days, y, p50, lo, hi, start="2026-11-01")` builds the three dicts with constant hourly values.
  - `test_returns_none_below_min_days`: 9 days of history, `now` = day 10 00:00, gives `None`.
  - `test_pool_quantile_matches_numpy`: 12 days, y alternating 1.0/2.0 per day, p50 1.5, lo 1.0, hi 2.0 (hourly). Assert `cal.q_up_pool == pytest.approx(np.quantile(expected_s_up, 0.9))`, where `expected_s_up` is computed in the test from the block sums (y_blk ∈ {3, 6}, p50_blk 4.5, up 1.5 → s_up ∈ {−1, 1}).
  - `test_slot_shrink`: history where slot 18 alone has y = p50 + 2·up and the other slots y = p50. Assert `cal.q_up[18] == pytest.approx(0.5*2.0 + 0.5*cal.q_up_pool)` and `cal.q_up[0] == pytest.approx(0.5*0.0 + 0.5*cal.q_up_pool)`.
  - `test_sparse_slot_falls_back_to_pool`: `min_slot_samples=1000`, so every `q_up[k] == cal.q_up_pool`.
  - `test_incomplete_block_skipped`: delete one hour of `actuals` in an otherwise complete block. `n_blocks` drops by exactly 1.
  - `test_window_excludes_old_and_unfinished_blocks`: blocks ending after `now.floor("h")` or before `now − 28 d` do not count (`n_blocks` check).
  - `test_zero_half_width_no_inf`: hi == p50 == lo everywhere gives finite q values.
  - `test_degenerate_history_does_not_explode`: 12 days with y = p50 ± 0.5·up normally, but 15 % of blocks (deterministic: every 7th) have hi == p50 and y = p50 + 1.0 (kWh, block). Assert `cal.q_up_pool < INTERVAL_CAL_Q_WARN` and every `cal.q_up[k] < INTERVAL_CAL_Q_WARN`.
  - `test_calibrated_band_contains_p50` (parametrised): `(p50, lo, hi, q_up, q_dn)` ∈ {(2, 1, 3, 0.5, 0.5), (2, 3, 1, 0.5, 0.5) crossing, (2, 2, 2, 1, 1), (0.1, 0, 1, −0.5, 5)}. Assert `0 <= lo_c <= p50 <= hi_c`.
  - `test_calibrated_band_values`: `calibrated_band(4.5, 3.0, 6.0, 0.5, 0.8) == (pytest.approx(3.3), pytest.approx(5.25))`.
  - `test_calibrated_band_floor`: `calibrated_band(4.0, 3.0, 4.0, 2.0, 0.0)` → hi `== pytest.approx(4.0 + 2.0*0.2)` (floor 0.05·4 = 0.2), lo `== 4.0`.
  - `test_rss_band`: `rss_band([(2,1,4),(3,1,5)]) == (pytest.approx(5-np.sqrt(5)), pytest.approx(5+np.sqrt(8)))`; `rss_band([]) == (0.0, 0.0)`.
- [ ] **Step 2: Run** `/home/jovyan/my_envs/ha-energy-forecast/bin/python -m pytest tests/test_interval_calibration.py -v`. Expected: FAIL (ImportError).
- [ ] **Step 3: Implement** the module and constants as specified above.
- [ ] **Step 4: Run the new tests, then the full suite.** Expected: all pass.
- [ ] **Step 5: Commit** `git commit -m "feat(#121): block band calibration module"`.

### Task 2: Band history + override shift of P10/P90

**Files:**
- Modify: `apps/energy_forecast/energy_forecast.py`:
  - `initialize()` next to `self._pred_history` (~538): add `self._band_history: dict[Any, tuple[float, float]] = {}`.
  - `_load_pred_history` / `_save_pred_history` (~3319–3380): add the `"bands"` key.
  - The update flow: after the `predict_intervals(...)` call and the `tz_localize(None)` line (~2249–2265); at `_accumulate_pred_history` (~2268).
  - New module-level functions next to `_accumulate_pred_history` (~3779).
- Test: `tests/test_energy_forecast.py` (extend `TestAccumulatePredHistory` and the pred_history load/save class at ~2819; new `TestShiftIntervals`; `_FakeUpdateSensors` at ~4625), `tests/test_energy_forecast_capture.py`.

**Interfaces:**
- Produces:
  - `_accumulate_band_history(band_history: dict, intervals: pd.DataFrame | None, new_ts: set, now_ts: pd.Timestamp) -> dict`. It stores `(low_kwh, high_kwh)` only for timestamps in `new_ts` (the hours `_accumulate_pred_history` added in this same update), so point and band always come from the same forecast. It prunes with exactly pred_history's cutoff, `now_ts.floor("1h") − 30 days`. With `intervals is None` it returns the pruned input.
  - `_shift_intervals(intervals: pd.DataFrame, delta: pd.Series) -> pd.DataFrame`. Returns a copy with `low_kwh` / `high_kwh` plus delta, matched by timestamp, missing = 0, each floored at 0. Before matching it normalises both indices to tz-naive.
- Update flow: `new_ts = set(new_pred_history) - set(old_pred_history)`. Shift the intervals with `_override_delta` when both are non-None, *before* the band history accumulates them and before `_aggregate`.
- JSON: `"bands": {iso_ts: [lo, hi]}`. Load is keep-first, 30-day pruned and tolerant of a missing key (Review Focus 1).

- [ ] **Step 1: Write the failing tests:**
  - `test_band_history_stores_only_new_pred_hours`: `new_ts = {t1}`, intervals hold t1 and t2. Only t1 is stored, with `(low, high)`.
  - `test_band_history_keep_first`: an existing entry for t1 is not overwritten (t1 ∉ `new_ts`).
  - `test_band_history_none_intervals`: returns the input unchanged (pruned).
  - `test_band_history_prunes_30d`: an entry at `now_ts.floor("1h") − 30 d − 1 h` is dropped, one at `− 30 d` kept (same boundary as `_accumulate_pred_history`).
  - `test_published_output_identical_with_real_intervals` (in `tests/test_energy_forecast_capture.py`): a variant of `test_published_output_identical_with_flag_on` whose fake `predict_intervals` returns a real 48-row `low_kwh/high_kwh` frame; published `set_state` calls and `pred_history.json` (now including `"bands"`) are identical with capture on and off, and `"bands"` is non-empty.
  - `test_save_load_roundtrip_bands`: write via `_save_pred_history`, read via `_load_pred_history`. `app._band_history` equals the original (tuples).
  - `test_load_without_bands_key`: an old-format file gives `app._band_history == {}` and no warning logged.
  - `TestShiftIntervals::test_shift_applied_and_floored`: delta +1.0 at t1 and −5.0 at t2 gives high(t1) + 1, low(t2) = 0, other hours unchanged.
  - `TestShiftIntervals::test_tz_aware_delta_index_still_matches`: delta index tz-aware Europe/Zurich, intervals naive. The shift lands (Review Focus 5).
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement** the functions, `initialize()` field, load/save key and update-flow wiring per the Interfaces block. Add `self._band_history = {}` to `_FakeUpdateSensors.__init__` (tests/test_energy_forecast.py ~4625; used by the end-to-end and capture tests via `_predict_stub`), to `_FakeSelf`, and to every load/save test that sets `app._pred_history` (~2832–3050). The band accumulation call is inside the same try/except pattern as the accuracy metrics.
- [ ] **Step 4: Run the new tests, then the full suite.** `test_published_output_identical_with_flag_on` must still pass: the bands are stored with capture on or off.
- [ ] **Step 5: Commit** `git commit -m "feat(#121): store served P10/P90 per hour; shift bands by the DHW override delta"`.

### Task 3: Calibrated bands in `_aggregate`, flag, fit per update

**Files:**
- Modify: `apps/energy_forecast/energy_forecast.py`:
  - `_aggregate` (~3146): new kwarg `band_cal`.
  - New module-level `_calibrated_bands`, next to `_blend_today_totals` (~3728).
  - The update flow: fit the calibration just before the `self._aggregate(` call (~2380) and pass it in.
- Test: `tests/test_energy_forecast.py` (new `TestCalibratedBands`; extend `TestAggregate`).

**Interfaces:**
- Consumes: `BlockCalibration`, `fit_block_calibration`, `calibrated_band`, `rss_band` (Task 1); `self._band_history` (Task 2).
- Produces:
  - `_calibrated_bands(p_times, p_vals, iv_times, iv_low, iv_high, blended_actuals, today_np, tomorrow_np, now_np, cal: BlockCalibration) -> dict`. It returns exactly the shipped band keys: `next_3h_low/high`, `today_low/high`, `tomorrow_low/high`, `blocks_today_low/high`, `blocks_tomorrow_low/high` (block dicts keyed `"00_03"`…`"21_24"`), every value rounded to 3 dp.
  - `_aggregate(..., band_cal: BlockCalibration | None = None)` adds `result["bands"] = {"status": str, "shipped": dict | None, "calibrated": dict | None, "n_days": int | None, "q_up_pool": float | None, "q_dn_pool": float | None}`.
    - `status` is one of `"unavailable"` (intervals None), `"basis_pending"` (actuals not yet on target basis), `"warming_up"` (fit returned None: < 10 days of bands), `"error"` (fit or `_calibrated_bands` raised), `"shadow"`, `"live"`. On `"error"` the shipped bands are published and `calibrated` is None. `_aggregate` receives the pre-fit status via a second kwarg `band_status: str | None = None` (`"basis_pending"` / `"error"`), which overrides `"warming_up"` when `band_cal` is None.
    - `_calibrated_bands` is called inside try/except in `_aggregate` (warning log, status `"error"`).
    - With `"live"` (`INTERVAL_CALIBRATION_LIVE and band_cal`), the published top-level band keys take the calibrated values. Otherwise they keep the shipped ones.
  - Update flow: `band_cal = fit_block_calibration(self._pred_history, self._band_history, self._actuals_history, now_ts)` only when `self._actuals_on_target_basis`, else `None`. The fit sits in a try/except that logs a warning and sets `None`. One INFO log line per update: `Interval calibration: status=%s n_days=%s q_up_pool=%s q_dn_pool=%s`; a WARNING when `q_up_pool` or `q_dn_pool` > `INTERVAL_CAL_Q_WARN`.

**Rules for `_calibrated_bands`** (from `sim4.py`; "future part" = hours ≥ `now_np`):
- Tomorrow block (slot h): `calibrated_band(Σp50, Σlo, Σhi, q_up[h], q_dn[h])` over its 3 hours.
- Today block: the elapsed hours' actuals (same `_actual_sum` semantics as `_blend_today_totals`) plus `calibrated_band` of the block's future part with the slot's q. A fully elapsed block gives actual sum on both sides. A fully future block is calibrated as a tomorrow block.
- `tomorrow_low/high`: `rss_band` of the 8 calibrated tomorrow blocks.
- `today_low/high`: elapsed actuals plus `rss_band` of today's calibrated future parts.
- `next_3h_low/high`: `calibrated_band` of the sums over `[now, now+3h)` with `q_up_pool` / `q_dn_pool`.

- [ ] **Step 1: Write the failing tests.** Build a `BlockCalibration` by hand, with all slot q = 0.5 except `q_up[18] = 1.0`, and use 48 h of constant predictions p50 = 1, lo = 0.5, hi = 2.0:
  - `test_tomorrow_block_values`: slot 00 gives `(3 − 0.5·1.5, 3 + 0.5·3) = (2.25, 4.5)`; slot 18 high gives `3 + 1.0·3 = 6.0`.
  - `test_tomorrow_total_is_rss`: `tomorrow_high == pytest.approx(24 + sqrt(7·1.5² + 3.0²), abs=1e-3)`.
  - `test_partial_today_block`: now = 10:00 with actuals 9:00 = 4.0. Block `"09_12"` low = `4.0 + (2 − 0.5·1.0) = 5.5`.
  - `test_elapsed_block_equals_actuals`: same as the existing `TestIntervalBlend` case. Both bounds equal the actual sum.
  - `test_band_order_holds_everywhere`: every key of `bands["calibrated"]` gives low ≤ point ≤ high, with the point taken from the same `_aggregate` result (shipped bands are not checked: their lo can exceed the point).
  - `TestAggregate::test_status_unavailable_without_intervals` (Review Focus 4), `test_status_warming_up_without_cal`, `test_shadow_publishes_shipped` (flag False: top-level bands == `bands["shipped"]` and differ from `bands["calibrated"]`), `test_live_publishes_calibrated` (`monkeypatch.setattr(ef_mod, "INTERVAL_CALIBRATION_LIVE", True)` — the module imports const by name, so patching `const` has no effect: top-level == `bands["calibrated"]`), `test_status_error_publishes_shipped` (patch `_calibrated_bands` to raise: status `"error"`, top-level == shipped), `test_status_basis_pending`.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement** `_calibrated_bands`, the `_aggregate` kwarg and status logic, and the update-flow fit and log.
- [ ] **Step 4: Run the new tests, then the full suite.**
- [ ] **Step 5: Commit** `git commit -m "feat(#121): calibrated block/day bands in shadow (INTERVAL_CALIBRATION_LIVE off)"`.

### Task 4: Bands in the predict capture

**Files:**
- Modify: `apps/energy_forecast/energy_forecast.py` `_write_predict_capture` (~297): add `"bands": aggregated.get("bands")` to `payload`.
- Test: `tests/test_energy_forecast_capture.py`

- [ ] **Step 1: Write the failing test** `test_predict_capture_records_bands`. Use `_predict_stub(... capture_on=True)` and `_load_predict()`. Assert `"bands" in payload` and `payload["bands"]["status"] in {"unavailable", "warming_up", "shadow", "live"}`.
- [ ] **Step 2: Run it.** Expected: FAIL (KeyError).
- [ ] **Step 3: Implement** the one-line payload addition.
- [ ] **Step 4: Run the capture tests, then the full suite.**
- [ ] **Step 5: Commit** `git commit -m "feat(#121): record shipped and calibrated bands in predict captures"`.

### Task 5: Shadow scorer and pre-registered verdict

**Files:**
- Create: `backtest/interval_shadow.py`
- Modify: `backtest/README.md` (new section "#121 interval shadow", which quotes the rule below)
- Test: `tests/test_backtest_interval_shadow.py` (synthetic rows, no captures)

**Interfaces:**
- `collect(root: Path, since: pd.Timestamp) -> pd.DataFrame`, one row per (capture run, block). Columns: `run_day`, `run_hour` ∈ {6, 18}, `block_start`, `p50` (from `published_predictions`), `lo_s`, `hi_s`, `lo_c`, `hi_c`.
  - Runs: per local day, the first predict capture with `now_local.hour >= 6`, and the first with `>= 18`.
  - Blocks: tomorrow's 8 blocks and today's blocks that start after `now_local`.
  - Skipped: captures whose `bands` is missing or whose `status` ∉ {"shadow", "live"} (so `warming_up`, `basis_pending`, `error`, `unavailable` never count).
  - Tomorrow's blocks are scored from both the 06 h and the 18 h run; these are correlated samples, which is accepted (same as the EM decision rule).
  - Loads via `capture.list_captures` / `capture.load_capture`.
- `load_actuals(pred_history_path: Path) -> pd.Series`: the `"actuals"` dict of `pred_history.json` (target basis, current, same series the fit uses), naive hourly index. Not the retrain-capture `energy_df`, which lags up to a week (weekly retrain).
- `score_shadow(rows: pd.DataFrame, actuals: pd.Series) -> dict`. Rows whose block has fewer than 3 actual hours are dropped first. `n_days` = distinct `run_day` values that still have scored rows. Weekly buckets are ISO weeks of `block_start`. Gives `n_days` plus, per side `s` (shipped) and `c` (calibrated): `cover`, `below`, `above`, `width`, `pin10`, `pin90`, `IS` (the interval score `width + 10·max(lo−y, 0) + 10·max(y−hi, 0)`, mean), and `max_week_above_c` (the highest calendar-week P90 exceedance of the calibrated side). It also reports daily `tomorrow_low/high` coverage for both sides, as a report only.
- `verdict(res: dict) -> str`, pre-registered:
  - `INCONCLUSIVE` if `n_days < 14`.
  - `PASS` if all hold: `IS_c ≤ 0.9·IS_s`, `above_c ≤ 0.15`, `below_c ≤ 0.20`, `max_week_above_c ≤ 0.25 (over ISO weeks with ≥ 4 scored run days; amended 2026-12-02 before any shadow data)`.
  - Otherwise `FAIL`.
- CLI `python -m backtest.interval_shadow data/captures --pred-history data/pred_history.json --since YYYY-MM-DD` prints the table and the verdict. Read-only, no HA contact, no credentials; needs the live env (unpickles captures).

- [ ] **Step 1: Write the failing tests:** `test_verdict_inconclusive_below_14_days`, `test_verdict_pass`, `test_verdict_fail_on_above` (above_c = 0.16), `test_verdict_fail_on_week` (one week at 0.30), `test_score_interval_score_formula` (3 hand-made rows with known IS), `test_collect_picks_first_capture_after_6_and_18` (fake capture dir written with `capture.write_capture`), `test_collect_skips_non_shadow_status`, `test_n_days_counts_only_scored_days` (a run day whose blocks have no actuals yet does not count), `test_load_actuals_from_pred_history`.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement** the module and the README section.
- [ ] **Step 4: Run the new tests, then the full suite.**
- [ ] **Step 5: Commit** `git commit -m "feat(#121): interval shadow scorer with pre-registered verdict"`.

### Task 6: Docs, PM check, merge to the train

- [ ] **Step 1:** CHANGELOG `[Unreleased]` via the `/changelog` skill (main agent).
  - Added: calibrated bands computed in shadow and recorded in captures.
  - **BEHAVIOUR:** P10/P90 now carry the DHW override delta at override hours.
  - Bands feature: say published values are otherwise unchanged.
- [ ] **Step 2:** ROADMAP #121 status line: "phase 1 implemented, on train/next <sha>; shadow verdict after ≥ 14 days with status `shadow` (≈ deploy + 26 days: ~11-day warm-up until 10 days of bands are stored)".
- [ ] **Step 3:** MEMORY: update `memory/project_121_interval_recalibration_2026_12_02.md` and the `MEMORY.md` line.
- [ ] **Step 4:** PM wiring (global CLAUDE.md Scheduling rule):
  - `~/.claude/pm/policy.md` §8: allow-list entry for `python -m backtest.interval_shadow data/captures --pred-history data/pred_history.json --since <deploy date>` — read-only, no credentials, live env (`/home/jovyan/my_envs/ha-energy-forecast-live`), run from the main checkout (`data/` and the untracked `scripts/pull_ha_data.py` exist only there), after `scripts/pull_ha_data.py`.
  - `~/.claude/skills/pm/SKILL.md`: one line naming the check and its command.
  - `~/.claude/pm/checks/ha-energy-forecast.md`: dated row "#121 interval shadow verdict", due **deploy date + 26 days**; INCONCLUSIVE → re-run weekly; PASS → owner decides P90 level (0.90 or higher) and the flip window; FAIL → stop, report.
- [ ] **Step 5:** Commit the docs. Merge `--no-ff` into `train/next` from `.worktrees/train`. Run the full suite there and `git push origin train/next`.

## After this plan (not part of it)

- **Deploy:** rides the next `/pm evening` train. The override shift makes it forecast-band-changing, so not in the same window as a #120 flip or a cold-bias fix.
- **Flip (phase 2):** a separate small branch sets `INTERVAL_CALIBRATION_LIVE = True` (optionally a different `INTERVAL_CAL_LEVEL` for the upper side), in its own deploy window, only after a PASS verdict and the owner's P90-level decision.
- **Not done here:** the hourly band (recalibration gains ~2 %, so it stays as shipped); ha-energy-manager needs no change (same sensors).
