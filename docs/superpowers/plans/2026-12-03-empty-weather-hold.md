# Weather Outage — Reuse the Last Good Weather Frame — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** When neither SRG nor Open-Meteo returns a usable forecast, the hourly update runs on the last good weather frame instead of training-median weather. Only when no usable frame exists does it fall back to the median path, and then it keeps those predictions out of the accuracy history.

**Architecture:** Two pure functions decide which frame to use. `weather.forecast_covers()` checks coverage. `energy_forecast._select_forecast_frame()` picks `fresh` / `cached` / `degraded`. `_update_sensors()` calls them right after the fetch and otherwise runs its normal pipeline, so actuals, day labels, `next_1h`/`next_3h`, thermal pressure, MAE and anomaly sensors stay live. State lives in plain attributes read with `getattr` defaults, so the existing test fakes (plain objects, not subclasses) keep working. There are no new methods on `EnergyForecast`.

**Tech Stack:** Python 3.13, pandas, pytest; AppDaemon app `apps/energy_forecast/`.

**Spec:** owner request 2026-12-03 (after the 12-02 network outage), revised after the independent plan review the same day. Evidence: predict capture `20261202T210124052155Z` (21:01Z). Both providers failed, `forecast_df` had 0 rows, and the model computed less than a third of the total forecast an hour earlier for tomorrow. `weather.fetch_open_meteo()` returns a typed empty frame on failure by design; this plan changes what the app does with it, not the fetch.

**Base branch:** `dev`. Branch `fix/weather-outage-cached-frame`, own worktree `.worktrees/weather-outage`. **Another agent edits the gitignored `scripts/` in the main tree: don't touch the main tree or `scripts/`, and run test suites only when no other pytest is running.** No config key, service or sensor change, so v1.0 compatibility is unaffected. Rides the train.

## Global Constraints

- `const.py`: `WEATHER_CACHE_MAX_H = 24`.
- `weather.forecast_covers(df, start, end) -> bool`: True iff `df` has a `timestamp` column, a row at or after `start`, and `max(timestamp) >= end` (naive local). A frame without the column, an empty frame and Open-Meteo's past tail alone → False.
- Required coverage at `now_local`: `start = now_local.floor("h")`, `end = now_local.normalize() + 1 day + 23 h` (through the last hour of tomorrow, which the tomorrow sensors need). Live SRG frames reach about +97 h (capture 12-02: 170 rows including the 72 h past tail), so a good frame always passes.
- `_select_forecast_frame(new_df, last_df, last_at, now_aware, now_local) -> tuple[pd.DataFrame, str]`:
  - `new_df` covers → `(new_df, "fresh")`;
  - else `last_df` is not None, covers, and `now_aware - last_at < 24 h` (tz-aware, so DST days count real hours) → `(last_df, "cached")`;
  - else → `(new_df, "degraded")`.
- `now_aware = pd.Timestamp.now(tz=self._timezone)`, computed at the check; `now_local = now_aware.tz_localize(None)`.
- Attributes set on `self` (initialised in `initialize()` next to `_cached_forecast_df`, `energy_forecast.py:~556`; read everywhere with `getattr(self, name, default)`):
  - `_last_good_weather_df` / `_last_good_weather_at` (None): set to the fresh frame and `now_aware` **after `self._publish(aggregated)` succeeds** (~2471), only in `fresh` mode.
  - `_weather_outage_warned` (False): reset to False on `fresh`.
- Logging (one WARNING per outage, INFO for the following hours; this keeps `test_update_sensors_repeat_call_downgrades_escalation_to_info` passing):
  - `cached`: `"No usable weather forecast (source %s) — reusing the frame fetched at %s"`.
  - `degraded`: `"No usable weather forecast (source %s) and no recent frame to reuse — weather imputed from training medians; this hour is kept out of the accuracy history"`.
- `cached` mode: the capture's `weather_source` is `"cached"`. `degraded` mode: the frame's own tag is kept.
- `degraded` mode skips `_accumulate_pred_history` and `_accumulate_band_history` (~2276–2283) for that hour: median-weather predictions must not inflate live MAE or trigger an adaptive retrain. Everything else runs as today.
- SRG works but Open-Meteo fails: `_supplement_from_open_meteo` returns the SRG frame without past tail and cloud/radiation. It covers, so the mode is `fresh`, as today.
- Restart during an outage: `_last_good_weather_df` is in memory only, so the first update takes `degraded`, as today. Persisting the frame is out of scope.
- Existing tests: they must pass unchanged, except a test that asserts pred/band-history writes from an empty-frame run. Such a test gets a covering frame and a ledger `Ruling:` line. Any other needed edit means the design is wrong: stop and rule.
- Full suite after every change: `/home/jovyan/my_envs/ha-energy-forecast/bin/python -m pytest tests/ -q -p no:cacheprovider --no-cov` (≈ 5 min alone).

## Review Focus

1. **Outage across midnight:** a frame fetched at 20:00 still covers through tomorrow 23:00 at 00:01, so `cached` holds (Task 2 test).
2. **Outage longer than 24 h, or a cache that no longer covers tomorrow:** `degraded`, with pred history untouched (Task 2 tests).
3. **predict/publish raises after a fresh fetch:** `_last_good_weather_*` is not updated (Task 2 test).
4. **Frame with only the current hour, or a frame without a `timestamp` column (SRG with an empty `hours` list):** not covering (Task 1 tests).
5. **DST night:** the age is computed on tz-aware timestamps (Task 1/2 `_select_forecast_frame` boundary test at 24 h).

---

### Task 1: Pure selection functions

**Files:**
- Modify: `apps/energy_forecast/weather.py` (next to `_tag_source`), `apps/energy_forecast/const.py`, `apps/energy_forecast/energy_forecast.py` (module-level helper near the other `_`-functions)
- Test: `tests/test_weather.py`, `tests/test_energy_forecast.py` (new class `TestSelectForecastFrame`)

**Interfaces:**
- Produces: `weather.forecast_covers(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> bool`; `const.WEATHER_CACHE_MAX_H = 24`; `energy_forecast._select_forecast_frame(new_df: pd.DataFrame, last_df: pd.DataFrame | None, last_at: pd.Timestamp | None, now_aware: pd.Timestamp, now_local: pd.Timestamp) -> tuple[pd.DataFrame, str]`.

- [ ] **Step 1: Failing tests.** Helper `_frame(first, periods)` builds a naive hourly frame with the weather columns. `NOW_L = pd.Timestamp("2026-12-02 22:01")`, `NOW_A = NOW_L.tz_localize("Europe/Zurich")`, `END = pd.Timestamp("2026-12-03 23:00")`.
  - `test_covers_false_for_empty_and_missing_column`: `pd.DataFrame(columns=["timestamp"])` and `pd.DataFrame()` → False.
  - `test_covers_false_for_past_tail_only`: `_frame("2026-11-29 22:00", 72)` → False.
  - `test_covers_false_for_current_hour_only`: `_frame("2026-12-02 22:00", 1)` → False.
  - `test_covers_true_through_end_of_tomorrow`: `_frame("2026-11-29 22:00", 170)` → True.
  - `test_select_fresh` / `test_select_cached_within_24h` (last_at = NOW_A − 23 h, last covers) / `test_select_degraded_after_24h` (NOW_A − 24 h) / `test_select_degraded_when_cache_too_short` (last frame ends 2026-12-03 12:00) / `test_select_degraded_without_cache` → modes `fresh` / `cached` / `degraded` / `degraded` / `degraded`, and the returned frame is the expected object (`is`).
  - `test_select_age_uses_real_hours_on_dst_day`: NOW_A = `2026-10-25 20:00 Europe/Zurich`, last_at = `2026-10-24 21:00 Europe/Zurich` (23 h on the clock, 24 h real because of the 10-25 fall-back hour → `degraded`); last_at + 1 h (23 h real) → `cached`.
- [ ] **Step 2:** run the new tests → FAIL (missing functions).
- [ ] **Step 3:** implement.
- [ ] **Step 4:** full suite → PASS.
- [ ] **Step 5:** commit `fix(weather): coverage check and frame selection for weather outages`.

### Task 2: Use it in `_update_sensors`

**Files:**
- Modify: `apps/energy_forecast/energy_forecast.py` (`initialize` ~556; `_update_sensors` after `drop_dst_duplicates` ~1991, history accumulation ~2276, after `self._publish` ~2471)
- Test: `tests/test_energy_forecast.py` (class with `_patch_update_sensors_deps` / `_FakeUpdateSensors`, ~5028–5380)

**Interfaces:**
- Consumes: Task 1's functions and constant.

- [ ] **Step 1: Failing tests.** Freeze the clock with `monkeypatch.setattr(pd.Timestamp, "now", staticmethod(lambda tz=None: pd.Timestamp("2026-12-02 22:01", tz=tz)))` (a naive Timestamp built with `tz=` is local). Patch `weather_mod.fetch_forecast` as needed. The good frame is a naive 170-row hourly frame from `2026-11-29 22:00` with the `srg_like` columns (~5325).
  - `test_outage_reuses_last_good_frame`: `stub._last_good_weather_df = good`, `_last_good_weather_at = now − 1 h`, empty fetch → `stub._cached_forecast_df is good`; capture/regime log written (publish happened); WARNING contains `"reusing the frame fetched at"`.
  - `test_outage_reuse_crosses_midnight`: clock `2026-12-03 00:01`, frame fetched `2026-12-02 20:00` covering through `2026-12-04 23:00` → `cached`.
  - `test_outage_without_cache_is_degraded_and_skips_history`: no attributes, empty fetch → publish still happens; `stub._pred_history == {}` and `stub._band_history == {}` afterwards; WARNING contains `"kept out of the accuracy history"`.
  - `test_outage_warning_once_then_info`: two empty-fetch calls → exactly one WARNING with `"No usable weather forecast"` across both.
  - `test_fresh_frame_sets_last_good_after_publish`: good fetch → `stub._last_good_weather_df is` the fetched frame (after strip), `_last_good_weather_at == now_aware`, `_weather_outage_warned is False`.
  - `test_publish_failure_does_not_mark_frame_good`: good fetch, `stub._publish` raises → exception propagates (as today) and `getattr(stub, "_last_good_weather_df", None) is None`.
- [ ] **Step 2:** run them → FAIL.
- [ ] **Step 3:** implement per Global Constraints.
- [ ] **Step 4:** full suite → PASS; existing tests unchanged (see Global Constraints for the one allowed exception).
- [ ] **Step 5:** commit `fix(update): reuse the last good weather frame during provider outages`.

### Task 3: Docs and train

- [ ] `/changelog`, `[Unreleased]` → `### Fixed`, files `apps/energy_forecast/energy_forecast.py`, `weather.py`. During a weather-provider outage the forecast now reuses the last good weather forecast (up to 24 h, as long as it covers tomorrow). Before, it was built from median weather (12-02: tomorrow less than a third of the earlier forecast). Without such a frame the median path runs as before but is kept out of the accuracy history.
- [ ] ROADMAP line with this plan's path; memory note in `memory/project_deploy_history.md` + `MEMORY.md` (main tree's gitignored memory files only; no `scripts/`).
- [ ] Final independent review of the branch; merge `--no-ff` into `train/next` from the train worktree, full suite there (alone), `git push origin train/next`.
- [ ] PM check (`~/.claude/pm/checks/ha-energy-forecast.md`), trigger-gated on the next real provider outage:
  - **pass:** the WARNING `reusing the frame fetched at` appears and today/tomorrow sensors stay plausible (no drop of more than 30 %).
  - **fail:** a median-weather forecast is published while a frame less than 24 h old exists.
