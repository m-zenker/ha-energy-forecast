# Empty Weather Forecast — Hold the Last Good Forecast — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** When neither SRG nor Open-Meteo returns forecast hours, the hourly update keeps the forecast already published instead of publishing one built from training-median weather.

**Architecture:** A pure check `weather.has_forecast_hours()` decides whether the fetched frame covers the current hour or later. `_update_sensors()` returns early, before anything is published, cached or logged, while a hold is allowed: there was a good forecast less than `WEATHER_HOLD_MAX_H` hours ago on the same local date. Otherwise it keeps today's behaviour (median imputation), so a long outage or a new day still gets fresh day labels.

**Tech Stack:** Python 3.13, pandas, pytest; AppDaemon app `apps/energy_forecast/`.

**Spec:** owner request 2026-12-03 (session after the 12-02 network outage). Evidence: predict capture `20261202T210124052155Z` (21:01Z). Both providers failed, `forecast_df` had 0 rows, the model computed tomorrow = 9.47 kWh against 33.81 an hour earlier. HA probably didn't receive it only because HA was unreachable too. `weather.fetch_open_meteo()` returns a typed empty frame on failure by design ("weather features will be imputed from training medians"); this plan changes what the app does with that frame, not the fetch.

**Base branch:** `dev`. Branch `fix/empty-weather-hold`. Behaviour change limited to provider outages; no config key, service or sensor change, so it doesn't affect v1.0 compatibility. Rides the train.

## Global Constraints

- `WEATHER_HOLD_MAX_H = 6` in `apps/energy_forecast/const.py`.
- "Forecast hours" = at least one row with `timestamp >= now_local.floor("h")` after `_strip_tz` / `drop_dst_duplicates` (naive local). Open-Meteo's past tail (`past_days=3`) alone does not count.
- Hold only if `self._last_weather_ok_at` is set, `now_local - last < 6 h` **and** `last.date() == now_local.date()`. After midnight, stale "today/tomorrow" values would carry the wrong day, so the median path is better there.
- During a hold, `_update_sensors()` returns before: sensor publish, `_cached_forecast_df` and the other `_cached_*`, `pred_history`, regime log and predict capture. Nothing is written for that hour.
- `self._last_weather_ok_at` is set to `now_local` whenever the frame has forecast hours. It is initialised to `None` next to `_cached_forecast_df` (`energy_forecast.py:~556`). Test fakes without the attribute must behave as `None` (`getattr(self, "_last_weather_ok_at", None)`), so the existing empty-frame tests keep publishing.
- Log lines (WARNING, one per update):
  - hold: `"No weather forecast hours (source %s) — keeping the forecast published at %s"`
  - fallthrough: `"No weather forecast hours (source %s) and no forecast to keep (last good %s) — publishing with weather imputed from training medians"`
- Full suite after every change: `/home/jovyan/my_envs/ha-energy-forecast/bin/python -m pytest tests/ -q`. Run it alone (parallel LightGBM suites oversubscribe the 4 cores).

## Review Focus

1. **Outage across midnight**: the last good forecast is at 23:30 and the update runs at 00:01 → no hold, median path publishes (pinned in Task 2).
2. **Long outage**: last good forecast 7 h ago → median path, not an endless hold (pinned in Task 2).
3. **Frame with only Open-Meteo's past tail** (rows before now, none after) counts as empty (pinned in Task 1).
4. **The update right after a retrain** (`after_retrain=True`) during an outage holds too. The new model's forecast waits for the next good update, which is acceptable (pinned in Task 2).
5. **The first update after an AppDaemon restart during an outage**: there is no last good forecast in memory, so it takes the median path as today; the restored HA states stay until then. Covered by the existing `test_update_sensors_writes_one_regime_log_line` (empty frame, no attribute → publishes).

---

### Task 1: `has_forecast_hours`

**Files:**
- Modify: `apps/energy_forecast/weather.py` (next to `_tag_source`)
- Test: `tests/test_weather.py`

**Interfaces:**
- Produces: `weather.has_forecast_hours(forecast_df: pd.DataFrame, now_local: pd.Timestamp) -> bool` (naive local timestamps in, no I/O).

- [ ] **Step 1: Failing tests** (class `TestHasForecastHours`)

```python
NOW = pd.Timestamp("2026-12-02 22:01")

def test_empty_frame_has_no_forecast_hours():
    assert not weather.has_forecast_hours(pd.DataFrame(columns=["timestamp"]), NOW)

def test_past_tail_only_has_no_forecast_hours():
    df = pd.DataFrame({"timestamp": pd.date_range("2026-11-29 22:00", "2026-12-02 21:00", freq="h")})
    assert not weather.has_forecast_hours(df, NOW)

def test_current_hour_counts_as_forecast_hour():
    df = pd.DataFrame({"timestamp": pd.date_range("2026-12-02 22:00", periods=1, freq="h")})
    assert weather.has_forecast_hours(df, NOW)
```

- [ ] **Step 2:** `pytest tests/test_weather.py -k HasForecastHours` → FAIL (`AttributeError: has_forecast_hours`).
- [ ] **Step 3:** implement (`pd.to_datetime(df["timestamp"]) >= now_local.floor("h")`, `.any()`; missing column or empty → `False`).
- [ ] **Step 4:** full suite → PASS.
- [ ] **Step 5:** commit `fix(weather): has_forecast_hours check for empty forecast frames`.

### Task 2: Hold the last good forecast in `_update_sensors`

**Files:**
- Modify: `apps/energy_forecast/const.py`, `apps/energy_forecast/energy_forecast.py` (`__init__` ~556, `_update_sensors` right after `drop_dst_duplicates`, ~1991)
- Test: `tests/test_energy_forecast.py`, class with `_patch_update_sensors_deps` / `_FakeUpdateSensors` (~5028–5250)

**Interfaces:**
- Consumes: `weather.has_forecast_hours` (Task 1).
- Produces: `const.WEATHER_HOLD_MAX_H = 6`; attribute `EnergyForecast._last_weather_ok_at: pd.Timestamp | None`; method `EnergyForecast._may_hold_forecast(self, now_local: pd.Timestamp) -> bool`.

- [ ] **Step 1: Failing tests.** Freeze the clock with `monkeypatch.setattr(pd.Timestamp, "now", staticmethod(lambda tz=None: pd.Timestamp("2026-12-02 22:01", tz=tz)))`. "Published" = one regime-log line, as `test_update_sensors_writes_one_regime_log_line`; "held" = zero lines **and** `pred_history.json` not written.
  - `test_empty_weather_holds_recent_forecast` — `fake._last_weather_ok_at = 2026-12-02 21:01`, empty frame → held; WARNING contains `"keeping the forecast published at"`; `fake._cached_forecast_df` unchanged (sentinel object).
  - `test_empty_weather_publishes_after_hold_expires` — last good `2026-12-02 15:00` (7 h) → published; WARNING contains `"imputed from training medians"`.
  - `test_empty_weather_publishes_on_new_local_day` — clock `2026-12-03 00:01`, last good `2026-12-02 23:30` → published.
  - `test_empty_weather_holds_after_retrain` — as the first test with `after_retrain=True` → held.
  - `test_forecast_hours_set_last_weather_ok` — a naive 48-row hourly frame from `2026-12-02 22:00` with the `srg_like` columns of the test at ~5325 → `fake._last_weather_ok_at == pd.Timestamp("2026-12-02 22:01")`.
  - `test_may_hold_forecast_boundaries` — unit test on `_may_hold_forecast`: `None` → False; 5 h 59 min same day → True; 6 h → False; previous date → False.
- [ ] **Step 2:** run the new tests → FAIL (no hold; attribute missing).
- [ ] **Step 3:** implement per Global Constraints. The check runs before the actuals fetch, so a held hour costs no HA calls.
- [ ] **Step 4:** full suite → PASS. The existing empty-frame tests (`test_update_sensors_writes_one_regime_log_line`, `tests/test_energy_forecast_capture.py` `_fc` stubs) must pass **unchanged**; if one needs editing, stop: the `getattr` default is wrong.
- [ ] **Step 5:** commit `fix(update): keep the last good forecast when no weather forecast hours arrive`.

### Task 3: Docs and train

- [ ] `/changelog`: `[Unreleased]` → `### Fixed` entry on `energy_forecast.py` / `weather.py`: during a weather-provider outage the last forecast is kept for up to 6 h on the same day; before, a forecast from median weather was published (12-02: tomorrow 9.5 kWh instead of ~34).
- [ ] ROADMAP: one line under the robustness/bug list, with this plan's path; memory note in `memory/project_deploy_history.md` + `MEMORY.md` line.
- [ ] Merge `--no-ff` into `train/next` from the train worktree, full suite there (alone), `git push origin train/next`.
- [ ] Post-deploy check (PM queue, `~/.claude/pm/checks/ha-energy-forecast.md`) after the first real provider outage: the WARNING `keeping the forecast published at` appears, today/tomorrow sensors keep their last values during the outage, and the first good update afterwards publishes normally. Trigger-gated (no outage → stays open).
