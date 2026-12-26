# Lag-NaN warning threshold Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The `lag_Nh has X/48 NaN values` WARNING fires only on a real gap in `recent_actuals`, not on the NaN count the 48-hour horizon makes unavoidable.

**Architecture:** `_add_lag_and_rolling_prediction` (`apps/energy_forecast/model.py`) computes `structural = max(0, len(future_df) - lag)` (rows whose lag target lies at or after the current hour) and `excess = nan_count - structural`, and warns only when `excess > 0.5 * (len(future_df) - structural)`: the old 50% rule applied to the non-structural rows. For lags >= 48 (structural 0) this is identical to today; only lag_24h changes (warns above 12 excess hours instead of at 1). The once-per-distinct-count rate limit from `fix/lag-nan-warning-rate-limit` stays as a second guard. Log-only: no feature, prediction or model change.

**Tech Stack:** Python 3.13, pandas, pytest (env `/home/jovyan/my_envs/ha-energy-forecast`).

**Spec:** none; owner request 2026-12-21 (follow-up to the 06:00 legionella candidate-walk log noise). Evidence: add-on log shows `lag_24h has 25/48 NaN values` on every predict; `lag_168h`/`lag_336h` never warn.

## Global Constraints

- Branch cut from `train/next` (depends on the unshipped `_LAG_NAN_LAST_WARNED` rate limit, merge 61de32e); merge back with `--no-ff`; never touch `dev`/`main`.
- Run the full suite through `/home/jovyan/my_envs/ha-energy-forecast/bin/python -m pytest tests/ -q --no-cov`, one suite at a time.
- Log-only change: the `lag_*` columns must be byte-identical before and after (NaNs stay NaN, filled later from training medians).
- hef is a public repo: no credentials, no private data in code, tests or docs.
- CHANGELOG: edit the existing lag-NaN bullet under `[Unreleased]` / `### Changed` in place (no second bullet).
- No new noise: warning behaviour for lags >= 48 must be unchanged (plan review 2026-12-21: excluded ranges drop rows from `recent_actuals`, so a tighter threshold would warn hourly while a gap slides through the lag windows).

## Review Focus

- Live case, horizon 48, lag 24, one missing past hour (25/48): silent.
- Real gap at lag 24 (missing >= 13 recent hours): warns once per distinct count (12 silent, 13 warns).
- Lags 48/72/168/336 (structural 0): behaviour identical to the old rule (warn only above 24 NaN), so no new warnings from excluded-range gaps.
- Short horizon (12 rows, complete actuals): structural `max(0, 12 - lag)` is 0 for lag >= 12; no warning, no exception.
- `recent_actuals` None/empty: early return, no warning (unchanged).
- Rate limit holds: identical real gap warns once, changed count warns again.
- Lag columns unchanged: this change must not alter any `lag_*` value.

---

### Task 1: Structural-NaN-aware warning

**Files:**
- Modify: `apps/energy_forecast/model.py` (condition and message at ~line 2336-2352; fix the stale "lag < 48h" comment above it)
- Test: `tests/test_model.py` (extend `TestLagNanWarningRateLimit`)
- Modify: `CHANGELOG.md`

**Interfaces:**
- Consumes: `_add_lag_and_rolling_prediction(future_df, recent_actuals) -> pd.DataFrame`; `_LAG_NAN_LAST_WARNED: dict[int, tuple[int, int]]` keyed by lag, value `(nan_count, len(future_df))` (unchanged).
- Produces: no new public names, no signature changes.

- [ ] **Step 1: Write the failing tests.**
  - Add an autouse fixture in `TestLagNanWarningRateLimit` that calls `m._LAG_NAN_LAST_WARNED.clear()` before and after each test (module-global state; prevents order dependence and leakage to other files). The two existing tests keep their own `.clear()` calls and must pass unchanged.
  - Add helper `_call_gap(missing_hours: int, n_future: int = 48)`: `start = pd.Timestamp("2026-12-21 06:00")`; actuals = 400 contiguous hourly rows, `timestamp = pd.date_range(end=start - pd.Timedelta(hours=1 + missing_hours), periods=400, freq="h")`, `gross_kwh = float(range index)` (distinct values); `future = DataFrame({"timestamp": pd.date_range(start, periods=n_future, freq="h")})`; returns `m._add_lag_and_rolling_prediction(future, actuals)`. With `missing_hours = N` (N <= 24) lag_24h and lag_48h each have N excess NaN; lag_72h/168h/336h have 0.
  - Tests (filter caplog WARNINGs to messages containing the lag name, e.g. `"lag_24h"`):
    - `test_one_missing_hour_is_silent`: `_call_gap(1)` -> no warning at all.
    - `test_gap_at_threshold_silent_above_warns`: `_call_gap(12)` -> no `lag_24h` warning; `_call_gap(13)` -> exactly one `lag_24h` warning.
    - `test_real_gap_warns_once`: `_call_gap(24)` x3 -> exactly one `lag_24h` warning and one `lag_48h` warning (membership by name, not total count).
    - `test_lag_48_gap_below_old_threshold_silent`: `_call_gap(20)` -> no `lag_48h` warning (excess 20 <= 24, identical to old rule) but a `lag_24h` warning.
    - `test_short_horizon_no_warning_no_negative`: `_call_gap(0, n_future=12)` -> no warnings, no exception.
    - `test_lag_columns_unchanged`: for `_call_gap(5)`, `lag_24h` equals `actuals.reindex(timestamp - 24h)` computed independently in the test (assert with `np.testing.assert_array_equal` treating NaN equal).
- [ ] **Step 2: Run to verify fail:** `pytest tests/test_model.py -k LagNan -q --no-cov` -> `one_missing_hour`, `gap_at_threshold`, `lag_48_gap_below_old_threshold` fail against the current 50%-of-horizon rule only where behaviour differs (`one_missing_hour`, `gap_at_threshold`); others may already pass. Record which failed.
- [ ] **Step 3: Implement** in `_add_lag_and_rolling_prediction`: inside the existing `if lag >= 24:` block compute `n = len(future_df)`, `structural = max(0, n - lag)`, `excess = nan_count - structural`; condition `excess > 0.5 * (n - structural)` and the existing `_LAG_NAN_LAST_WARNED.get(lag) != (nan_count, n)` guard. Message: `"lag_%dh has %d/%d NaN values (%d expected from the horizon) — recent_actuals is missing %d hour(s) of history; these will be filled with training medians."` Replace the stale comment with one explaining structural NaN.
- [ ] **Step 4: Verify:** `pytest tests/test_model.py -k LagNan -q --no-cov` all pass; `pytest tests/test_model.py -q --no-cov` all pass.
- [ ] **Step 5: CHANGELOG:** edit the existing lag-NaN bullet in place: the warning now ignores the NaNs the 48 h horizon makes unavoidable for `lag_24h` (24 of 48) and fires only when more than half the remaining rows are missing; still once per distinct count; log-only. No test-count claims.
- [ ] **Step 6: Full suite** in the worktree (`pytest tests/ -q --no-cov`), commit `fix(model): warn on lag NaN only above the structural count` (re-add and recommit if the ruff hook rewrites files), `git branch --show-current` must print `fix/lag-nan-threshold`.

### Task 2: Merge to train and bookkeeping

- [ ] **Step 1:** `git -C /home/jovyan/work/ha-energy-forecast/.worktrees/train merge --no-ff fix/lag-nan-threshold` (CHANGELOG `[Unreleased]` conflict: keep both, newest first; other conflicts: stop and ask).
- [ ] **Step 2:** full suite in `.worktrees/train`; green required.
- [ ] **Step 3:** plain `git push origin train/next` and push the branch; no tag, no deploy.
- [ ] **Step 4:** update hef `MEMORY.md` (train line) and the `~/.claude/pm/checks/ha-energy-forecast.md` queue is untouched; remove the worktree only after it ships.
