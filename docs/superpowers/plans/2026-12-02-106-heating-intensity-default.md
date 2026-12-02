# #106 heating_intensity On by Default — Ship Preparation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Have the shadow arm `hint` (#106 trailing heating intensity, load-based) ready to ship as the live default on the evening of 2026-12-10, switchable off with the existing `drop_feature_groups` key, shipped only if the 12-10 EM-rule verdict for `hint` is PASS.

**Architecture:** Bring the #106 model code (`969f9e2`, flag `heating_intensity_feature`, default False in `model.train`) onto a branch cut from `train/next`, without the parked #131 commit (`f36ea0c`). Add a feature group `heating_intensity` to `FEATURE_GROUPS`; the app passes `heating_intensity_feature = "heating_intensity" not in drop_feature_groups` to `train`, so the live default is on and `drop_feature_groups: [heating_intensity]` turns it off. `model.train`'s own default stays False, so backtest arms and the shadow `base` replay (captured kwargs) are unchanged.

**Tech Stack:** Python 3.13, LightGBM, AppDaemon; env `/home/jovyan/my_envs/ha-energy-forecast`.

**Spec:** owner decisions 2026-12-02 — ship default-on if the 12-10 evaluation shows `hint` better than live; off-switch via `drop_feature_groups` (no new key, v1.0 clock untouched). Evidence: `memory/project_cold_onset_overforecast_2026_12_01_em_windows.md` (12-02: `hint` score 5.89 vs base ≈ 8.9, s1 ≈ 7.0, INCONCLUSIVE at 5 + 4 days; no-harm Jan–Mar non-inferior).

## Global Constraints

- **Ship condition (pre-registered, fixed now):** `python -m backtest.em_score data/captures --out data/backtest/shadow --out data/backtest/shadow_drift` prints a line matching `^hint\s+PASS` (review #5). `em_verdict` needs ≥ 14 origin days in **each** context (today@06 and tomorrow@18; 5 and 4 on 12-02, +1/day each), so the first possible PASS is about **2026-12-12** (review #2): PM reads daily from 2026-12-11 until both contexts have 14 days; then INCONCLUSIVE → no ship, re-read after 7 more days; FAIL → no ship, raise. "Better than live" = PASS, since `base` reproduces live. PASS is not guaranteed (review #6): it needs ≥ 1 metric better beyond `s1` noise with bootstrap CI < 0, and the relative cold-gate guardrail (`hint`'s distance to +6 % ≤ half of base's) held only narrowly on 12-02 (5.5 vs 6.15).
- **Serve fallback changes the arm only where the evaluated arm was wrong (review #1):** the evaluated `hint` serves 0 when < 120 h of temperature reach back from the forecast start (weather tail ends at the last retrain + 3 past forecast days → from ~5 days after a retrain). The shipped code uses the value at the end of training instead. Origins < 5 days after a retrain are identical to the evaluated arm. The 12-10+ reading also reports `hint` vs `base` split by retrain age (≤ 5 d / > 5 d) as information.
- **Never merge this branch to `train/next` before the PASS reading:** any `/pm evening` before 12-10 would ship it with the train. On PASS: merge, full suite, push and ship the same evening (`/pm evening` → `@deploy-agent` Workflow C).
- Forecast-changing: its own deploy window; nothing else forecast-changing on the train that evening.
- v1.0 gate: no new config key, no service or sensor-name change. One new allowed value (`heating_intensity`) of the existing `drop_feature_groups` key; record that in CHANGELOG.
- Do not touch `.worktrees/shadow-drift` (pinned 969f9e2) or the hashed backtest files (`backtest/{walkforward,regime_arms,shadow,capture_replay,env}.py`).
- Branch `feat/generic-drift-adaptation` keeps the parked #131 commit; it is not merged.

## Review Focus

1. `drop_feature_groups: [heating_intensity]` must stop the feature from being computed, not only drop it after computing → test in Task 2 asserts `heating_intensity` not in `feature_cols` and `_heating_intensity_base is None` (meta always carries the key, value None — review #7).
2. Rollback path: an old model (no `heating_intensity` in `feature_cols`) still serves after the deploy until the first retrain → Task 2 test. The reverse is NOT safe (review #4): older code with a hint-trained model raises KeyError in `_prepare_prediction_X`. Rollback = fire `energy_forecast_rollback_model` (restores the pre-ship archive) **before** redeploying older code; off-switch = `drop_feature_groups: [heating_intensity]` + fire `RELOAD_ENERGY_MODEL` (a restart within 6 h of the last retrain skips the startup retrain, `STARTUP_RETRAIN_MIN_GAP_HOURS`).
3. Install with < 120 h history or a warm climate: feature is 0 at train and serve (NaN fill) → existing tests on the branch; Task 3 states it in README.
4. Shadow after the ship: captures then carry `heating_intensity_feature=True` in the retrain kwargs, so `base` replays the new live behaviour and parity holds → Task 4 post-deploy check.
5. `drop_feature_groups` listing both `heating_intensity` and other groups → resolved names and flag both correct (test in Task 2).

---

### Task 1: Bring the #106 model code onto the branch

**Files:** cherry-pick `969f9e2` (model.py, `backtest/experiments/drift_arms.py`, `backtest/em_score.py`, tests). Verified by the reviewer: `apps/` and the five hashed backtest files are identical between `969f9e2^` and 7c5b2b0, so the arm-code hash and shadow parity are unaffected.

- [ ] **Step 1:** `git cherry-pick 969f9e2` on `feat/106-heating-intensity-default` (cut from `origin/train/next` 7c5b2b0). ROADMAP/CHANGELOG conflicts are expected: keep both sides, newest first. Conflicts in code files: stop and report. `f11d7ee` is **not** picked (review #3: its #131 clashes with train/next's #131 battery-discharge cache repair); its decisions are added by hand in Task 3 (generic-changes-only rule, #106 unparked, automatic rescale as **#132**, parked: fails no-harm).
- [ ] **Step 2:** Full suite `/home/jovyan/my_envs/ha-energy-forecast/bin/python -m pytest tests/ -q -p no:cacheprovider --no-cov` → all pass.

### Task 1b: Serve fallback when the temperature window is short (review #1, #9)

**Files:** Modify `apps/energy_forecast/model.py` (`train` where `_heating_intensity_base` is set, `_serve_heating_intensity`, meta save/load). Test: `tests/test_heating_intensity.py`, `tests/test_model.py`.

**Interfaces:**
- Produces: `self._heating_intensity_last: float | None` (value at the end of the training data, lag 0; persisted in meta as `heating_intensity_last`, default None on load); helper `_heating_intensity_coverage(temp: pd.Series, at: pd.Timestamp) -> int` (hours with temperature in the 168 h window ending at `at`, end exclusive).
- `_serve_heating_intensity`: if coverage of load **or** temperature < `HEATING_INTENSITY_MIN_HOURS` (120) → return `_heating_intensity_last` (0.0 if None) and log once per model (`heating_intensity: <n> h of weather in the window, serving the training-end value`); else unchanged (NaN → 0.0 for the low-heating case).

- [ ] **Step 1: Failing tests:** `test_serve_uses_training_end_value_when_weather_window_short` (model trained with the flag on synthetic cold data; serve 6 days after the training end with a 72 h forecast frame → returns `_heating_intensity_last` > 0, not 0); `test_serve_unchanged_when_window_covered` (full coverage → same value as `_heating_intensity(..., lag 0)`); `test_serve_low_heating_still_zero` (warm data, full coverage → 0.0); `test_meta_roundtrip_heating_intensity_last`; `test_predict_intervals_short_weather_no_crash` (hint-trained model, `predict_intervals` with a 72 h frame and no tail → finite output).
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS, then full suite. **Step 5: Commit** `fix(model): heating_intensity serves the training-end value when the weather window is short (#106)`.

### Task 2: Wire default-on with the `drop_feature_groups` off-switch

**Files:** Modify `apps/energy_forecast/const.py` (FEATURE_GROUPS), `apps/energy_forecast/energy_forecast.py` (`__init__`/`initialize` near line 380, `_retrain` train_kwargs near line 1950, startup config log near line 662). Test: `tests/test_energy_forecast.py` class `TestDropFeatureGroupsConfig`, `tests/test_model.py`.

**Interfaces:**
- Produces: `FEATURE_GROUPS["heating_intensity"] == ("heating_intensity",)`; app attribute `self._heating_intensity_feature: bool` (True unless `"heating_intensity"` in `drop_feature_groups`); `train_kwargs["heating_intensity_feature"]`.

- [ ] **Step 1: Failing tests** (in `TestDropFeatureGroupsConfig`)

```python
def test_heating_intensity_on_by_default(self):
    app = _make_app({}); app.initialize()
    assert app._heating_intensity_feature is True and app._drop_features == ()

def test_heating_intensity_off_via_drop_feature_groups(self):
    app = _make_app({"drop_feature_groups": ["heating_intensity", "thermal_pressure"]}); app.initialize()
    assert app._heating_intensity_feature is False
    assert app._drop_features == ("heating_intensity", *self.THERMAL_PRESSURE)

def test_retrain_passes_heating_intensity_feature(self, tmp_path, monkeypatch):
    # as test_retrain_passes_drop_features_to_train; stub._heating_intensity_feature = True -> kwarg True; False -> False
```
and in `tests/test_model.py`: `test_train_without_flag_has_no_heating_intensity_base` (flag False → `"heating_intensity" not in feature_cols` and `_heating_intensity_base is None`), `test_predict_with_old_meta_skips_heating_intensity` (feature_cols without it → `_serve_heating_intensity` not called, via monkeypatch spy).

- [ ] **Step 2:** Run → new tests FAIL.
- [ ] **Step 3: Implement.** `const.py`: add the group with a comment `# #106: on by default; listing it here turns the feature off`. App: set `self._heating_intensity_feature` right after `_drop_features` is resolved; add `heating_intensity_feature=self._heating_intensity_feature` to `train_kwargs`; add `heating_intensity=%s` to the startup config log line.
- [ ] **Step 4:** Run the class and `tests/test_model.py` → PASS; then the full suite → PASS.
- [ ] **Step 5: Commit** `feat: heating_intensity feature on by default, off via drop_feature_groups (#106)`.

### Task 3: Docs

- [ ] README `drop_feature_groups` row (line ~513): add `heating_intensity` (on by default; listing it turns it off; needs ≥ 120 h of history and some heating degree-hours, else the feature is 0; takes effect at the next retrain). Add `heating_intensity` to the README feature list if one exists.
- [ ] `apps/apps.yaml.example`: commented `# drop_feature_groups: [heating_intensity]  # turn the #106 heating-intensity feature off` next to the existing #120 entry (or a new commented line).
- [ ] CHANGELOG `[Unreleased]` via the `/changelog` skill: BEHAVIOUR, forecast-changing at the first retrain; v1.0 note (no new key).
- [ ] ROADMAP: #106 status "default-on wiring ready on `feat/106-heating-intensity-default`, ships on the first `hint PASS` (earliest ≈ 12-12)"; Pending Summary row; the 2026-12-01 owner decisions from the unpicked `f11d7ee` (generic-changes-only rule; #106 unparked; automatic heating-load rescale as **#132**, parked, fails no-harm).
- [ ] README: off-switch and rollback text from Review Focus 2 (not just "takes effect at the next retrain").
- [ ] Commit `docs: #106 default-on wiring (README, example config, changelog, roadmap)`; push the branch (not merged).

### Task 4: PM gate and post-ship check

- [ ] `~/.claude/pm/checks/ha-energy-forecast.md`: entry `C-2026-12-11-HEF-1  #106 hint ship decision`: due every /pm from 2026-12-11 08:00 local until both contexts reach 14 days; check = the em_score command above (rows are written by the container; captures local, else `pull_captures.py`), line `^hint\s+PASS` + the retrain-age split; pass → raise one click "Ship #106 tonight? (merge `feat/106-heating-intensity-default` → train/next, suite, push, `/pm evening`)"; < 14 days in a context → stay open, due +1 day; INCONCLUSIVE at 14 → due +7 days; FAIL → raise. Add `python -m backtest.em_score` to §8 (read-only scoring, no credential).
- [ ] Post-ship check text for `/pm evening` 6b to queue: retrain log line `heating_intensity feature on (base rate … kWh/h)`; forecast published; no ERROR; shadow parity PASS on the first origins after the ship (captures carry the flag); `hint` and `base` rows identical from then on; every other shadow arm now includes the feature and `app_hash` changes, so post-ship scoring uses `--since <ship date>` (review #8); rollback steps from Review Focus 2.
- [ ] Memory: MEMORY.md open-list line, cold-onset/em-windows note.
