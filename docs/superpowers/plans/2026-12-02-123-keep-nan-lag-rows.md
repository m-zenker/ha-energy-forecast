# #123 Item 1 — Keep Training Rows With NaN Lags — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stop `train()` from discarding rows whose only missing values are lag/rolling features (≈ 21 % of training rows, all from before 2026-08), first behind a default-off constant, flipped live only after an out-of-sample confirmation passes.

**Architecture:** One constant `KEEP_NAN_LAG_ROWS` in `const.py` (pattern of `INTERVAL_CALIBRATION_LIVE`); `model.py`'s final training `dropna` excludes lag/rolling columns from its subset when it is on. LightGBM takes the NaN natively. No config key, service or sensor change → v1.0-safe.

**Tech Stack:** Python 3.13, pandas, LightGBM, pytest; `backtest.walkforward` for the confirmation.

**Spec:** `docs/analysis/2026-12-02-131-123-hygiene-sims.md` (walk-forward 10-08..12-01: `keeplag` EM-rule PASS incl. cold guard — 3 h MAE −5.3 % [−9.5, +0.6], hourly −2.0 % [−3.4, −0.3], cold-day bias +12.9 → +8.3 %, 06 h night window −0.28 kWh; lean-frame Jan/Mar 2026 confirmation **neutral**: −5.6 % 3 h MAE, inside seed noise ±11.6 %). ROADMAP #123 item 1.

**Base branch:** `dev`. Branch `feat/123-keep-nan-lag-rows`.

## Global Constraints

- The live rule must equal the simulated one exactly: drop subset = `[c for c in feature_cols if not any(m in c for m in ("lag_", "rolling_"))] + ["gross_kwh"]` (`backtest/experiments/hygiene_131_123.py::relaxed_dropna("lag")`).
- `KEEP_NAN_LAG_ROWS = False` ships first (behaviour-neutral). Flipping it to `True` is a **forecast-changing** step: owner click, own `/pm evening` window, never together with the step-9 cold-bias change, #120 flip, #106 hint, or the #131 cache write.
- Flip only on **confirmation PASS** (Task 3's pre-registered rule). Mechanism is unexplained (dropped rows have the same mean target as kept rows), so the out-of-sample check is the only evidence that counts.
- The effect fades on its own: no rows have been dropped since 2026-09 (wallbox sensor subtracts EV exactly), so the affected history leaves the 365-day window by ≈ 2027-08.

## Review Focus

1. **Flag off is byte-identical** — with `KEEP_NAN_LAG_ROWS = False`, a training run on a fixture must produce the same feature matrix and the same predictions as before (the deploy of the default-off code must not change the forecast).
2. **Feature medians** (`_feature_medians`, used for predict-time NaN fill) are computed on the larger frame when on — medians skip NaN; a test pins that no median becomes NaN when a lag column is NaN in some rows.
3. **Non-lag NaN rows still dropped** when on (e.g. a NaN weather row) — the relaxed subset must not admit them.
4. **`MIN_TRAINING_ROWS`** still applies to the post-dropna count.
5. **Quantile models / interval training** run on the same frame — no extra NaN path; the walk-forward already exercised them, a unit test pins `predict_intervals` returns finite values with the flag on.

---

### Task 1: Default-off constant and relaxed dropna

**Files:**
- Modify: `apps/energy_forecast/const.py` (next to `INTERVAL_CALIBRATION_LIVE`), `apps/energy_forecast/model.py:748` (the `df.dropna(subset=feature_cols + ["gross_kwh"])`)
- Test: `tests/test_model.py`

**Interfaces:**
- Produces: `const.KEEP_NAN_LAG_ROWS: bool = False`; `model._training_dropna_subset(feature_cols: list[str], keep_nan_lags: bool) -> list[str]` (returns `feature_cols + ["gross_kwh"]` when off, the Global-Constraints subset when on). `train()` reads the constant through the `model` module namespace so tests and the backtest can patch `model.KEEP_NAN_LAG_ROWS`.

- [ ] **Step 1: Failing tests**
  - `test_dropna_subset_off_is_unchanged` — `_training_dropna_subset(["temp_c", "lag_1h", "rolling_std_24h"], False) == ["temp_c", "lag_1h", "rolling_std_24h", "gross_kwh"]`.
  - `test_dropna_subset_on_excludes_lag_and_rolling` — same input, `True` → `["temp_c", "gross_kwh"]`; `"temp_lag_24h"` and `"sub_x_lag_24h"` also excluded.
  - `test_train_keeps_nan_lag_rows_when_on` — fixture energy history with a 6 h hole; with the constant patched `True` the trained row count exceeds the `False` count, no `_feature_medians` value is NaN, and `predict()` / `predict_intervals()` return finite values.
  - `test_train_flag_off_identical` — `False`: predictions equal (`np.testing.assert_allclose(rtol=0, atol=0)`) to a run without the patch.
- [ ] **Step 2:** run `tests/test_model.py -k "dropna_subset or nan_lag or flag_off"` → FAIL.
- [ ] **Step 3:** implement; keep the existing sub-sensor `fillna(0)` before it unchanged.
- [ ] **Step 4:** full suite `/home/jovyan/my_envs/ha-energy-forecast/bin/python -m pytest tests/ -q` → all pass.
- [ ] **Step 5:** commit `feat(#123): KEEP_NAN_LAG_ROWS constant (default off) for the training dropna`.

### Task 2: Backtest arm through the real constant + parity

**Files:**
- Modify: `backtest/walkforward.py` (`ARMS`), `backtest/experiments/hygiene_131_123.py` (`keeplag` arm now patches the constant)
- Test: `tests/test_backtest_capture_frame.py` or a new `tests/test_backtest_keeplag.py`

**Interfaces:**
- Produces: `WfArm("keeplag", patch=lambda: mock.patch.object(model, "KEEP_NAN_LAG_ROWS", True))` in `walkforward.ARMS`.

- [ ] **Step 1: Failing test** `test_keeplag_arm_matches_simulated_rule` — on the synthetic backtest frame (`tests/_backtest_synth.py`), one `run_arm` with the constant-patch arm and one with `relaxed_dropna("lag")` give identical `p50` rows.
- [ ] **Step 2–4:** run → FAIL, implement, full suite → PASS.
- [ ] **Step 5:** commit `test(#123): keeplag walk-forward arm uses the live constant`.

### Task 3: Out-of-sample confirmation (PM check, pre-registered here)

Queued as PM check `C-2026-12-02-HEF-3` (`~/.claude/pm/checks/ha-energy-forecast.md`). Can run before Tasks 1–2 ship (it uses the experiment module already on `analysis/131-123-sims`, or Task 2's arm once merged).

- **Due:** next `/pm` on or after **2026-12-18** (target days 2026-12-03 .. 2026-12-16 complete; none of them was seen by the 2026-12-02 analysis).
- **Run:** fresh `pull_ha_data.py`; newest retrain capture; `backtest.experiments.hygiene_131_123 data/captures --capture-id <newest> --start 2026-11-26 --end 2026-12-16 --arms <arm>` for `base`, `jit`, `keeplag` (one process each); if step 9 adopted a change by then, add that arm and `<arm>+keeplag` combined.
- **Score:** `hygiene_131_123_score` restricted to days ≥ 2026-12-03.
- **Rule (frozen):** PASS = `em_verdict(ref="base", noise="jit")` all six metrics non-inferior and ≥ 1 better, plus the hygiene guards (cold-day bias % not above base by > max(1 pp, |jit − base|); swing range ≤ max(base, jit); block P90 exceedance ≤ base + 0.03). < 14 scored days per context → stay open, move due by 7 days. Otherwise FAIL → no flip; #123 item 1 closed as "inconsistent across windows".
- **On PASS:** raise one owner click "Flip KEEP_NAN_LAG_ROWS (own window)?" — never flip without it.

### Task 4: Docs

- [ ] CHANGELOG `[Unreleased]` via `/changelog` (default-off, behaviour-neutral); ROADMAP #123 item 1 status → "constant shipped off, confirmation C-2026-12-02-HEF-3"; memory file + `MEMORY.md` line.
- [ ] Merge `--no-ff` into `train/next` from the train worktree, full suite there, `git push origin train/next`.
