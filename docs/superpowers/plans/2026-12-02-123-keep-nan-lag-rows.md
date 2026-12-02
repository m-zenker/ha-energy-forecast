# #123 Item 1 — Keep Training Rows With NaN Lags — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stop `train()` from discarding rows whose only missing values are lag/rolling features (21 % of rows at the 12-02 retrain), first behind a default-off constant, flipped live only after a pre-registered out-of-sample confirmation passes.

**Architecture:** Constant `KEEP_NAN_LAG_ROWS` in `const.py` (pattern of `INTERVAL_CALIBRATION_LIVE`), imported into `model.py`; the final training `dropna` (`model.py:748`) uses a relaxed subset when the constant is on **and LightGBM is available**. Serving is unchanged: predict fills NaN with medians then 0 (`model.py:~1264`), so the model never meets NaN at serve time. No config key, service or sensor change → v1.0-safe.

**Tech Stack:** Python 3.13, pandas, LightGBM, pytest; `backtest.walkforward` for the confirmation.

**Spec:** `docs/analysis/2026-12-02-131-123-hygiene-sims.md`. Walk-forward 10-08..12-01 (55 days): `keeplag` passes the EM rule with both `jit` and the owner's `s1` noise arm. 3 h MAE −5.3 % [−9.5, +0.6]; hourly −2.0 % [−3.4, −0.3]; cold-day bias +12.9 → +8.3 %; today@06 night window −0.28 kWh (the only "better" metric); day windows **worse** +0.07 / +0.08 kWh (≈ +4–5 %, inside the 0.2 kWh floor only). Decomposition: the gain splits about evenly between the first 336 h of history (2025-10-10..24, the last cold onset; −3.2 %) and the post-EV-hole rows before the wallbox sensor (−2.7 %); neither alone passes. Lean frame Jan/Mar 2026: −5.6 %, inside seed noise → neutral. ROADMAP #123 item 1.

**Base branch:** `dev` (or `train/next` if step 9 has put a change there by then — the plan's executor states which). Branch `feat/123-keep-nan-lag-rows`.

## Global Constraints

- Relaxed subset = `[c for c in feature_cols if not any(m in c for m in ("lag_", "rolling_"))] + ["gross_kwh"]` — identical to the simulated `relaxed_dropna("lag")`. It also frees weather columns `temp_lag_24h`, `temp_lag_168h`, `temp_rolling_3d`; kept on purpose for parity (no such NaN occurs today: `keepall == keeplag`).
- Relaxed subset only when `lgb is not None`; the sklearn `GradientBoostingRegressor` fallback (`model.py:3549-3595`) rejects NaN, so it keeps the strict subset.
- Tests and backtests patch `model.KEEP_NAN_LAG_ROWS` (the name bound in `model.py` by `from .const import KEEP_NAN_LAG_ROWS`); patching `const.KEEP_NAN_LAG_ROWS` has no effect.
- `KEEP_NAN_LAG_ROWS = False` ships first: behaviour-neutral. Flipping it to `True` is **forecast-changing** — owner click, own `/pm evening` window.
- **Order with step 9:** if step 9 (≥ 2026-12-10) adopts a cold-bias change, that change ships first; keeplag is then judged **on top of it** (ref = the step-9 arm) and flips in the next free window. Both lower the cold-day over-forecast, so stacking can over-correct — the cold-bias guard below compares against the stacked reference.
- The effect does **not** fade by itself: the head rows (first 336 h of any history) are dropped forever, and any future outage or hole adds gap rows.

## Review Focus

1. **Flag off must be byte-identical to today** — pinned by golden values recorded on the pre-change commit (Task 1 Step 1), not by comparing the code with itself.
2. **GBR fallback with the flag on** must train (strict subset), not raise "Input X contains NaN".
3. **Non-lag NaN rows still dropped** with the flag on; weather `temp_lag_*` / `temp_rolling_3d` NaN rows **kept** (parity) — both pinned.
4. **`_feature_medians`** never NaN with the flag on (medians skip NaN), so serve-time fill stays finite.
5. **`MIN_TRAINING_ROWS`** still applies to the post-dropna count.

---

### Task 1: Default-off constant and relaxed dropna

**Files:**
- Modify: `apps/energy_forecast/const.py` (next to `INTERVAL_CALIBRATION_LIVE`), `apps/energy_forecast/model.py:748`
- Test: `tests/test_model.py`; fixture `tests/fixtures/keeplag_golden.json`

**Interfaces:**
- Produces: `const.KEEP_NAN_LAG_ROWS: bool = False`; `model._training_dropna_subset(feature_cols: list[str], keep_nan_lags: bool) -> list[str]`. `train()` passes `KEEP_NAN_LAG_ROWS and lgb is not None`.

- [ ] **Step 1: Golden values on the unchanged code.** On the base commit, train the existing `tests/test_model.py` fixture model (the one used for its predict tests) after injecting a 6 h hole into its energy history; write the post-dropna row count and the 48 p50 values to `tests/fixtures/keeplag_golden.json`. Commit the fixture alone (`test(#123): golden values before KEEP_NAN_LAG_ROWS`).
- [ ] **Step 2: Failing tests**
  - `test_flag_off_matches_golden` — same fixture, flag off → row count equal, p50 `assert_allclose(rtol=0, atol=0)` to the golden file.
  - `test_dropna_subset_off_is_unchanged` — `_training_dropna_subset(["temp_c", "lag_1h", "rolling_std_24h"], False) == ["temp_c", "lag_1h", "rolling_std_24h", "gross_kwh"]`.
  - `test_dropna_subset_on_excludes_lag_and_rolling` — `["temp_c", "lag_1h", "rolling_std_24h", "temp_lag_24h", "temp_rolling_3d", "sub_x_lag_24h"]`, `True` → `["temp_c", "gross_kwh"]`.
  - `test_flag_on_keeps_hole_rows` — patched `model.KEEP_NAN_LAG_ROWS = True`: row count > golden count; no `_feature_medians` value NaN; `predict()` and `predict_intervals()` finite.
  - `test_flag_on_still_drops_non_lag_nan` — a NaN `temp_c` row is absent from the training frame with the flag on.
  - `test_flag_on_gbr_fallback_trains` — `model.lgb` patched to `None`, flag on → `train()` completes, row count == golden count.
- [ ] **Step 3:** full suite → the new tests FAIL (except the golden one).
- [ ] **Step 4:** implement.
- [ ] **Step 5:** full suite `/home/jovyan/my_envs/ha-energy-forecast/bin/python -m pytest tests/ -q` → all pass.
- [ ] **Step 6: Live-frame parity** — `PYTHONPATH=apps:. /home/jovyan/my_envs/ha-energy-forecast-live/bin/python -m backtest.walkforward data/captures --start 2026-11-29 --end 2026-11-30 --arms base --out /tmp/<scratch>/after`, and the same on the base commit (`git stash` / worktree) → `p50` rows identical. Record in the commit message.
- [ ] **Step 7:** commit `feat(#123): KEEP_NAN_LAG_ROWS constant (default off) for the training dropna`.

### Task 2: Backtest arms through the real constant

**Files:** Modify `backtest/walkforward.py` (`ARMS`); Test `tests/test_backtest_keeplag.py`

**Interfaces:**
- Produces: `WfArm("keeplag", patch=lambda: mock.patch.object(model, "KEEP_NAN_LAG_ROWS", True))`, `WfArm("s1", patch=lambda: lgbm_seed(1))` (if not already present), `WfArm("keeplag_s1", patch=<both>)` via `_compose`.

- [ ] **Step 1: Failing test** `test_keeplag_arm_matches_simulated_rule` — synthetic frame (`tests/_backtest_synth.py`) **with an injected 6 h hole**: `run_arm` with the constant-patch arm and with `hygiene_131_123.relaxed_dropna("lag")` give identical `p50`; and both differ from `base` (`not np.allclose`).
- [ ] **Step 2–4:** full suite → FAIL; implement; full suite → PASS.
- [ ] **Step 5:** commit `test(#123): keeplag walk-forward arm uses the live constant`.

### Task 3: Out-of-sample confirmation (pre-registered here; PM check C-2026-12-02-HEF-3)

Runs from the analysis tooling (`backtest/experiments/hygiene_131_123*.py`) — no dependency on Tasks 1–2.

- **Due:** next `/pm` on or after **2026-12-18**; scored days **2026-12-03 .. 2026-12-16** (unseen by the 12-02 analysis).
- **Reference:** `base`, or — if step 9 adopted a change — that arm (`ref`), with `keeplag` stacked on it as the candidate. Noise arm = the reference's seed copy (`s1`, or `<ref>` with `lgbm_seed(1)`).
- **Run:** fresh `pull_ha_data.py`; newest retrain capture; walk-forward `--start 2026-11-26 --end 2026-12-16`, one process per arm (ref, noise, candidate); score with `hygiene_131_123_score --first-day 2026-12-03 --noise s1`.
- **Primary metric (pre-registered):** today@06 night-window |error|. Outcomes:
  - **PASS** — `em_verdict` all six metrics non-inferior, today@06 night |error| better (difference < 0, beyond noise, day-bootstrap CI below 0), hygiene guards hold (cold-day bias % ≤ ref + max(1 pp, |noise − ref|); swing range ≤ max(ref, noise); block P90 ≤ ref + 0.03).
  - **EXTEND** — non-inferior and guards hold, primary not better (14 days is ≈ 2× the 55-day CI width) → extend the window by 14 days once (due 2027-01-01), then decide on 28 days.
  - **FAIL** — any non-inferiority or guard failure → no flip; #123 item 1 closed as "inconsistent across windows".
  - < 14 scored days per context → stay open, move due by 7 days.
- **On PASS:** raise one owner click "Flip KEEP_NAN_LAG_ROWS (own window)?" stating the tradeoff: night windows better by X kWh, day windows worse by Y kWh (both contexts), cold-day bias A → B %.

### Task 4: Docs

- [ ] CHANGELOG `[Unreleased]` via `/changelog` (default-off, behaviour-neutral); ROADMAP #123 item 1 → "constant shipped off; confirmation C-2026-12-02-HEF-3"; memory + `MEMORY.md`.
- [ ] Merge `--no-ff` into `train/next` from the train worktree, full suite there, `git push origin train/next`.
