# #126 Learned DHW Cycle Energy — Simulation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Decide, offline and before any live change, whether replacing hef's physics override-hour leg (~1.0 kWh, `4000 W / COP`) with a per-install, per-kind cycle-energy profile learned walk-forward from tank-verified past overrides makes the served forecast better around committed DHW overrides.

**Architecture:** One standalone backtest module `backtest/experiments/cycle_energy.py` (pure functions + a `main`). It rebuilds the hourly appliance/EV-free target from `data/`, turns `override_history` into commit episodes, learns a correction profile per arm *as of* each commit time from earlier verified commits only, and scores every arm on (a) all commits Sep–Nov against a proxy no-override forecast and (b) the Nov capture era against the real model output (`model_predictions`). No app code changes; shadow-hashed files (`backtest/shadow.py`, `walkforward.py`, `regime_arms.py`) are not touched.

**Tech Stack:** Python 3.13, pandas, numpy; env `/home/jovyan/my_envs/ha-energy-forecast` for tests and the proxy run; `/home/jovyan/my_envs/ha-energy-forecast-live` for unpickling captures.

**Spec:** ROADMAP #126 "Investigation, before any design" step 2; measurement `memory/project_126_cycle_energy_measurement_2026_12_02.md` (step 1: legionella ≈ 4.4 kWh, boosts ≈ 2.2 kWh vs hef ≈ 1.0; tank-ΔT split model does not fit; no displacement).

## Global Constraints

- Target series = `import − export + solar + battery_discharge − battery_charge − dishwasher − tumbler − washer − EV`, clipped at 0 (matches `pred_history.json` actuals exactly on 2026-11-01..12-01, 720 h, MAE 0.000). `energy_history.gross_kwh` alone is grid import — never use it as consumption.
- Hour label convention: value at `T` = energy in `[T, T+1h)`, naive local; offset 0 = the committed hour.
- Verified = `physics.verify_override_history(history, tank_df)` with its defaults (`min_rise_c=2.0`, `window_h=3`); only entries in its `entries` output count as "ran".
- Learning is causal: a commit may learn only from samples whose window (offsets 0..3) ended before its own `committed_at`; each sample's excess uses a ±10-day same-hour baseline **clipped to days that ended before the predicting commit's `committed_at`** (review #5: previous-10-days-only leaves < 5 neighbours on many days and carries the autumn trend). The **truth** excess used for proxy scoring uses the full symmetric ±10-day baseline.
- Learned correction = **total × shape** (review #1, start-hour jitter 0–3 h): total = median of the per-sample window sums over offsets 0..3 (median-like policy); shape = mean of the per-sample profiles normalised to sum 1 (samples with window sum ≤ 0.3 kWh contribute no shape).
- Same-window pairs (a comfort and a legionella commit whose offset-0..3 windows overlap on one date) are one physical reheat: attributed to the higher-target kind (legionella) for learning; at serving time one correction per hour, from the higher-target kind (review #3, #4), as physics does.
- Metric priority (ROADMAP Design Decisions): **3 h clock-block abs error over the blocks touching offsets −1..+4 is primary** (proxy and capture era, review #6); window-sum abs error and hourly MAE secondary.
- Verdict covers **serving only**; the training-replay change is a separate step (review #8).
- Limits to state in the results (review #9): the proxy (neighbour-day baseline) is far cleaner than the ML (≈ 0.5 kWh/h error), so it overstates effect sizes; the capture era has only ≈ 3 legionella runs (11-09, 11-18, 11-27); `pred_history` covers 11-01..12-01 only. `committed_at` is overwritten on a re-commit (`_replace_or_append_history`), so the causal cut uses the last commit time — negligible.
- Min verified commits before a learned arm leaves the physics fallback: `MIN_CYCLES = 3`.
- Profile offsets: 0..3 (4 hours). Scored window: offsets −1..+4 (6 hours), so energy placed at the wrong hour is penalised.
- Physics value per commit: captured live correction at the override hour when a capture exists, else `PHYSICS_KWH = 1.03` (median of captured legs 0.99–1.06).

## Pre-registered decision rule (fixed before the first run; revised after plan review, before any arm was run)

Primary arm: **`learned`**; all other arms are diagnostic only (review #7). Evaluation set **E** = final verified commits (any date) plus every commit after the 2026-11-19 clear fix (review #2). Minimum: ≥ 8 scored legionella episodes in E, else verdict "insufficient data".

`learned` is **recommended for live serving** for legionella when on E:
1. 3 h-block abs error improves vs `physics`: paired episode-bootstrap 95 % CI upper < 0 **and** exact one-sided sign test over episodes p < 0.05 (review #3, few clusters);
2. hourly MAE over offsets −1..+4 is not worse (bootstrap CI upper ≤ +0.05 kWh);
3. capture era (real model output): block error better than `physics` on every legionella episode that ran (11-09, 11-18, 11-27).
Comfort boosts: rules 1–2 with "not worse" (block CI upper ≤ 0).

Phantom risk (rule "post-fix phantoms ≤ 0.5 kWh" dropped: n = 0 post-fix legionella phantoms): report pre-fix not-run/superseded commits separately and the **break-even phantom rate** p* = gain_per_run / (gain_per_run + loss_per_phantom) on block error. A live recommendation is conditional on the observed post-fix phantom rate staying below p*.

## Arms

| name | correction at offsets 0..3 |
|---|---|
| `none` | 0 |
| `physics` | `[PHYSICS_KWH, 0, 0, 0]` (live behaviour since #122) |
| `learned` (primary) | total × shape over all earlier verified final commits of the same kind |
| `learned_recent` | same, last 5 samples only (seasonal shape drift: summer 1 h vs Nov 2–3 h) |
| `learned_1h` | `[median of window sums, 0, 0, 0]` — tests whether the hourly shape matters |
| `learned_commit` | total × shape over all earlier *final* commits incl. not-run (phantom-aware expectation) |

Any learned arm with < `MIN_CYCLES` usable commits falls back to `physics`.

## Review Focus

1. Commits whose window overlaps an EV hour or a missing target hour — must be skipped from learning and scoring, not scored as 0 excess.
2. Two kinds on the same day / overlapping windows (e.g. L 11-08 13 and C 11-08 13) — one physical reheat: learn it once, as the higher-target kind; serve one correction per hour from the higher-target pending commit.
3. Superseded commits (12 → 13 → 14 on one day) — scored separately ("all commits"), but only the final commit per (kind, date) is a learning sample (that is what `verify_override_history` returns).
4. Baseline days must exclude days with any verified override or any tank rise to ≥ 54.5 °C (natural high reheats), otherwise the baseline absorbs cycle energy.
5. Comfort boosts with low targets (52.6, 52.7 °C) — reported per target band (< 54 / ≥ 54); capped legionella runs (verified peak < 57.5 °C, 6 of 18) reported as a share; comfort commits verified only by a reheat at offset ≥ 3 tagged "late/natural" (review #11).

---

### Task 1: Data loading and excess

**Files:**
- Create: `backtest/experiments/cycle_energy.py`
- Test: `tests/test_backtest_cycle_energy.py`

**Interfaces:**
- Produces:
  - `load_target(data_dir: Path) -> tuple[pd.Series, pd.Series]` — (hourly target kWh, bool EV-hour mask `ev > 0.05`), hourly naive index.
  - `load_tank(data_dir: Path) -> pd.DataFrame` — columns `timestamp, buffer_temp` (format accepted by `verify_override_history`).
  - `high_days(tank: pd.DataFrame, extra: Iterable[pd.Timestamp]) -> set[pd.Timestamp]` — normalised dates with tank ≥ 54.5 °C plus `extra` dates.
  - `excess(target: pd.Series, hours: pd.DatetimeIndex, excluded: set, ev: pd.Series, *, causal: bool, days: int = 10, asof: pd.Timestamp | None = None) -> pd.Series` — `target[h] − median(target[h ± k days])` over k in 1..days (causal: −k only), skipping excluded dates, EV hours and (when `asof` is given) neighbour hours ≥ `asof` (naive local), NaN when < 5 neighbours or target missing.

- [ ] **Step 1: Write the failing tests**

```python
def test_excess_symmetric_and_causal():
    idx = pd.date_range("2026-10-01", "2026-10-31 23:00", freq="h")
    target = pd.Series(1.0, index=idx); target[pd.Timestamp("2026-10-15 12:00")] = 5.0
    ev = pd.Series(False, index=idx)
    h = pd.DatetimeIndex([pd.Timestamp("2026-10-15 12:00")])
    assert excess(target, h, set(), ev, causal=False).iloc[0] == pytest.approx(4.0)
    assert excess(target, h, set(), ev, causal=True).iloc[0] == pytest.approx(4.0)

def test_excess_skips_excluded_days_and_ev_and_needs_five():
    # neighbours on excluded days/EV hours are ignored; fewer than 5 left -> NaN
    ...  # target 9.0 on 10-14 12:00 (excluded) must not move the baseline; causal with only 4 prior days -> NaN

def test_load_target_matches_formula(tmp_path):
    # write minimal CSVs for every flow (one row, mixed-format timestamps incl. a bare date) and assert
    # target == import - export + solar + dis - chg - apps - ev, clipped at 0
```

- [ ] **Step 2: Run** `/home/jovyan/my_envs/ha-energy-forecast/bin/python -m pytest tests/test_backtest_cycle_energy.py -v -p no:cacheprovider --no-cov` → FAIL (import error).
- [ ] **Step 3: Implement** the four functions; CSV reads with `pd.to_datetime(..., format="mixed")`, de-duplicate timestamps keeping the last.
- [ ] **Step 4: Run** the same command → PASS.
- [ ] **Step 5: Commit** `feat(backtest): cycle-energy simulation data loading (#126)`.

### Task 2: Commit episodes and walk-forward learner

**Files:** Modify `backtest/experiments/cycle_energy.py`; test `tests/test_backtest_cycle_energy.py`.

**Interfaces:**
- Consumes: Task 1.
- Produces:
  - `commit_table(history: list[dict], tank: pd.DataFrame) -> pd.DataFrame` — one row per well-formed, uncancelled entry: `kind, date, hour, target_c, committed_at (UTC), start (naive local Timestamp of offset 0), final (bool), verified (bool|None — None = unverifiable), overlaps_other (bool)`. `final`/`verified` from `verify_override_history` (final = last commit per (kind, date); verified = final and present in its `entries` with tank data).
  - `OFFSETS = (0, 1, 2, 3)`; `SCORE_OFFSETS = (-1, 0, 1, 2, 3, 4)`.
  - `learn_profile(samples: pd.DataFrame, *, recent: int | None = None, one_hour: bool = False) -> np.ndarray | None` — rows = earlier samples (columns `x0..x3` excess), last `recent` rows (all if None) without NaN; total × shape per Global Constraints (`one_hour`: `[total, 0, 0, 0]`); None if < `MIN_CYCLES` rows.
  - `sample_excess(row, target, ev, excluded, asof_local) -> np.ndarray` — offsets 0..3 excess of a past commit with the baseline clipped at `asof_local`.
  - `arm_corrections(row, commits: pd.DataFrame, target, ev, excluded, physics_kwh: float) -> dict[str, np.ndarray]` — the six arms for one commit; learning samples = rows of `commits` with `learn_kind == row.kind`, final, window end (UTC) < `row.committed_at`; `learned*` additionally `verified`.
  - `commit_table` additionally returns `learn_kind` (kind after same-window pair attribution; None for the lower-target partner) and `peak_c` (tank max over offsets 0..3).

- [ ] **Step 1: Failing tests**

```python
def test_learn_profile_median_and_min_cycles():
    s = pd.DataFrame({"x0": [1, 3, 5], "x1": [0, 1, 2], "x2": [0, 0, 0], "x3": [0, 0, 0]})
    np.testing.assert_allclose(learn_profile(s), [3, 1, 0, 0])
    assert learn_profile(s.iloc[:2]) is None
    assert learn_profile(s, recent=2) is None  # recent window below MIN_CYCLES

def test_learn_profile_total_survives_start_jitter():
    # 4 kWh spikes at offsets 0, 1, 2: per-offset medians would be ~0; total must stay 4
    s = pd.DataFrame({"x0": [4, 0, 0], "x1": [0, 4, 0], "x2": [0, 0, 4], "x3": [0, 0, 0]})
    p = learn_profile(s)
    assert p.sum() == pytest.approx(4.0)
    np.testing.assert_allclose(p, [4 / 3, 4 / 3, 4 / 3, 0])
    np.testing.assert_allclose(learn_profile(s, one_hour=True), [4, 0, 0, 0])

def test_learn_profile_ignores_rows_with_nan():
    s = pd.DataFrame({"x0": [1, 3, 5, np.nan], "x1": [0] * 4, "x2": [0] * 4, "x3": [0] * 4})
    np.testing.assert_allclose(learn_profile(s), [3, 0, 0, 0])
```

```python
def test_arm_corrections_causal_and_fallback():
    # pool sample whose window_end_utc is after row.committed_at must not be used;
    # with < 3 usable samples every learned arm equals physics [1.03, 0, 0, 0]
def test_learned_commit_includes_not_run_but_learned_does_not():
def test_commit_table_final_and_verified():
    # history with 12 -> 13 superseded commits on one date and a tank rise only at 13:
    # 12 row final=False, 13 row final=True verified=True; a date with flat tank -> verified=False
def test_same_window_pair_attributed_to_legionella():
    # C and L committed for the same date/hour: C row learn_kind None, L row learn_kind 'legionella'
def test_serving_one_correction_per_hour_higher_target_wins():
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS. **Step 5: Commit** `feat(backtest): walk-forward learned cycle-energy arms (#126)`.

### Task 3: Proxy scoring, capture-era check, report

**Files:** Modify `backtest/experiments/cycle_energy.py`; test `tests/test_backtest_cycle_energy.py`.

**Interfaces:**
- Consumes: Tasks 1–2.
- Produces:
  - `score_window(start: pd.Timestamp, truth: pd.Series, corr: np.ndarray) -> dict` — `truth` = symmetric excess (proxy) or actual − model (captures) indexed by hour; corr placed at offsets 0..3: `block_mae` = mean over 3 h clock blocks (00, 03, …) touching offsets −1..+4 of |Σ block (truth − corr)| (primary), `sum_abs` = |Σ offsets −1..+4|, `hourly_mae` over offsets −1..+4.
  - `sign_test(diffs: np.ndarray) -> float` — exact one-sided binomial p for "negative more often than chance", ties dropped.
  - `paired_bootstrap(diff: pd.Series, groups: pd.Series, n: int = 2000, seed: int = 0) -> tuple[float, float, float]` — mean diff and 95 % CI resampling `groups` (= `kind|date`).
  - `capture_rows(captures_dir: Path, actuals: pd.Series, commits: pd.DataFrame, pool: pd.DataFrame) -> pd.DataFrame` — per predict capture with a pending committed override: arm forecast = `model_predictions` + arm correction placed at the committed hour (physics arm = captured `published − model` at that hour), scored on window hours ≥ first predicted hour; 3 h clock-block abs error over blocks touching the window, and window-sum error.
  - `main(argv)`: `python -m backtest.experiments.cycle_energy <data_dir> [--captures <dir>] [--out <csv>]` prints per kind × subset (all / final-verified / final-not-run / post-11-19) the arm means and bootstrap Δ vs physics, the Review-Focus-5 target bands, the capture-era table, and the decision-rule verdict per kind.

- [ ] **Step 1: Failing tests**

```python
def test_score_window_blocks_and_misplaced_energy():
    start = pd.Timestamp("2026-11-18 09:00")       # blocks 06-09 (touched via offset -1), 09-12, 12-15
    truth = pd.Series(0.0, index=pd.date_range("2026-11-18 06:00", periods=9, freq="h"))
    truth[start + pd.Timedelta(hours=1)] = 4.0      # all energy at offset 1
    r = score_window(start, truth, np.array([4, 0, 0, 0.0]))
    assert r["block_mae"] == 0 and r["sum_abs"] == 0 and r["hourly_mae"] == pytest.approx(8 / 6)
def test_sign_test():
    assert sign_test(np.array([-1.0] * 8)) == pytest.approx(0.5**8)
def test_paired_bootstrap_ci_contains_mean_and_is_deterministic():
def test_main_runs_on_synthetic_data_dir(tmp_path):
    # synthetic data/ with two weeks, 4 legionella commits each costing 4 kWh at offset 0 and a tank rise;
    # the 4th commit's learned arm == [4,0,0,0] (median of first 3) and beats physics
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** Capture loading only under the live env (`ha-energy-forecast-live`); `main` skips the capture section with a notice when `--captures` is absent or unpickling fails.
- [ ] **Step 4: Run** test file → PASS; then full suite `/home/jovyan/my_envs/ha-energy-forecast/bin/python -m pytest tests/ -q -p no:cacheprovider` → all pass.
- [ ] **Step 5: Run the simulation**
  - proxy: `PYTHONPATH=apps:. /home/jovyan/my_envs/ha-energy-forecast-live/bin/python -m backtest.experiments.cycle_energy data --captures data/captures/predict --out data/backtest/cycle_energy_126.csv`
  - override history comes from the newest predict capture's `physics_model._schedule["override_history"]` (also used when `--captures` points there).
- [ ] **Step 6: Commit** `feat(backtest): cycle-energy scoring and report (#126)`.

### Task 4: Evaluate, iterate, recommend

- [ ] Apply the pre-registered decision rule (primary arm `learned`; break-even phantom rate). Any change to arms/metrics after the first run is recorded as *post hoc* in the results note.
- [ ] Results → `memory/project_126_cycle_energy_measurement_2026_12_02.md` (new "Simulation" section), ROADMAP #126 status line and Pending Summary row, MEMORY.md index line.
- [ ] Recommendation for live code (files, behaviour, config impact vs v1.0 gate, training-replay consistency, deploy window).
