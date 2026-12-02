# Energy Signature Analysis (offline) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An offline script `scripts/analyze_energy_signature.py` that tells, from `data/`, whether household consumption changed week-over-week, month-over-month and year-over-year *after adjusting for outdoor temperature*, and how often such a statement would have been significant (feasibility check for a future daily-insight app).

**Architecture:** Reuse `backtest.data.load_inputs` (live-equivalent target: exclusions, solar correction, hybrid EV split) and `load_weather` (cached Open-Meteo archive). Aggregate to daily kWh + heating degree-days, fit a linear energy signature `kWh/day = a + b·HDD` on a *reference* window, and compare the *current* window's actual consumption to what the reference signature expects at the current window's weather. One generic `compare()` serves WoW, MoM and YoY; components (heating, DHW, appliances, rest) reuse it.

**Tech Stack:** Python 3.13, pandas, numpy (no statsmodels/scipy), pytest.

**Spec:** vision `docs/superpowers/specs/2026-12-01-energy-insights-vision.md` (stage 0); method in "Design" below.

**Branch:** `feat/energy-signature-analysis`, cut from `dev`.

## Design

- **Daily frame.** Per local day: `total_kwh` = live baseline target + appliance sub-sensors added back (appliance use is real consumption; EV is not). Components where the sub-sensor CSV covers the day: `heating_kwh`, `dhw_kwh` (kermi), `appliances_kwh`, `rest_kwh = total − heating − dhw − appliances`. `hdd` = mean over the day's hours of `max(0, hdd_base − temp_c)` (degree-days, `hdd_base = 15.0`, matches `hp_heating_degree`). Days with fewer than `min_hours = 20` hours are dropped; kept days are scaled by `24 / hours`.
- **Signature.** OLS `y = a + b·hdd` on the reference window. Slope is fitted only if the reference has `n ≥ 10` days, `≥ 5` days with `hdd > 0.5`, and `std(hdd) ≥ 1.0`; otherwise intercept-only (`b = 0`), because summer references have no heating signal and an unconstrained slope explodes.
- **Comparison.** `expected = Σ (a + b·hdd_t)` over current days, `actual = Σ y_t`. Variance of `actual − expected` = `n_cur·σ²_ref + 1ᵀ X_cur Cov(β) X_curᵀ 1` (σ² = reference residual variance, Cov(β) = σ²(XᵀX)⁻¹). `delta_pct = 100·(actual − expected)/expected`, CI = `delta ± z·sd` (z = 1.645, 90 %) expressed in %. `significant` ⇔ CI excludes 0 **and** `|delta_pct| ≥ min_effect_pct` (5.0).
- **Windows** (all end on `end`, inclusive; weekday-aligned):
  - `week`: current `[end−6, end]`, reference `[end−34, end−7]` (previous 4 weeks).
  - `month`: current `[end−27, end]`, reference `[end−55, end−28]`.
  - `year`: current `[end−27, end]`, reference = current shifted by −364 days and widened by 14 days each side (`[end−405, end−350]`).
- **Target consistency.** No special handling: PV/battery were commissioned 2026-07-16, so pre-cutover grid import *is* total consumption and the corrected target is consistent across the whole history (owner, 2026-12-01).
- **Feasibility metric (`--walk`).** For every end date in the data, run all three windows; report per kind and overall the share of days with ≥ 1 significant insight.

## Global Constraints

- Run tests only via `/home/jovyan/my_envs/ha-energy-forecast/bin/python -m pytest`.
- Dependencies: pandas, numpy, stdlib only.
- Offline and read-only: no HA writes; network only behind `--fetch-tail` (default off).
- Import the app as `energy_forecast.*` via `backtest.env` (never `apps.energy_forecast.*`).
- `backtest/` is used read-only — no changes there.

## Review Focus

1. **DST days (23 h / 25 h)** — a 23 h day is kept and scaled to 24 h, not dropped or double-counted → test in Task 1.
2. **Component CSV starts mid-window** (kermi sub-sensors begin 2026-03-18) — the component comparison returns `None`, never compares against zeros → test in Task 2.
3. **Summer reference with no heating days** — intercept-only fit, finite CI → test in Task 2.
4. **Days thinned by EV padding / excluded ranges** — below `min_hours` the day is dropped, not counted as low consumption → test in Task 1.
5. **YoY reference reaching before the history start** (data begins 2025-10-10) — fit on the days that exist if ≥ 10, else `None`; never treat missing days as zero → test in Task 2.

---

### Task 1: Daily frame

**Files:**
- Create: `scripts/analyze_energy_signature.py`
- Test: `tests/test_analyze_energy_signature.py` (load the script via the `importlib.util` idiom from `tests/test_check_ha_status.py`)

**Interfaces:**
- Consumes: `Inputs.energy` (cols `timestamp, gross_kwh`), weather frame (cols `timestamp, temp_c`), component frames (cols `timestamp, kwh`).
- Produces: `build_daily(energy: pd.DataFrame, weather: pd.DataFrame, components: dict[str, pd.DataFrame | None], hdd_base: float = 15.0, min_hours: int = 20) -> pd.DataFrame` — index = normalized `DatetimeIndex` named `date`; columns `total_kwh, heating_kwh, dhw_kwh, appliances_kwh, rest_kwh, hdd, temp_mean, hours`. `components` keys: `"heating"`, `"dhw"`, `"appliances"` (appliances = sum of the three appliance CSVs, built by the caller). `total_kwh = gross + appliances` (appliances 0 for hours before its CSV starts). A component column is NaN for days before that component's first timestamp.

- [ ] **Step 1: Write failing tests**
  - `test_build_daily_sums_and_hdd`: 2 full days, `gross_kwh = 1.0`/h, temp 5 °C day 1, 20 °C day 2 → `total_kwh == [24, 24]`, `hdd == [10.0, 0.0]`, `temp_mean == [5, 20]`.
  - `test_build_daily_drops_thin_days`: day with 19 hours → absent; day with 20 hours of 1.0 → `total_kwh == 24.0`, `hours == 20`.
  - `test_build_daily_dst_short_day_scaled`: 2026-03-29 with 23 hourly rows of 1.0 → present, `total_kwh == 24.0`.
  - `test_build_daily_component_nan_before_start`: heating CSV starting day 2 → `heating_kwh` NaN on day 1, `rest_kwh` NaN on day 1, numeric on day 2.
  - `test_build_daily_appliances_added_to_total`: appliance 0.5 kWh in one hour → that day `total_kwh == 24.5`.
- [ ] **Step 2: Run** `.../bin/python -m pytest tests/test_analyze_energy_signature.py -v` — expected FAIL (module/function missing).
- [ ] **Step 3: Implement `build_daily`** (scale every kWh column by `24 / hours` after summing).
- [ ] **Step 4: Run** same command — expected PASS.
- [ ] **Step 5: Commit** `git commit -m "feat(scripts): energy signature daily frame"`

### Task 2: Signature fit and comparison

**Files:**
- Modify: `scripts/analyze_energy_signature.py`
- Test: `tests/test_analyze_energy_signature.py`

**Interfaces:**
- Consumes: `build_daily` frame.
- Produces:
  - `@dataclass(frozen=True) Signature(intercept: float, slope: float, cov: np.ndarray, resid_var: float, n: int, hdd_min: float, hdd_max: float, slope_fitted: bool)`
  - `fit_signature(daily: pd.DataFrame, col: str) -> Signature | None` — `None` if fewer than 10 non-NaN days.
  - `@dataclass(frozen=True) Comparison(col: str, actual_kwh: float, expected_kwh: float, delta_pct: float, ci_low_pct: float, ci_high_pct: float, raw_delta_pct: float, temp_mean_cur: float, temp_mean_ref: float, n_cur: int, n_ref: int, extrapolated: bool, signature: Signature)` with method `significant(self, min_effect_pct: float = 5.0) -> bool`.
  - `compare(daily: pd.DataFrame, col: str, current: tuple[pd.Timestamp, pd.Timestamp], reference: tuple[pd.Timestamp, pd.Timestamp], z: float = 1.645) -> Comparison | None` — `None` if the current window has non-NaN `col` on fewer than 70 % of its calendar days, or `fit_signature` returns `None`. `raw_delta_pct` = 100·(mean daily `col` current / mean daily `col` reference − 1). `extrapolated` = current mean `hdd` outside `[hdd_min, hdd_max]` of the reference.

- [ ] **Step 1: Write failing tests** (synthetic daily frames, `np.random.default_rng(0)`, noise σ = 1 kWh/day, `y = 10 + 2·hdd`, `hdd` uniform 0–12):
  - `test_fit_recovers_signature`: 60 days → `abs(intercept − 10) < 1`, `abs(slope − 2) < 0.2`, `slope_fitted`.
  - `test_compare_detects_shift`: reference 28 days unchanged, current 28 days with `y ×1.2` → `15 < delta_pct < 25`, `significant()`.
  - `test_compare_no_shift_not_significant`: same signature both windows → `not significant()`.
  - `test_compare_despite_warmer`: reference hdd ≈ 10, current hdd ≈ 4 with `y ×1.1` → `raw_delta_pct < 0` and `delta_pct > 5`.
  - `test_fit_summer_reference_intercept_only`: reference hdd all 0 → `slope_fitted is False`, `slope == 0`, `compare(...)` CI finite.
  - `test_compare_flags_extrapolation`: reference hdd in 0–3, current hdd ≈ 10 → `extrapolated`.
  - `test_compare_component_missing_returns_none`: `heating_kwh` NaN for 15 of 28 current days → `None`.
  - `test_compare_partial_reference`: reference window with only 12 days of data → `Comparison` with `n_ref == 12`; with 8 days → `None`.
- [ ] **Step 2: Run** — expected FAIL.
- [ ] **Step 3: Implement** `fit_signature`, `Comparison`, `compare` with numpy `lstsq` and the variance formula from Design (intercept-only: `cov = [[σ²/n, 0], [0, 0]]`).
- [ ] **Step 4: Run** — expected PASS.
- [ ] **Step 5: Commit** `git commit -m "feat(scripts): energy signature fit and comparison"`

### Task 3: Windows, sentences, walk, CLI

**Files:**
- Modify: `scripts/analyze_energy_signature.py`
- Test: `tests/test_analyze_energy_signature.py`

**Interfaces:**
- Consumes: `build_daily`, `compare`, `backtest.data.load_inputs`, `backtest.data.load_weather(fetch_tail=...)`, `backtest.data.APPLIANCE_CSVS`, `backtest.data._csv`.
- Produces:
  - `windows(end: pd.Timestamp) -> dict[str, tuple[tuple[pd.Timestamp, pd.Timestamp], tuple[pd.Timestamp, pd.Timestamp]]]` keyed `"week"`, `"month"`, `"year"` per Design.
  - `render(kind: str, comp: Comparison, min_effect_pct: float = 5.0) -> str | None` — `None` unless `comp.significant(min_effect_pct)`. Copy (`{dir}` = "more"/"less", numbers rounded: % to integer, °C to 1 decimal):
    - week: `"Last 7 days: {abs(delta)}% {dir} {label} than your previous 4 weeks would predict at this weather ({temp_cur} °C vs {temp_ref} °C)."`
    - month: same with `"Last 4 weeks"` / `"the 4 weeks before"`.
    - year: if `sign(raw_delta_pct) != sign(delta_pct)`: `"Compared with a year ago you used {abs(raw)}% {raw_dir} {label}, but it was {abs(dT)} °C {warmer|colder} — weather-adjusted that is {abs(delta)}% {dir}."`; else `"Last 4 weeks: {abs(delta)}% {dir} {label} than a year ago, weather-adjusted ({temp_cur} °C vs {temp_ref} °C)."`
    - `label` = `"energy"` for `total_kwh`, else `"{component} energy"` (e.g. `"heating energy"`). Append `" (outside last year's temperature range — rough)"` when `extrapolated`.
  - `walk(daily: pd.DataFrame, cols: list[str], min_effect_pct: float = 5.0) -> pd.DataFrame` — one row per (end date, kind, col) with `delta_pct, ci_low_pct, ci_high_pct, significant`; end dates = every date in `daily`.
  - `main(argv: list[str] | None = None) -> int` — args `--data-dir` (default `backtest.env.DATA_DIR`), `--end YYYY-MM-DD` (default last date in daily frame), `--walk`, `--fetch-tail`, `--hdd-base 15`, `--min-effect 5`. Prints: (1) data coverage (history start/end, first date of each component); (2) per kind × col table: actual, expected, delta %, CI, raw %, temps, n, flags; (3) the rendered sentences; (4) with `--walk`: share of days with ≥ 1 significant insight per kind and overall, and mean significant insights per day per kind and overall (input for the vision's delivery queue; records and the queue itself are out of scope here).

- [ ] **Step 1: Write failing tests**
  - `test_windows_dates`: `end = 2026-11-30` → `week == ((2026-11-24, 2026-11-30), (2026-10-27, 2026-11-23))`, `month[0] == (2026-11-03, 2026-11-30)`, `year[1] == (2025-10-21, 2025-12-15)`.
  - `test_render_despite_sentence`: hand-built `Comparison` with `raw_delta_pct = −8.2, delta_pct = 6.4, temp_mean_cur = 7.0, temp_mean_ref = 2.8`, significant → `"Compared with a year ago you used 8% less energy, but it was 4.2 °C warmer — weather-adjusted that is 6% more."`
  - `test_render_not_significant_returns_none`.
  - `test_walk_counts_rows`: 90-day synthetic daily → rows only for end dates whose windows yield a `Comparison`, and `year` rows absent (history < 1 year).
  - `test_main_smoke`: synthetic `data_dir` (reuse the synthetic data-dir helper in `tests/test_backtest_data.py` + a tiny `regime_backtest_weather.pkl`) → `main(["--data-dir", str(d), "--walk"]) == 0`, captured stdout contains `"week"`.
- [ ] **Step 2: Run** — expected FAIL.
- [ ] **Step 3: Implement** the four functions; script header docstring with usage like `scripts/analyze_forecast_bias.py`; `if __name__ == "__main__": sys.exit(main())`.
- [ ] **Step 4: Run full suite** `.../bin/python -m pytest tests/ -q` — expected all pass (baseline 1609 passed on dev 145eb84, plus new tests).
- [ ] **Step 5: Commit** `git commit -m "feat(scripts): energy signature windows, insights and walk"`

### Task 4: Run on real data, document

**Files:**
- Create: `memory/project_energy_signature_findings_2026_12.md` (+ line in `MEMORY.md`, gitignored — never stage)
- Modify: `CLAUDE.md` (architecture `scripts/` list); vision doc stage 0 status, `CHANGELOG.md` (`[Unreleased]`, via `/changelog`)

- [ ] **Step 1: Refresh data** — ask the owner to run `scripts/pull_ha_data.py` if `data/` is older than 3 days (not allow-listed).
- [ ] **Step 2: Run** `.../bin/python scripts/analyze_energy_signature.py --walk`. Expected: exit 0, YoY rows present for end dates ≥ 2026-10-04 (reference needs ≥ 10 days after 2025-10-10).
- [ ] **Step 3: Record findings** in the memory file: per-kind significant-insight rate (the "daily insight" feasibility number), typical CI width per window, whether Nov '25 → Nov '26 shows a weather-adjusted shift, and whether the shift is consistent with the 2026-11-25 over-forecast diagnosis.
- [ ] **Step 4: Docs** — add `analyze_energy_signature.py` line to the `scripts/` block in `CLAUDE.md`; `/changelog` entry.
- [ ] **Step 5: Commit** `git commit -m "docs: energy signature analysis script"`; then merge to `train/next` per the shared workflow (offline script, no behaviour change).
