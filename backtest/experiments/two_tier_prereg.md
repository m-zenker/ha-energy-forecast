# Two-tier programme — pre-registration
Committed before any dev run (2026-12-15). Copied verbatim from the design spec; nothing here is changed after
the first dev result exists. Interpretations fixed now:
- C1 trains on complete heating days only (mean T < 15 °C); non-heating days get no weight and are not reconciled.
- The C seed check compares `C…@s1` with `base@s1` and `C…@s2` with `base@s2` (same-seed pairs).
- Seed floor of a segment = the largest |Δ%| of `base@s1`, `base@s2` vs `base` in that segment and metric.
- Guardrail "not worse beyond floor" = arm Δ% ≤ +floor; |bias| guardrails use Δ|bias|%.
- Day window = target-day hours 09–17, night window = hours 00–08 and 18–23 (lean rows cover one day).
- Cold = the kit's `cold` flag (daily mean ≤ 10 °C).

## Data tiers (locked)

Data pulled 2026-12-14 22:55 UTC. Lean runs use `--no-fetch` (weather cache to 2026-11-29 covers dev).

| Tier | Target days | Use |
|---|---|---|
| Burn-in | 2025-10-10 → 2026-01-07 | training history only |
| **Dev** | 2026-01-08 → 2026-11-15 (`excluded_ranges.csv` honoured by `load_inputs`) | all loop scoring |
| **Dev-current-season** (segment of Dev) | 2026-10-01 → 2026-11-15 | post-insulation regime guardrail |
| **Holdout A** (locked) | 2026-11-16 → 2026-12-13 | scored once, finalists only, capture frame |
| **Holdout B** (prospective) | from shadow start, length from the power rule below | decision run, owner-started |

Rules: nothing joins holdout-A actuals or errors before the single holdout-A run (no `--repro`, whose window is the
last 28 days = holdout A). Dev fold training uses rows before each fold start only. A scored holdout is spent; a
failure is reported, never tuned against. Holdout A was partly inspected in earlier #118/#120 work: it is a no-harm
check, not confirmation.

Building context: the west facade was insulated in Sept 2026 (heating slope about 2.1 → 0.9 kWh/K). Season-1 cold
days are the old regime; the current-season segment is the one that matters for #118.

## Arms

- `base`, `base@s1`, `base@s2` (lean), `jit` (capture frame).
- **C1 daily model** — weighted ridge, fitted once per fold at the fold start (same staleness as base), on complete
  (24 h) *heating* days only (non-heating days get no weight; C does not touch them): heating degree-hours `Σ max(0, 15 − T_h)` (15 °C = the model's `hp_heating_degree` cutoff),
  sunshine total, weekday/holiday dummies, mean daily load of the 7 complete days ending D−2. Two weightings:
  - `C1-live`: exponential, half-life 90 days (as live).
  - `C1-drift`: exponential over *heating days* (days with mean T < 15 °C), half-life 30 heating days, so the HDD slope
    tracks the current regime.
- **Reconciliation** (on unmasked 24 h base predictions, full future days only; on days with mean T ≥ 15 °C, `D* = Σp`):
  `D* = w·D_daily + (1−w)·Σp_h`, **w = 0.5 pre-registered** (grid {0.25, 0.75, 1.0} reported as sensitivity only).
  - `prop`: `p'_h = p_h · D*/Σp_h`.
  - `heat`: additive, heating-shaped: `p'_h = max(0, p_h + (D* − Σp)·g_h/Σg)`, `g_h = max(0, 15 − T_h)`.
  - Arms: `C-live-prop`, `C-live-heat`, `C-drift-prop`, `C-drift-heat` (4 iterations).
- **C seed check**: every C arm is also applied to `base@s1`/`base@s2` and compared with the same-seed base.
- **C weather noise** (`…@noisy`): C1's inputs for day D use temperature + one per-(day, origin) offset ~ N(0, 1.2 K),
  seeded by (day, origin); compared against *clean* base (conservative). Sunshine stays perfect (accepted bias).
- **B0**: base without `lag_1h, lag_2h, lag_6h, lag_12h` — `Arm(drop=SHORT, patch=…LAG_HOURS→[24,48,72,168,336])`
  (both are needed: the lags are static `_FEATURES_BASE` names that `train()` re-adds from `LAG_HOURS`).
  **B1**: capture frame only, blend of stored rows — base for lead < 13 h, B0 for lead ≥ 13 h; scored on **all
  leads** (`min_lead=0`, by lead bucket), since day-ahead scoring cannot tell B1 from B0. Budget: B0, B1.

## Pre-registered metrics and rules

- Primary: paired Δ`mae3` vs base on Dev, ALL, (fold, ISO-week) block bootstrap 95 % CI (`backtest/score.py`).
- Secondary: `daily_abs`, `mae`; segments ALL / COLD / WARM / current-season.
- Guardrails (each relative to base, "beyond floor" = beyond the largest seed-arm Δ for that segment):
  1. cold-day |bias| not worse beyond floor, on Dev **and** on Dev-current-season;
  2. current-season Δ`mae3` not worse beyond floor;
  3. day window (09–18) and night window (18–09) |bias| not worse beyond floor, with no new opposite-sign pair;
  4. WARM Δ`mae3` not worse beyond its floor. Interval coverage: report-only (holdout A).
- **Finalist rule**: Δ`mae3` ≤ −3 %, CI upper < 0, all guardrails; C additionally: same-sign Δ ≤ −3 % on all three
  seeds and Δ < 0 under weather noise; B: |Δ| beyond the seed floor. At most 2 finalists; if 2, the first by Δ`mae3`
  is primary for holdout B.
- Budget: C ≤ 6 iterations (4 arms + 2 spare for a pre-declared fix), B ≤ 2. Each iteration is logged before it runs
  (hypothesis, predicted size) and after (result) in `data/analysis/two-tier-sim/LOOPLOG.md`, failures included.
  Dev effects are optimistic (multiple looks); holdout B is the protection.
- **Holdout A (once, only if a finalist exists)**: capture frame, arms base, jit, finalists; report Δ with CI and
  `cold_gate`. Pass = point Δ`mae3` ≤ +2 % and CI lower bound < +5 % and guardrails 1–3. Fail → the finalist does
  not go to holdout B.
- **Holdout B length**: days needed for 80 % power to detect half the finalist's dev Δ`mae3` (winner's-curse shrink),
  from the dev day-level paired SD; at least 28 days and 14 cold days. Pass = Δ`mae3` CI upper < 0, beyond the jit
  floor, guardrails. Start and end are owner decisions; the end becomes a dated PM check.

