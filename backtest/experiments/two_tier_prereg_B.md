# Two-tier programme — pre-registration amendment B (holdout B, prospective shadow scoring)

Committed 2026-12-15, before target day 2026-12-16. Binding together with `two_tier_prereg.md`. Decided by the owner on
2026-12-15 after an independent review of the plan (`docs/superpowers/plans/2026-12-15-two-tier-holdout-b-shadow.md`).

code_hash: c0f3ce03394db100

Frozen files: `backtest/daily_anchor.py`, `backtest/two_tier_holdout.py`, `backtest/two_tier_shadow.py`. The scorer
returns INCONCLUSIVE if their hash differs from the line above. Looks run from the tag `two-tier-holdout-b`.

## Deviations from the spec, stated

- The shadow `base` is the live model (parity-enforced), so it cannot be pinned. Epochs (below) replace the pinned base.
- Length is not sized from the lean dev SD (≈ 350 days). The owner chose a two-look design (28 / 56 days) for a
  reversible change, using the capture-frame / live day-level SD (≈ 10–11 %/day). Holdout A's gain is not used.
- Guardrail change, motivated by the pre-window pilot (target days 2026-11-26 → 12-13, before this window, no holdout-B
  day seen): the "no new opposite-sign day/night pair" rule is report-only. Live base over-forecasts in both windows,
  and C shrinks |bias| in both (day −26 %, night −32 %) while the day bias crosses zero (+0.53 → −0.27 kWh/day). The
  per-window |bias| tolerances remain the guardrail.

## Estimand and arms

The effect of C on the forecast that is live at decision time; it moves with the base (pilot on live base −12 %,
holdout A on the capture-frame base −2.9 %).

- `C-live-prop` (primary), `C-drift-prop` (report). w = 0.5, base 15 °C, ridge α = 1; target-day temperature and
  sunshine from the served forecast of each origin's predict capture; daily model fitted on observed data before
  the row's `cutoff`.
- Report only: `s1` vs base (a separate model lineage, not seed noise); C on `droptp_nb` vs `droptp_nb`.

## Window, population, epochs

- Target days from **2026-12-16**; day-ahead (lead ≥ 24 h). An origin is used only if base parity is PASS, served
  weather exists and every compared arm has rows (filtered before day-ahead selection).
- Population: days on which C changed the forecast at ≥ 1 scored origin (known from the served forecast).
- Epochs start at each live deploy whose tag changes
  `apps/energy_forecast/{model,physics,clustering,heating_season,energy_forecast,ha_data,weather}.py` versus the
  previously deployed tag (`--deploys`), or that changes a forecast-relevant live `apps.yaml` key
  (`drop_feature_groups`, `weight_halflife_days`, `enable_regimes`, `regime_count`, `origin_known_fills`, any
  physics/heating key; `--extra-epoch`).

## Statistic and looks

- Paired per-day `mae3` difference in kWh (C − base); z = mean / max(SE_iid, SE_Newey–West lag 3). Δ % is the effect
  size only.
- **Look 1** at 28 population days and ≥ 14 cold days (kit COLD_C): **PASS** if z ≤ −2.80, the newest epoch has ≥ 14
  population days with Δ < 0, and all guardrails hold; **FUTILE** if pooled Δ ≥ 0; else **CONTINUE**.
- **Look 2** (only after CONTINUE) at 56 population days: **PASS** if z ≤ −1.98 under the same conditions, else **FAIL**
  (C does not ship).
- Fewer than 28 days or 14 cold days: INCONCLUSIVE.
- Guardrails (fixed tolerances = holdout-A jit floors, at least 2 %): cold-day |bias| Δ ≤ +2.6 %, day-window |bias|
  Δ ≤ +10.2 %, night-window |bias| Δ ≤ +2.0 %, newest-epoch `mae3` Δ ≤ +2.1 %.
- PASS → C goes into the app behind a flag, with live accuracy tracking as the rollback check. Every scored day is spent;
  nothing is tuned between looks.
