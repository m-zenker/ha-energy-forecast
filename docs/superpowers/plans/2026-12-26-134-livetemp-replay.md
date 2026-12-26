# #134 Live outdoor temperature: offline replay arm

**Goal:** decide with fresh data whether correcting the first hours of the temperature forecast with a live station value is worth building.

**Base branch:** `dev` (same app code as live on 2026-12-26). **Size:** S. **Risk tags:** NONE (new files under `backtest/`, not deployed; the app does not change).
**Approval:** owner 2026-12-26 ("Continue with the live temperature outdoor test").

## Change against the roadmap: replay instead of a nightly shadow arm

The arm needs no training: same model, corrected `temp_c`. Everything it needs is stored already: each predict capture holds the served inputs, and Home Assistant keeps the station's hourly means without limit (complete since 2026-10-20).

- Nothing has to be collected first. The window 2026-11-15..12-12 was used for the estimate; fresh data starts on 2026-12-13, so four weeks are complete on 2027-01-10 instead of early February.
- `backtest/shadow.py` and the other `ARM_FILES` stay untouched. A new arm there would change the arm-code hash and mix the running two-tier window.

## The arm

At an origin in hour `h`: `offset = station mean of hour h-1 − mean of the served temp_c at h-1 and h`. The served `temp_c` gets the full offset for leads 0–2 and a linear fade to 0 at lead 6 (the app's `SENSOR_FULL_TRUST_HOURS`, `SENSOR_BLEND_HOURS`). Past rows, other weather columns and the heating projection stay as served. No station value for hour `h-1`: the forecast stays as it is. The station is not calibrated (Open-Meteo reads 0.1 °C below it, MAE 0.5).

## Decision rule (fixed 2026-12-26, before any fresh result was read; do not tune afterwards)

Origins: every hourly predict capture from 2026-12-13 on whose replay reproduces live. Target: the model's own actuals.

| Check | Condition |
|---|---|
| Enough data | ≥ 28 origin days, and offsets above 2 °C on ≥ 5 days; otherwise INCONCLUSIVE |
| Better intraday | 3 h-block MAE over leads 0–5 at least 1 % below base, day-bootstrap 95 % CI below 0 |
| Better when it matters | the same MAE lower on origins with an offset above 2 °C |
| No harm to EM | step-9 EM rule: all six metrics (06 h and 18 h run) non-inferior, seed arm `s1` from the shadow rows as noise |
| No harm to the next day | next-day swing at most 2 % above base; distance from the #118 bias gate at most 0.5 points larger |

PASS = all. The step-9 rule itself cannot show a gain here: its day window at 06 h starts at lead 3 and its totals cover 24 h. That is why "better" is judged on the first six hours.

`report` prints no fresh error figures before both data conditions hold, only the counts.

A PASS does not ship anything: a source config key waits for v1.0 (ROADMAP #134).

## Files

- `backtest/livetemp.py`: `fetch` (station hourly means from HA, read-only, entity id as argument so no location ends up in the repo), `run` (replay, one rows file per capture, idempotent), `report` (used window for information, fresh window by the rule above).
- `tests/test_backtest_livetemp.py`: correction shape and causality, no change without a station value, inputs not modified, each rule check, no fresh figures before the data conditions hold.
- `backtest/README.md`: how to run it. `ROADMAP.md` #134: status and new date.

## Verification

1. Tests, ruff, full suite.
2. Run on all captures; base must reproduce live (parity) on every origin used.
3. Used window: compare with the estimate of 2026-12-12 (−1.6 % overall, −8 % on large misses).
