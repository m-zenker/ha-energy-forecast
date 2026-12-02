# Energy Insights Stage 0b — bias fix, records, delivery queue (record of work)

**Spec:** `docs/superpowers/specs/2026-12-01-energy-insights-vision.md` · **Follows:** `2026-12-01-energy-signature-analysis.md` · **Branch:** `feat/energy-signature-analysis` (scripts only, offline; owner-authorised autonomous run 2026-12-01).

## Problem

Stage 0 showed that weather-adjusted week/month deltas correlate with the temperature difference between windows (corr(dT, delta) −0.39 week / −0.65 month for the total): colder windows read as "more than expected". The walk insight rate was therefore inflated.

## Experiments (scratch, real `data/` 2025-10-11 … 2026-11-29; heating-season rows)

| Variant | week total | month total | month heating | Verdict |
|---|---|---|---|---|
| linear HDD (stage 0) | −0.39 | −0.65 | −0.71 | biased |
| quadratic | −0.40 | −0.66 | −0.64 | curvature is not the cause |
| strict extrapolation guards (range, p10–p90, ±3 HDD analog days) | −0.31 … −0.55 | −0.60 … −0.89 | — | no help, fewer rows |
| slope from trailing 120/365 days | +0.06 … −0.21 | −0.23 … −0.64 | −0.81 … −0.88 | fixes total, breaks heating |
| global quadratic shape × local level | −0.35 | −0.42 | −0.51 | no |
| **2-day EWM-smoothed HDD** | **−0.05** | −0.48 | −0.15 | fixes week (building thermal mass) |
| **+ trailing self-calibration** | **+0.08** | **−0.11** | n/a yet | chosen |

Interpretation: week windows were biased by thermal inertia (consumption follows a smoothed temperature); month windows mostly by real seasonal behaviour that weather alone cannot separate with one year of data. The remaining bias is removed empirically: the method's own past deltas, regressed on dT, define what is "usual".

## Decisions (implemented)

- `build_daily` adds `hdd_s` (EWM, half-life 2 days, over calendar days); `compare`/`fit_signature` regress on it.
- Interval uses a Student-t quantile (`t_quantile`, Cornish-Fisher, stdlib only) instead of z = 1.645.
- `calibrate()`: per (kind, col), trailing only, past rows ending ≥ 28 days earlier, ≥ 30 of them; `adj_delta_pct = (1+delta)/(1+usual) − 1`; insight when the residual lies outside the past 5–95 % band, `|adj| ≥ 5 %`, and `|adj|` exceeds the comparison's own interval half-width (keeps noisy DHW/appliance windows quiet). Uncalibrated rows never become insights.
- Records (`find_records`): highest/lowest day per scope lifetime / 365 d / calendar year, ≥ 60 days of data per scope, scopes with identical data reported once.
- Delivery queue (`simulate_queue`): one insight per day; shelf life record 1 d, week 2 d, month 7 d, year 14 d; newer insight replaces a queued one of the same kind/col; cooldown per kind/col/sign 0/7/14/28 d; priority record > week > month = year, then strength.
- Current-window window coverage rule (stage 0): a comparison needs data on ≥ 70 % of the current window's days.

## Result (walk, 357 end dates)

- Calibrated insights on 28.9 % of days (0.34/day); raw CI test 44.5 % (0.74/day).
- Queue over 398 days: 146 insights found, 54 shown → **13.6 % of days** with something to show (vision target ≥ 90 %). Records 22 shown, week 20, month 12; max delay of short-term insights 1 day.
- Today (2026-11-29): no calibrated insight; YoY total −0.1 % weather-adjusted (smoothed HDD).

## Known gaps → next steps

1. **Heating-season onset** produces "53 % more energy than usual" (2026-11-01): calibration rows come from summer. Needs a season-aware calibration (e.g. separate heating/non-heating calibration pools, or the `heating_active` signal).
2. **Heating can't be calibrated yet** in winter (sub-meter since 2026-03-18; no past heating-season rows). Self-resolves after this winter.
3. **YoY** never calibrates with one year of history (55 rows); raw YoY bias +0.80 on 34 rows — treat YoY as uncalibrated until year 2.
4. **Coverage 13.6 % ≪ 90 %**: insights come in runs and are correctly de-duplicated. Reaching the target needs more families (vision stage 3): weekly records, weather-adjusted records, night base load / standby drift, DHW per day, appliance runs, streaks.
5. Deferred minors from the stage-0 review: 25 h DST day arrives as 24 rows; appliance add-back after clip(0) can overstate the total.
