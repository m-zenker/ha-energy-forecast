# #133 Morning-Setpoint Jump — R1 Replay Verdict (2026-12-04)

Plan: `docs/superpowers/plans/2026-12-04-133-morning-setpoint-replay.md` (frozen rule, owner-approved 2026-12-04). Code: `backtest/experiments/setpoint_133.py`, `setpoint_133_score.py` (shadow arm code `9226c29eb629`; branch `feat/133-setpoint-replay` 6dfb924).

## Run

- Replay: every hourly predict capture 2026-11-09..12-03 against the model that served it. 648 processed, 19 without a reference model (excluded), **0 parity FAIL, 0 errors**. Base reproduces live on every scored origin.
- Score: target days 2026-11-10..12-03, 582 origins, 172 morning-step origins (`sp_step`), 23 days per EM context. Noise arm = `base` (pre-registered: arms are deterministic given the served model).

## Jump metric (primary; J = |Δ tomorrow| + |Δ rest of today| between consecutive hourly origins, kWh)

| arm | step_J | other_J | step vs base | other vs base | jump rule |
|---|---|---|---|---|---|
| base | 2.270 | 1.146 | — | — | — |
| spprofile (A) | 1.129 | 1.048 | −50.3 % | −8.6 % | PASS (limit 1.135, by 0.006) |
| tpcap (B) | 2.186 | 1.105 | −3.7 % | −3.6 % | FAIL |
| noss (diagnostic) | 1.072 | 0.785 | −52.8 % | −31.5 % | PASS |

`tpcap` binds at 45 % of step origins (it clips the first forecast hours), but the 48 h plateau that carries the jump sits below the training q99 caps (12-03 model: `thermal_pressure` 0.417, `_max` 1.5, `_cop` 0.118; training max of `_max` is 3.0, not the 0.72 noted 2026-10-19).

## EM decision rule (accuracy guard)

| context | arm | day_abs | night_abs | mae3 | day_bias | night_bias |
|---|---|---|---|---|---|---|
| today@06 | base | 1.44 | 4.16 | 0.96 | 0.53 | 3.96 |
| | spprofile | 1.43 | 3.37 | 0.88 | 0.57 | 3.12 |
| | tpcap | 1.48 | 4.13 | 0.96 | 0.50 | 3.93 |
| | noss | 1.56 | 2.63 | 0.82 | −0.24 | 2.35 |
| tomorrow@18 | base | 1.83 | 2.51 | 0.91 | 1.23 | 2.44 |
| | spprofile | 1.92 | 2.55 | 0.94 | 1.43 | 2.54 |
| | tpcap | 1.84 | 2.50 | 0.92 | 1.17 | 2.37 |
| | noss | 1.72 | 1.92 | 0.83 | 0.28 | 1.18 |

| arm | verdict | score (kWh) | better beyond noise | failed | cold-day bias (base +18.2 %) |
|---|---|---|---|---|---|
| noss | PASS | 7.83 | today@06 night, mae3; tomorrow@18 night, mae3 | — | +10.9 % |
| spprofile | FAIL | 9.28 | today@06 night, mae3 | cold_gate | +19.2 % |
| tpcap | FAIL | 9.96 | — | cold_gate | +18.0 % |

Base score 9.94 kWh (day + night |error| summed over the two decision runs).

## Decision (frozen rule)

**No candidate is eligible.**
- `spprofile` (A) passes the jump test by a hair and improves the dawn-plan night window (−0.79 kWh), but makes tomorrow@18 slightly worse and leaves the cold-day bias above base (+19.2 % vs +18.2 %) → `cold_gate` fails.
- `tpcap` (B) neither removes the jump nor changes accuracy.
- `noss` (diagnostic: the #107 fade decays the deficit to 0 instead of to the 24 h steady deficit) is the only arm that passes the EM rule and halves the jump: score −2.1 kWh per decision day, night error −1.5 kWh at 06 h and −0.6 kWh at 18 h, cold-day bias +18.2 → +10.9 %. By the plan it can only be recommended with a separate owner click.

## Caveats

- 23 days, all in the 2026 cold onset; the investigation that motivated #133 used 11-25..12-04 of the same window (the arms were fixed before any scoring, but the days are not a blind holdout).
- `noss` overlaps #120: both shrink the thermal-pressure signal. Step 9 (≥ 2026-12-10) scores `droptp` / `droptp_nb` on the EM rule; R2 can rank `noss` beside them on accuracy only (shadow logs 4 origins per day, so no jump metric for `droptp*`).
- `noss` is a one-constant change in live code (`DEFICIT_STEADY_MIN_ROWS` or removing the steady term), forecast-changing, own window.
