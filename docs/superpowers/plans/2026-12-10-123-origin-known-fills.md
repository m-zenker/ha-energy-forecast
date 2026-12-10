# #123 Item 3 — Origin-Known Fills — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stop feeding the model placeholder values for consumption it cannot know yet, which is what makes the live forecast run about 19 % high on cold days.

**Architecture:** Two serve-time rules in `EnergyForecastModel._prepare_prediction_X`, behind one code constant that is on by default: hold `rolling_std_24h` at its value at the forecast origin, and fill `lag_1h/2h/6h/12h` hour by hour from the model's own point forecast. Point forecast, P10/P90, SHAP and scenarios share that feature matrix, so all of them pick it up. No retrain, no config key, no sensor or service change.

**Tech Stack:** Python 3.13, pandas, LightGBM, pytest; `backtest.walkforward` and `backtest.em_score`.

**Spec:** `docs/analysis/2026-12-09-feature-projection-audit.md`, including its 2026-12-10 addendum (§7), which drops the third `fullfix` rule.

OWNER-APPROVED docs/superpowers/plans/2026-12-10-123-origin-known-fills.md 2026-12-10

**Base branch:** `dev`. Branch `feat/123-origin-known-fills`, own worktree. **Size:** S–M. **Risk tag:** BEHAVIOUR (forecast-changing, own `/pm evening` window).

## Scope decision: two rules, not three

The audit's `fullfix` had a third rule: from 24 h ahead, copy the sub-meter lags and `lag_24h_tgated` from 24 rows earlier. An ablation on the same walk-forward (target days 11-10..12-08, day-ahead table n = 28) shows it does not help:

| arm | EM verdict (noise `s1`) | EM score | 3 h MAE | daily abs | cold-day bias | swing range | hourly P10–P90 cover |
|---|---|---|---|---|---|---|---|
| base (live) | — | 9.11 | 0.990 | 4.64 | +19.2 % | 5.52 | 0.73 |
| `fullfix` (3 rules) | PASS | 7.17 | 0.861 | 2.61 | +1.8 % | 4.00 | 0.68 |
| **`fullfix_nohold` (this plan)** | **PASS** | **7.17** | **0.837** | **2.46** | **+3.6 %** | **3.89** | 0.67 |

- `fullfix` against this plan: 3 h MAE +2.8 % (95 % CI +0.5..+6.5), worse on 19 of 28 days. The EM windows barely see the rule (they end 24 to 27 h ahead), so the EM score cannot separate the two.
- Cold-day bias stays inside the #118 gate (−12 .. +6 %) either way.
- **Not blind:** the same 28 days chose the rules and the scope. The holdout is the post-deploy check below.

**What gets worse** (same walk-forward):
- **Daytime 09–18 h:** |error| rises by 0.11 kWh (`today@06`) and 0.17 kWh (`tomorrow@18`), inside the rule's 0.2 kWh margin. From 11-24 on it is 0.28 and 0.34 kWh, and the daytime then runs low (−0.7 and −1.1 kWh). The night gain in the same half is far larger (`today@06` 4.20 → 2.06 kWh).
- **Days of 30 kWh or more** (8 days): |error| improves, 5.2 → 3.0 kWh, but bias turns from +5.1 to −1.3. Three days now under-forecast by about 5 kWh: 11-27, 12-06 and 12-08 (base +3.2, −0.2, +0.5).
- **No-harm check, January to March 2026** (added 2026-12-10, ROADMAP "Generic changes only"; target days 01-15..03-31, 64 and 57 days, capture `20261209T180124874168Z`): **PASS**, no failed check. Score 8.86 kWh, bias −3.7 % against −6.8 %; night-window |error| 2.42 → 2.03 (`today@06`) and 2.20 → 1.86 kWh (`tomorrow@18`), day window and 3 h MAE also lower. March alone is neutral in the decision windows (within 0.1 kWh), but its day-total |error| is 1.90 → 2.30 kWh. On the 20 days of 30 kWh or more the mean bias is −6.4 without and −5.1 kWh with the fills; 13 and 12 of them are below −5 kWh. So the high-load watch can trigger in deep winter without the fills being the cause: compare it with the fills-off run before acting.
- **Hourly P10–P90 coverage:** 0.73 → 0.67.

## Global Constraints

- Constant: `ORIGIN_KNOWN_FILLS = True` in `const.py`, imported into `model.py` like `KEEP_NAN_LAG_ROWS`. Tests and backtests patch `energy_forecast.model.ORIGIN_KNOWN_FILLS`; patching `const` has no effect.
- With the constant off, output must equal today's code exactly. Training code is not touched.
- `rolling_mean_24h`, `rolling_mean_7d`, `lag_24h_tgated`, sub-meter features and `dhw_buffer_temp` keep their current fills.
- Recursion: for row `i` and lag `L` with `i >= L`, always overwrite `lag_Lh` with the point forecast of row `i - L`, even when a value is present (it would be the partial current hour). Rows with `i < L` are never touched.
- A failure in the recursion must never stop a forecast: log one WARNING and serve the same-hour means as today.
- Do not edit `backtest/walkforward.py`, `regime_arms.py`, `shadow.py`, `capture_replay.py` or `env.py`. They are hashed as shadow arm code; a change makes `em_score` refuse the rows behind the step-9, #133 and #106 readings.
- **Do not merge into `train/next` before the ship evening (Task 4).** The shadow container runs the code in `.worktrees/train`; merged early, its `base` no longer reproduces live and every new origin fails parity.
- Tests: `/home/jovyan/my_envs/ha-energy-forecast/bin/python -m pytest tests/ -q`. Walk-forward: `/home/jovyan/my_envs/ha-energy-forecast-live/bin/python`.

## Review Focus

1. **Meter outage:** actuals end hours before the origin → row 0 keeps its same-hour mean, later rows chain from the forecast, everything finite (Task 1).
2. **Very short history:** fewer than 12 actual hours before the origin → `rolling_std_24h` falls through to the training median instead of holding a fake 0 (Task 1).
3. **Partial current hour present in `recent_actuals`** → never used as `lag_1h` of the next hour (Task 1).
4. **scikit-learn fallback engine** → recursion works without LightGBM-only arguments (Task 1).
5. **Prediction raises or returns NaN mid-recursion** → whole horizon falls back, never a half-filled mix (Task 1).

---

### Task 1: The two fill rules

**Files:**
- Modify: `apps/energy_forecast/const.py` (after `KEEP_NAN_LAG_ROWS`), `apps/energy_forecast/model.py` (`_add_lag_and_rolling_prediction` ~2294; `_prepare_prediction_X` ~1282, between `X = feat_df[self.feature_cols].fillna(0)` and the `thermal_pressure_net` block)
- Test: create `tests/test_origin_known_fills.py`; modify `tests/test_model.py` (`test_rolling_std_24h_is_not_flat`, `TestHodLagFill`)

**Interfaces:**
- Produces: `const.ORIGIN_KNOWN_FILLS: bool`; `model._RECURSIVE_LAGS = (1, 2, 6, 12)`; `EnergyForecastModel._fill_short_lags_recursive(self, X: pd.DataFrame) -> pd.DataFrame` (returns a new frame; returns `X` itself when `self.model is None`, no recursive lag is in `X`, or the recursion failed).

- [ ] **Step 1: Write the failing tests** in `tests/test_origin_known_fills.py`. Import `numpy as np`, `pandas as pd`, `pytest`, `from energy_forecast import model as mm`, `EnergyForecastModel` and `_add_lag_and_rolling_prediction` from `energy_forecast.model`, and `_make_future_df`, `_make_actuals`, `_make_trained_model` from `tests.test_model`. The stub predicts `log1p(1 + 0.5·lag_1h)`, so the expected chain is known:

```python
class _Stub:
    def __init__(self, fail_at=None, value=None):
        self.calls, self.kwargs, self.fail_at, self.value = 0, [], fail_at, value

    def predict(self, X, **kwargs):
        self.kwargs.append(kwargs)
        self.calls += 1
        if self.fail_at is not None and self.calls > self.fail_at:
            if self.value is None:
                raise RuntimeError("boom")
            return np.full(len(X), self.value)
        return np.log1p(1.0 + 0.5 * X["lag_1h"].to_numpy(dtype=float))


def _stub_model(tmp_path, stub, engine="LightGBM"):
    m = EnergyForecastModel(tmp_path)
    m.model, m.engine, m._log_transform = stub, engine, True
    m.feature_cols = ["lag_1h", "lag_2h", "temp_c"]
    return m


def _x():
    return pd.DataFrame({"lag_1h": 9.0, "lag_2h": 8.0, "temp_c": 5.0}, index=range(48))


def test_std_is_held_at_the_origin_value():
    a = _make_actuals(200, noise=1.0)
    std = _add_lag_and_rolling_prediction(_make_future_df(), a)["rolling_std_24h"]
    assert std.nunique() == 1
    assert std.iloc[0] == pytest.approx(a["gross_kwh"].iloc[-24:].std())


def test_std_is_nan_below_12_actual_hours():
    out = _add_lag_and_rolling_prediction(_make_future_df(), _make_actuals(10))
    assert out["rolling_std_24h"].isna().all()


def test_partial_current_hour_does_not_count_towards_the_12_hours():
    a = _make_actuals(11)
    partial = pd.DataFrame({"timestamp": [_make_future_df()["timestamp"].iloc[0]], "gross_kwh": [0.01]})
    out = _add_lag_and_rolling_prediction(_make_future_df(), pd.concat([a, partial], ignore_index=True))
    assert out["rolling_std_24h"].isna().all()


def test_flag_off_keeps_the_decaying_std(monkeypatch):
    monkeypatch.setattr(mm, "ORIGIN_KNOWN_FILLS", False)
    out = _add_lag_and_rolling_prediction(_make_future_df(), _make_actuals(200))
    assert out["rolling_std_24h"].iloc[25:].abs().max() < 1e-6
    assert out["rolling_std_24h"].iloc[0] > 0.1


def test_lags_follow_the_point_forecast(tmp_path):
    x = _x()
    out = _stub_model(tmp_path, _Stub())._fill_short_lags_recursive(x)
    # p0 = 1 + 0.5·9 = 5.5; p1 = 1 + 0.5·5.5 = 3.75; p2 = 2.875
    assert out["lag_1h"].iloc[:4].tolist() == pytest.approx([9.0, 5.5, 3.75, 2.875])
    assert out["lag_2h"].iloc[:4].tolist() == pytest.approx([8.0, 8.0, 5.5, 3.75])
    assert (out["temp_c"] == 5.0).all()
    pd.testing.assert_frame_equal(x, _x())  # input not mutated


@pytest.mark.parametrize("stub", [_Stub(fail_at=5), _Stub(fail_at=5, value=np.nan)])
def test_failure_mid_recursion_serves_the_old_fill(tmp_path, stub, caplog):
    out = _stub_model(tmp_path, stub)._fill_short_lags_recursive(_x())
    pd.testing.assert_frame_equal(out, _x())
    assert sum("recursive" in r.message.lower() for r in caplog.records) == 1


def test_sklearn_engine_gets_no_lightgbm_arguments(tmp_path):
    stub = _Stub()
    _stub_model(tmp_path, stub, engine="sklearn GBR")._fill_short_lags_recursive(_x())
    assert stub.calls > 0 and all(k == {} for k in stub.kwargs)


def test_no_recursive_lag_in_the_model_means_no_prediction(tmp_path):
    stub = _Stub()
    _stub_model(tmp_path, stub)._fill_short_lags_recursive(_x()[["temp_c"]])
    assert stub.calls == 0
```

Add these with a real trained model (`_make_trained_model`), each asserting on the `X` of `_prepare_prediction_X` and the output of `predict(..., _prepared=(hours, X))`. Build `actuals` as 200 hourly rows ending at `hours[0] - 1 h`. Freeze the clock for the whole test with `backtest.env.frozen_now` (a run across an hour change would otherwise shift the rows), and build the forecast frame from the frozen hour:
  - `test_served_lag_equals_published_forecast`: for `L` in 1, 2, 6, 12: `X[f"lag_{L}h"].iloc[L:]` equals `predicted_kwh.iloc[:-L]` (`assert_allclose`, `rtol=0, atol=1e-9`); `X.attrs["thermal_pressure_net"]` exists.
  - `test_partial_current_hour_is_not_used`: append a row at `hours[0]` with `gross_kwh=0.01` → `X["lag_1h"].iloc[1]` equals `predicted_kwh.iloc[0]`.
  - `test_meter_outage_stays_finite`: drop the last 10 actual rows → `X` all finite; `X["lag_1h"].iloc[0]` equals the same-hour mean of the remaining last 168 rows; `lag_1h.iloc[1:]` equals `predicted_kwh.iloc[:-1]`.
  - `test_flag_off_serves_same_hour_means`: flag patched off → `X["lag_1h"].iloc[5]` equals the same-hour mean.
  - `test_intervals_and_scenario_run`: `predict_intervals` is finite with `low_kwh <= high_kwh`; `predict_scenario(..., schedule={})["predicted_kwh"]` equals `predict(...)["predicted_kwh"]`.

- [ ] **Step 2: Run them.** `pytest tests/test_origin_known_fills.py -q` → FAIL (`ORIGIN_KNOWN_FILLS` and `_fill_short_lags_recursive` missing).
- [ ] **Step 3: Implement.**
  - `const.py`: the constant, with a comment saying what it does, that it changes forecasts, and that `False` is the rollback.
  - `_add_lag_and_rolling_prediction`: with the flag on, `rolling_std_24h` is the first row's value for every row, or NaN when fewer than 12 non-NaN actuals lie in the 24 h **before** the first future timestamp. (The scored arm gave 0 there, as training does. This is a deliberate difference; it never occurs in the scored data.) Update the "sliding window projection" comment block, which describes the old behaviour for std.
  - `_fill_short_lags_recursive`: work on a float copy of the `lag_{L}h` columns, predict one row at a time as a one-row DataFrame with the columns of `X`, back-transform exactly as `predict()` does (`expm1` when `_log_transform`, then floor at 0). Pass `num_threads=1` only when `self.engine == "LightGBM"` (48 one-row calls take 0.04 s instead of 0.2 s). Check for a non-finite prediction **before** flooring (`max(0.0, nan)` is `0.0` in Python and would hide it) and treat it as a failure. Catch `Exception`, log `"Recursive short-lag fill failed (%s) — serving same-hour means"` at WARNING and return the unmodified `X`.
  - `_prepare_prediction_X`: call it when the flag is on, after every other feature is final.
- [ ] **Step 4: Move the tests that pin the old fills** to the flag-off path. In `test_model.py`, these patch `energy_forecast.model.ORIGIN_KNOWN_FILLS` to `False`, assertions unchanged: `test_rolling_std_24h_is_not_flat`, `TestHodLagFill`, `TestRegimeGolden::test_golden_regime_kwh_and_predictions`, `TestKeepNanLagRows::test_flag_off_matches_golden`. Do **not** regenerate the two golden fixtures: with the flag off they prove that today's output is unchanged.
- [ ] **Step 5:** full suite → PASS. A review prototype broke exactly the tests named in Step 4. If any other test fails, report it; do not adjust numbers.
- [ ] **Step 6:** commit `feat(#123): fill unknown short lags and 24h std from origin-known values`.

### Task 2: Replay tool and equality gate

Proves on real data that the shipped code is the arm that was scored, and provides the post-deploy holdout.

**Files:**
- Create: `backtest/experiments/origin_known_fills.py`
- Test: `tests/test_backtest_origin_known_fills.py`
- Modify: `backtest/README.md` (short section after "Cold-bias candidates")

**Interfaces:**
- Consumes: `model.ORIGIN_KNOWN_FILLS`; `walkforward.main(argv)`; `em_score.em_score_rows(rows, actuals, daily_temp, since, ref, noise)`, `em_score.report(res)`.
- Produces:
  - `fills(on: bool) -> ContextManager` patches the model-module constant.
  - `load(out: Path) -> pd.DataFrame` reads `<out>/off/wf_base_*.pkl` as arm `base`, `<out>/off/wf_s1_*.pkl` as `s1`, `<out>/on/wf_base_*.pkl` as `fills`. It raises `FileNotFoundError` when one is missing and `ValueError` when a pattern matches more than one file.
  - CLI `run CAPTURES --fills {on,off} --start D --end D --out DIR [--arms base s1] [--capture-id ID]` calls `walkforward.main` inside `fills(...)`, writing to `DIR/on` or `DIR/off`.
  - CLI `replay CAPTURES --predict-id ID` serves one predict capture from its reference model (`capture_replay.reference_dir_for`, `shadow._forecast`) with fills on and off. It prints the maximum absolute difference of each to the captured live forecast, and the `today` and `tomorrow` totals of both. Exit 1 when neither is within 1e-6 kWh/h.
  - CLI `score CAPTURES --out DIR --since D [--capture-id ID]` prints `em_score.report` with `ref="base"`, `noise="s1"`, then the holdout outcome from `holdout_outcome`.
  - `holdout_outcome(verdict: dict, score_ref: float) -> tuple[str, list[str]]` applies the rule in "Post-deploy check" 3 to one `em_verdict` result: outcome `KEEP`, `ROLLBACK?` or `EXTEND`, and the reasons.

- [ ] **Step 1: Failing tests** (synthetic frame: `CaptureFrame(_payload())` as in `tests/test_backtest_keeplag.py`, one day, `single_thread_lgbm(1)`):
  - `test_fills_patches_and_restores`: inside `fills(False)` the model-module constant is `False`, inside `fills(True)` it is `True`, and afterwards it has its previous value.
  - `test_on_and_off_share_the_model_and_row_zero`: `run_arm(ARMS["base"], …)` under both → `p50` equal at lead 0, not `np.allclose` over leads 1–47.
  - `test_load_relabels_arms`: three small pickles → arms `{"base", "s1", "fills"}`; a missing file raises `FileNotFoundError`, a second `wf_base_*` in `off/` raises `ValueError`.
  - `test_holdout_outcome`: hand-built verdict dicts → day-window non-inferiority alone failing gives `KEEP` with a `day window` reason; a failed night or 3 h check, a failed guardrail, or `score >= score_ref` gives `ROLLBACK?`; fewer than 14 days in a context, or any check that is `None`, gives `EXTEND`.
- [ ] **Step 2:** run → FAIL; implement; full suite → PASS.
- [ ] **Step 3: Equality gate** (≈ 8 min per run, run both in parallel from the feature worktree root):

```bash
M=/home/jovyan/work/ha-energy-forecast/data; PY=/home/jovyan/my_envs/ha-energy-forecast-live/bin/python
for f in on off; do PYTHONPATH=apps:. $PY -m backtest.experiments.origin_known_fills run $M/captures \
  --capture-id 20261209T180124874168Z --fills $f --start 2026-11-10 --end 2026-12-08 --arms base \
  --out $M/backtest/origin_known_fills_gate & done; wait
PYTHONPATH=apps:. $PY - <<'PY'
import pandas as pd
M = "/home/jovyan/work/ha-energy-forecast/data/backtest/"
for flag, ref in (("on", "fullfix_nohold"), ("off", "base")):
    a = pd.read_pickle(f"{M}origin_known_fills_gate/{flag}/wf_base_1110_1208.pkl")
    b = pd.read_pickle(f"{M}feature_projection_2026_12_09/wf_{ref}_1110_1208.pkl")
    j = a.merge(b, on=["origin", "ts"], suffixes=("", "_ref"))
    assert len(j) == len(a) == len(b) > 5000, (len(j), len(a), len(b))
    print(flag, {c: float((j[c] - j[c + "_ref"]).abs().max()) for c in ("p50", "lo", "hi")})
PY
```

  Pass: every maximum ≤ 1e-9. Anything larger is a stop: find the cause before going on. The references were written with scikit-learn 1.9.1, pandas 3.1.1, numpy 2.5.4 and LightGBM 4.7.0. If the live env has been updated since (Task 4 Step 1 asks for scikit-learn 1.10.0), regenerate both references first, from a checkout of `dev`: `backtest.walkforward --arms base`, and `wf_run4.py fullfix_nohold` from `feature_projection_2026_12_09/`. The review prototype passed this gate at exactly 0.0.
- [ ] **Step 4:** commit `feat(backtest): origin-known fills on/off replay (#123)` with the gate output in one body line.

### Task 3: Docs

**Files:** `CHANGELOG.md` (`/changelog`, `[Unreleased]` → Changed), `README.md` (feature table ~739: how short lags are filled beyond the known hours), `ROADMAP.md` (#123 status, Next Steps 9a), hef `memory/` + `MEMORY.md` (gitignored, never staged).

- [ ] **Step 1:** write them. The CHANGELOG entry must say that forecasts change at the update (usually lower on cold days, sometimes higher), that no retrain or config change is needed, and how to switch it off.
- [ ] **Step 2:** full suite, commit `docs(#123): origin-known fills`, push the branch. **Stop here: ready to merge, not merged.**

### Task 4: Ship (owner-triggered, one evening)

- [ ] **Step 1: Preconditions.** All must hold, or the owner waives one by name:
  - **The backtest env matches live.** Live moved to scikit-learn 1.10.0 at the 2026-12-09 evening restart; `ha-energy-forecast-live` still has 1.9.1, so replays have differed from live since then (up to 1.0 kWh/h). Verified 2026-12-10: the 14 newest captures all replay at exactly 0.0 with 1.10.0, none with 1.9.1. Update that package in the env, then delete and re-log the shadow rows of the origins that failed parity. This also affects the step-9, #133 and #106 readings, so it should not wait for this plan.
  - **Checks C-2026-12-10-HEF-133 (step 9, #133) and C-2026-12-11-HEF-1 (#106) have been read on the old code.** An "extend" or "inconclusive" reading cannot continue after the ship: its later origins would be judged against a different base. Blocker today: the shadow rows carry two arm-code hashes (`f32b90a27731` up to 12-03 00:00, `9226c29eb629` after), and `em_score` gives no verdict on a mix. The change between them (8585be7) only adds arms to `walkforward.py`, 11 new lines, so accepting both hashes is sound. That is the owner's call (`memory/project_shadow_runner.md`). Do not replay everything instead: origins before and after the restart need different scikit-learn versions.
  - No other forecast-changing item ships in the same window.
  - Merge asked and clicked (policy B.1), risk tag BEHAVIOUR.
  - Policy §8 allow-list (owner click B.7) covers `backtest.experiments.origin_known_fills` and `backtest.live_gate`; neither is listed today.
- [ ] **Step 2: Drain the shadow runner.** From `.worktrees/train`, run `backtest/shadow_nightly.sh` by hand, then `python -m backtest.shadow status --out <data>/backtest/shadow`: newest logged origin = newest 00/06/12/18 h capture. A capture left over would be replayed with the new code and fail parity.
- [ ] **Step 3:** merge `--no-ff` into `train/next`, full suite in the train worktree, push, then `/pm evening` the same night.
- [ ] **Step 4: The #106 drift loop.** `.worktrees/shadow-drift` (detached at `b960a0a`) keeps the old fills, so its `base` fails parity from now on. It is the second step of the `hef-shadow` container, so only the owner can stop it: edit `compose_files/hef_shadow_docker_compose.txt` in `homelab` and redeploy in Dockge. Stopping the container would also stop the main shadow. Raise it to the owner; until then, ignore its parity failures.

## Rollback

Set `ORIGIN_KNOWN_FILLS = False`, commit on a `fix/*` branch, deploy. No model rollback and no retrain: training and the model files are untouched. Drain the shadow runner first and merge and deploy on the same evening, as in Task 4 Steps 2 and 3.

## Post-deploy check

`/pm evening` step 6b copies these into `~/.claude/pm/checks/ha-energy-forecast.md`. On fail: raise to owner.

1. **Ship night and dawn.** `python -m backtest.experiments.origin_known_fills replay <captures> --predict-id <first post-ship capture>`.
   - Pass: the fills-on forecast equals live within 1e-6 kWh/h, so live runs the tested code. The on/off difference in `today` and `tomorrow` is the expected step; a startup retrain the same evening can add its own.
   - Expected size, next-day total on cold days in the walk-forward: median −2.3 to −4.5 kWh depending on origin hour, 4 to 14 % of steps **upwards**, up to 11 % (06 h origins) larger than −8 kWh. On the evening of 12-09 the fills would have raised `tomorrow` by 2.3 to 3.7 kWh.
   - Watch: an on/off step above 10 kWh in either direction.
   - Fail: ERROR or traceback, any `Recursive short-lag fill failed` line, an update gap, or live not matching the fills-on replay. Before calling a mismatch a failure, compare the library versions in the capture's sidecar with the env.
2. **Parity noise.** With matching library versions a replay is exact. A difference in the last float digit (another build) can now carry into later hours: 30 % of forecasts touched instead of 18 % on 40 live captures, worst hour 0.26 kWh, worst 48 h total 0.14 kWh. Any shadow parity FAIL means: check the versions first.
3. **Holdout** (README "Holdout rule", frozen here). Let S be the ship date. Needs a retrain capture taken after S+15 18:00; retrains come every 1 to 3 days, so wait for the next one if needed. `run` with `--fills off --arms base s1` and `--fills on --arms base`, `--start S−6 --end S+14`, then `score --since S+1`.
   - **ROLLBACK?** (one click to the owner): a night-window or 3 h non-inferiority check fails, or the EM `score` is not lower than base's, or a guardrail (cold-day bias, block P90, swing) fails.
   - **KEEP**: anything else with a complete reading → #123 item 3 closed. If a **day-window** check failed, report the size next to the night gain; above 0.5 kWh in either context, raise it to the owner.
   - **EXTEND**: fewer than 14 days in a context, or a check that could not be computed → move `--end` and the due date by 3 days, at most four times, then raise.
   - Why not the plain EM verdict: the day-window loss sits close to its 0.2 kWh margin, so the full rule would fail 9 of the 17 14-day windows inside the backtest itself, and about 45 % of block-bootstrap samples at 14 and at 28 days. Night, 3 h and score hold in all 17 windows (score −1.6 to −3.0 kWh) and fail in about 0.1 % of samples (guardrails not simulated; they held in all windows). Script: `holdout.py` in `feature_projection_2026_12_09/`.
   - High-load watch: list every day of 30 kWh or more with its error. Two or more below −5 kWh → raise.
4. **Cold-day gate (#118)** on live data: `python -m backtest.live_gate data --since "<restart, local>"` once 14 cold days have passed.

**Checks already queued that this ship changes** (note each in the queue on the ship night):
- **C-121-HEF-1** (calibrated bands, due 12-28): its 28-day window mixes bands from before and after the ship. Score only days after the ship, so the verdict moves to about S + 26 days. This matters because hourly P10–P90 coverage is expected to fall from 0.73 to about 0.67.
- **C-2026-12-02-HEF-3** (#123 item 1, due 12-18): both arms now run on the new fills. That is the right comparison, since the rule names live as the reference, but its numbers are not comparable with the 12-02 analysis.
- **Step-9, #133 and #106 winners**: re-score on top of the new fills before any flip, always into a **new** `--out` folder:
  - `droptp`, `droptp_nb`, `shapecl`, `clrecent`, `rescale`: `backtest.walkforward`, whose `base` now includes the fills.
  - `noss` (#133): `backtest.experiments.setpoint_133`. It reuses row files whose hash covers only its own source, so the existing `sp133` folder would silently return rows with the old fills.
  - `hint` (#106): lives on `feat/106-heating-intensity-default`; merge the shipped `dev` into that branch first.
  - With about 4 % cold-day bias left, and high-load days already slightly low, stacking a second bias fix can push the forecast too low.
- `em_score` on shadow rows: use `--since <ship date>` from now on.

## Effect on ha-energy-manager

No interface change. Forecast totals fall on cold days, mostly at night, so EM plans less battery reserve and less grid charging for the night. On the heaviest days (≥ 30 kWh) the forecast can now be about 5 kWh too low, where it used to be about right or too high: that is the case where the battery could run short. Backtested block P90 exceedance stays at 0.05 to 0.07 (limit 0.15). Daytime windows get slightly worse, see "What gets worse".
