# Shadow Guard Rounding Limit Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

OWNER-APPROVED docs/superpowers/plans/2026-12-25-shadow-guard-limit.md 2026-12-25

**Goal:** No parity alert for a rounding difference up to 1.0 kWh/h, and an alert that says "possibly rounding" when only the number of trees differs.

**Architecture:** The training comparison in `backtest/shadow_guard.py` stays the real test. The size limit becomes a sanity cap. The number of trees moves out of the "settings" comparison and is checked last, so any other difference is named first.

**Tech Stack:** Python 3.13, LightGBM, pytest.

**Spec:** the section "Evidence and decisions" below (owner request 2026-12-25; there is no separate spec).

**Base branch:** `train/next` (dd28f6c; the guard is not on `dev` yet). Branch `fix/shadow-guard-limit`, worktree `.worktrees/shadow-guard-limit`. **Size:** XS. **Risk tags:** NONE for the house (backtest tooling only, no file under `apps/`); the wording of one HA notification changes (UI).

## Evidence and decisions

Parity failures of the live model 20261224T194451627362Z, measured 2026-12-25:

- Live's own model reproduces all 23 forecasts it served exactly. `base` differs by 0.12 to 0.61 kWh/h, 6 of 23 above 0.5.
- Retraining here with noise of up to 2 units in the last digit on `rolling_std_24h` and `temp_ewma_*`: 4 of 16 runs give live's model exactly, 6 of 16 change the number of trees (125 to 171 or 191). Largest gap to live in the runs that were replayed: 0.65 kWh/h.
- A planted input error (+0.5 on one feature for 24 h) gives gaps of 0.64 and 0.65 kWh/h. Size does not separate the two. The training comparison caught 8 of 8 such errors, all through the number of trees.

| Case | Before | After |
|---|---|---|
| Training looks the same, gap up to 1.0 kWh/h | alert above 0.5 | no alert |
| Training looks the same, gap above 1.0 kWh/h or not finite | alert | alert |
| Only the number of trees differs | alert "settings" | alert "possibly rounding" |
| Anything else differs | alert | alert, same reason as before |

The tree count keeps alerting because it is the only sign the planted errors left.

**Changed after the final review (2026-12-25):** live trains all three models with the same number of trees, so the text "possibly rounding" is used only when all three differ alike. If just one or two differ, the alert names the file and the counts without that hint. This replaces the third Review Focus line and the per-file test in Task 1.

Not in scope: `clusterer.pkl` is compared byte for byte and is equal only with the same thread count on both machines (4 today). It can only cause a false alert, so it is documented, not changed. Retraining with noise to prove rounding automatically: about 12 s per run and 1 hit in 4, too slow for the 120 s limit of the guard.

## Global Constraints

- Do not touch `walkforward.py`, `regime_arms.py`, `shadow.py`, `capture_replay.py` or `env.py`: their hash defines the scoring window.
- Nothing under `apps/` changes.
- Rows of a failed origin keep parity FAIL and stay out of the scoring.
- `ROUNDING_MAX_KWH = 1.0`; `RTOL` stays `1e-9`.
- Tests run with `/home/jovyan/my_envs/ha-energy-forecast/bin/python`, from the worktree.

## Review Focus

- Number of trees and a real change differ together: the real change is named, never "possibly rounding". (Task 1)
- Number of trees differs in the median model and a real change sits in a quantile model, which is compared later: same expectation. (Task 1)
- Only a quantile model has another number of trees: alert "possibly rounding" naming that file. (Task 1)
- Gap not finite: still alerts. (existing test, kept in Task 1)

---

### Task 1: Limit, tree count, docs

**Files:**
- Modify: `backtest/shadow_guard.py` (`ROUNDING_MAX_KWH`, `_fingerprint`, `_training_difference`)
- Modify: `backtest/README.md` (paragraph "Rounding difference"), `CHANGELOG.md` (`[Unreleased]`, `### Changed`)
- Test: `tests/test_backtest_shadow_guard.py`

**Interfaces:**
- `_training_difference(base: Path, ref: Path) -> str | None` keeps its signature. New return value when nothing but the tree count differs: `"<file>: <n base> trees, live has <n live>; possibly rounding, possibly another input"`.
- `rounding_only` is unchanged and wraps that text as `base was not trained like live (...)`.

- [ ] **Step 1: Change and add the tests**

In `test_rounding_difference_sends_no_parity_alert`, use a gap of `0.65` and expect `max 0.65 kWh/h`. In `test_too_large_a_difference_still_alerts`, use the values `[1.1, -1.1, float("nan")]`. Add:

```python
TREES = {"params": {"n_estimators": 7}}


@pytest.mark.parametrize("name", shadow_guard.MODEL_FILES)
def test_only_another_number_of_trees_alerts_as_possibly_rounding(sent, log, failed_run, name):
    root, out, _ = failed_run
    (ref,) = (root / "retrain").glob("*.ref")
    _refit(ref / name, params={"n_estimators": 5})
    _refit(_base_dir(out) / name, **TREES)
    reason = f"{name}: 7 trees, live has 5; possibly rounding, possibly another input"
    assert shadow_guard._training_difference(_base_dir(out), ref) == reason


def test_possibly_rounding_reaches_the_alert(sent, log, failed_run, monkeypatch):
    root, out, _ = failed_run
    reason = "energy_model.pkl: 7 trees, live has 5; possibly rounding, possibly another input"
    monkeypatch.setattr(shadow_guard, "_training_difference", lambda base, ref: reason)
    _report(log, root, out)
    assert reason in _alert(sent)


@pytest.mark.parametrize("changed", ["energy_model.pkl", "energy_model_q90.pkl"])
def test_a_real_change_is_named_before_the_number_of_trees(failed_run, changed):
    root, out, _ = failed_run
    (ref,) = (root / "retrain").glob("*.ref")
    for name in {"energy_model.pkl", changed}:
        _refit(ref / name, params={"n_estimators": 5})
        rows = {"rows": _one_weight} if name == changed else {}
        _refit(_base_dir(out) / name, **TREES, **rows)
    assert shadow_guard._training_difference(_base_dir(out), ref) == f"{changed}: first tree"
```

- [ ] **Step 2: Run them, they must fail**

Run: `/home/jovyan/my_envs/ha-energy-forecast/bin/python -m pytest tests/test_backtest_shadow_guard.py -q --no-cov`
Expected: FAIL for the 0.65 case, the three tree-count cases and the two order cases (they report `settings`). The other tests pass, including `test_possibly_rounding_reaches_the_alert`, which pins existing behaviour.

- [ ] **Step 3: Implement in `backtest/shadow_guard.py`**

`ROUNDING_MAX_KWH = 1.0`, comment: a sanity cap; noise reached 0.65 on 2026-12-25 and so did a planted input error, so the training comparison decides, not the size. `_fingerprint` takes `n_estimators` out of `"settings"` and returns it under its own key `"trees"`. `_training_difference` compares all other keys of all `MODEL_FILES` first and the `"trees"` values last. Update both docstrings.

- [ ] **Step 4: Run the guard and wrapper tests**

Run: `/home/jovyan/my_envs/ha-energy-forecast/bin/python -m pytest tests/test_backtest_shadow_guard.py tests/test_backtest_shadow_wrapper.py -q --no-cov`
Expected: all pass.

- [ ] **Step 5: Check it on the real failure (read-only)**

From the worktree:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=apps:. /home/jovyan/my_envs/ha-energy-forecast-live/bin/python -W ignore -c "
from pathlib import Path
from backtest.shadow_guard import rounding_only
d = Path('/home/jovyan/work/ha-energy-forecast/data')
for c in ('20261224T230105528743Z', '20261225T050105392796Z', '20261225T110105212265Z'):
    print(rounding_only(d / 'captures', d / 'backtest/shadow', c))"
```

Expected: three times `True`, with max 0.127, 0.14 and 0.567 kWh/h. The runner keeps only its three newest `base` models, so this works until about three retrains after 2026-12-24. If the model is gone, say so in the report instead of skipping silently.

- [ ] **Step 6: Update the docs**

README: limit 1.0 and why size does not decide; the "possibly rounding" alert; how to prove it by hand (retrain the capture with last-digit noise on `rolling_std_24h` and `temp_ewma_*` until a run equals `.ref`; about 12 s per run, 4 of 16 hit); the `clusterer.pkl` thread-count limit; replace "Rarely (1 of 19 retrains in December 2026)" with "Rarely (1 of 20 retrains from 9 to 24 December 2026)". CHANGELOG: extend the existing unshipped `shadow_guard.py` entry instead of adding a second one.

- [ ] **Step 7: Full suite, then commit**

Run: `/home/jovyan/my_envs/ha-energy-forecast/bin/python -m pytest tests/ -q`
Expected: 0 failed (2148 passed, 1 skipped before this change).

```bash
git add backtest/shadow_guard.py backtest/README.md CHANGELOG.md tests/test_backtest_shadow_guard.py
git commit -m "fix(backtest): raise the rounding limit and flag a changed tree count as possibly rounding"
```

## Post-merge check

No deploy is needed: the runner uses the train worktree, so the change is active from the first run after the merge. PM check C-2026-12-25-HEF-PARITY stays open with a new due date: the next parity FAIL either logs a rounding difference without an alert, or alerts with its reason.
