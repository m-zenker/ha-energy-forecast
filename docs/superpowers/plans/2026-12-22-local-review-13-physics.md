# Local review 13, physics: fix plan

**Base:** snapshot `2f67656` of `train/next`. Run plan: `2026-12-22-local-review-run.md` on `docs/local-review`. File: `apps/energy_forecast/physics.py`; tests in `tests/test_local_review_13_physics.py`. Risk tag: BEHAVIOUR.

| Line | Documented behaviour | Bug | Fix | Applies when |
|---|---|---|---|---|
| 929 | docstring of `commit_dhw_schedule`: "a malformed entry logs a WARNING and is skipped" | the entry is saved and every later forecast update fails, also after a restart | check date, hour and target before saving | a caller sends an unusable date, hour or temperature |
| 209 | docstring of `verify_override_history`: "Never raises" and malformed entries "pass through" | every retrain fails | treat a non-numeric target as malformed | the schedule file was edited by hand or damaged |

None of these changes a forecast in normal operation.
