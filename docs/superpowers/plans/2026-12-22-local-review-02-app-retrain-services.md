# Local review 02, retraining and services: fix plan

**Base:** snapshot `2f67656` of `train/next`. Run plan: `2026-12-22-local-review-run.md` on `docs/local-review`. Tests: `tests/test_local_review_02_app_retrain_services.py`. Risk tag: BEHAVIOUR.

| Where | Documented behaviour | Bug | Fix | Applies when |
|---|---|---|---|---|
| `physics.py:893` | docstring: "Never raises: a malformed entry logs a WARNING and is skipped, never corrupting the rest of the merge" | an invalid date or hour is stored, and every later hourly update fails on it | parse date and hour before storing | a caller sends a malformed `set_dhw_schedule` |
| `energy_forecast.py:2075` | README:726 "24h cooldown between triggers" | a skipped training run puts the cooldown back to the old training time, so the next hourly update retrains again | move the cooldown only if the model was trained | fewer than 100 clean rows |

Neither changes a forecast in normal operation.
