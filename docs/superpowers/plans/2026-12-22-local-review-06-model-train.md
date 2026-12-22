# Local review 06, training: fix plan

**Base:** snapshot `2f67656` of `train/next`. Run plan: `2026-12-22-local-review-run.md` on `docs/local-review`. File: `apps/energy_forecast/model.py`; tests in `tests/test_local_review_06_model_train.py`. Risk tag: BEHAVIOUR.

| Line | Documented behaviour | Bug | Fix | Applies when |
|---|---|---|---|---|
| 754 | comment at 772: a new sensor must not cost training rows | every retrain fails | leave out sub-meters without any history | a sub-meter is new or misspelled |
| 762 | README:154 "only when sensor data is available" | all training rows are dropped | leave the feature out when no hour overlaps | the buffer sensor was only just created |
| 1026 | warning "prediction intervals unavailable"; comment at 1706 "must not come back on restart" | the previous P10/P90 models return after a restart | delete the old files (the archive keeps a copy) | the quantile training fails |
| 675 | comment at 1706 "Training gave no regime model" | the previous regime model is kept with new, empty clusters, and every forecast reports an error | drop it | clustering fails |

None of these changes a forecast in normal operation.
