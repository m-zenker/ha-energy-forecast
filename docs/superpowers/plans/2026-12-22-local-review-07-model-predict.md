# Local review 07, prediction: fix plan

**Base:** snapshot `2f67656` of `train/next`. Run plan: `2026-12-22-local-review-run.md` on `docs/local-review`. File: `apps/energy_forecast/model.py`; tests in `tests/test_local_review_07_model_predict.py`. Risk tag: BEHAVIOUR.

| Line | Documented behaviour | Bug | Fix | Applies when |
|---|---|---|---|---|
| 1069 | comment at 1155: a missing sensor is filled "rather than raising KeyError" | every forecast fails | give the missing sub-meter the same empty columns as one without data | a sub-meter the model was trained with cannot be read |
| 1130 | comment at 1126 "hold the most recent reading flat across the forecast horizon" | the buffer reading is dropped | index it by the forecast hours, not by the weather rows | both weather services fail |

None of these changes a forecast in normal operation.
