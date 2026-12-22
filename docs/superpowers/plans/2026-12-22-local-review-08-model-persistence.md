# Local review 08, saved models and captures: fix plan

**Base:** snapshot `2f67656` of `train/next`. Run plan: `2026-12-22-local-review-run.md` on `docs/local-review`. Files: `apps/energy_forecast/model.py`, `capture.py`; tests in `tests/test_local_review_08_model_persistence.py`. Risk tag: BEHAVIOUR.

| Line | Documented behaviour | Bug | Fix | Applies when |
|---|---|---|---|---|
| capture 100 | README:762 "kept for 45 days and capped at 1 GB in total" | each failed write leaves a partial file, and the limits are not applied | remove it and still prune | the disk is full |
| 1682 | docstring at 1654 "Restore model files from the most recent archive" | parts the archived model did not have stay in use | delete them, and reset optional parts on load | a rollback to a model without bands or regimes |
| 2152 | comment at 2155 "must not be served without its own feature list" | a model without `meta.pkl` is served with default settings | treat it like unreadable metadata | the file is missing |

None of these changes a forecast in normal operation.
