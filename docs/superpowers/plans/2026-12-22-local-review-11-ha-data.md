# Local review 11, Home Assistant data: fix plan

**Base:** snapshot `2f67656` of `train/next`. Run plan: `2026-12-22-local-review-run.md` on `docs/local-review`. Files: `apps/energy_forecast/ha_data.py`, `energy_history_backfill.py`; tests in `tests/test_local_review_11_ha_data.py`. Risk tag: BEHAVIOUR.

| Line | Documented behaviour | Bug | Fix | Applies when |
|---|---|---|---|---|
| 178, 271 | `load_excluded_ranges` docstring: never raises | forecast and retrain stop | an extra comma no longer shifts the columns | a comma in the reason text of the first row |
| 1400, 1482 | README:524 allows `device_tracker` | every retrain fails | keep the last state per time stamp | updates share one `last_changed` |
| 1404, 1486 | comment at 1269: flooring local times raises in the repeated hour | every retrain fails | calculate the full hour without `floor` | the last change was in the repeated clock-change hour |
| 1275, 1330 | docstring "merging local cache with fresh HA data" | the room is dropped, its cache ignored | tolerate missing attributes | the thermostat was unavailable for the whole window |
| backfill 176 | `ha_data.py:450` reads the same file with `format="mixed"` | the backfill imports nothing | read it the same way | the cache holds a midnight row written alone |

None of these changes a forecast in normal operation.
