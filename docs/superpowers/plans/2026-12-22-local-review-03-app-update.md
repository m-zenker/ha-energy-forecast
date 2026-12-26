# Local review 03, hourly update: fix plan

**Base:** snapshot `2f67656` of `train/next`. Run plan: `2026-12-22-local-review-run.md` on `docs/local-review`. File: `apps/energy_forecast/energy_forecast.py`; tests in `tests/test_local_review_03_app_update.py`. Risk tag: BEHAVIOUR.

| Line | Documented behaviour | Bug | Fix | Applies when |
|---|---|---|---|---|
| 2193 | README:500 "Falls back to threshold detection ... automatically for any date outside the sensor's recorded history window" | the hourly update counts such hours as household use | use `split_ev_charging_hybrid`, as the retrain does | charging hours before or after the wallbox history |
| 2190 | README:500 "Falls back to threshold detection if the sensor returns no data at all" | a failed wallbox fetch discards all recent consumption | catch it separately and fall back, as the retrain does | the wallbox history cannot be read |
| 2899 | `_cleanup_legacy_states` docstring: "Remove AppDaemon-managed states for sensors now served via MQTT Discovery" | the P10/P90 block sensors stay behind | add them to the list | switching `mqtt_discovery` on |

None of these changes a forecast in normal operation.
