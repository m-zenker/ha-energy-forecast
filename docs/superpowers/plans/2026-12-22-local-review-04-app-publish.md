# Local review 04, publishing: fix plan

**Base:** snapshot `2f67656` of `train/next`. Run plan: `2026-12-22-local-review-run.md` on `docs/local-review`. File: `apps/energy_forecast/energy_forecast.py`; tests in `tests/test_local_review_04_app_publish.py`. Risk tag: BEHAVIOUR.

| Line | Documented behaviour | Bug | Fix | Applies when |
|---|---|---|---|---|
| 3412, 3529 | README:500: threshold detection "for any date outside the sensor's recorded history window" | charging after the last wallbox reading counts as household use, and `ev_today` misses it | use `split_ev_charging_hybrid` | the wallbox stopped reporting |
| 3532 | `test_ev_sensor_today_reports_actual_kwh`: "reflects wallbox sensor kWh, not min(gross, charger_kw)" | measured energy is capped at `ev_charger_kw` | no cap on measured hours | the charger is stronger than `ev_charger_kw` |
| 3576 | README:134 "if a newer one exists" | an older release is announced as an update | compare version numbers | the running version is ahead of the latest release |
| 3589 | README:134 "raises a one-time persistent notification" | an update counts as announced although the message was not sent | remember it only after it was sent | Home Assistant is disconnected at 09:00 |
| 3062 | README:587 "so automations can trigger on it" | the state arrives before the new records | publish the records first | MQTT mode |

None of these changes the forecast itself. `ev_today` and `ev_yesterday` can become higher.
