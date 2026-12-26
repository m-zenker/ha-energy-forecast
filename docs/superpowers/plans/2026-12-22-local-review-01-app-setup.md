# Local review 01, app setup: fix plan

**Base:** snapshot `2f67656` of `train/next`. Run plan: `2026-12-22-local-review-run.md` on `docs/local-review`. Files: `apps/energy_forecast/energy_forecast.py`; tests in `tests/test_local_review_01_app_setup.py`. Risk tag: BEHAVIOUR.

| Line | Documented behaviour | Bug | Fix | Applies when |
|---|---|---|---|---|
| 2828 | README:509 "Set to `0` to disable" | 0 forces a retrain about once a day | return early at 0 | `adaptive_retrain_threshold: 0` |
| 542 | README:539-541 lists a default per `physics` key | a blank or partial key replaces the default, and the hourly update fails | keep the default for blank keys, merge `cop_formula` by key | blank or partial `physics` keys |
| 521 | README:531 "learned from history when unset" | a removed override comes back from `heating_thresholds.json` | ignore saved thresholds with source `config` | restart after removing the override, until the next retrain |
| 824, 1085 | README:660 "The `missing_packages` attribute lists the affected package names" | the attribute is missing in MQTT mode | publish it, and name its topic in discovery | `mqtt_discovery: true` |

None of these changes a forecast in normal operation.
