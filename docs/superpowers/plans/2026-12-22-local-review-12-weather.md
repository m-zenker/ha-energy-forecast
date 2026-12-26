# Local review 12, weather: fix plan

**Base:** snapshot `2f67656` of `train/next`. Run plan: `2026-12-22-local-review-run.md` on `docs/local-review`. File: `apps/energy_forecast/weather.py`; tests in `tests/test_local_review_12_weather.py`. Risk tag: BEHAVIOUR.

| Line | Documented behaviour | Bug | Fix | Applies when |
|---|---|---|---|---|
| 279 | comment at 25: a failed fetch returns a frame with columns "instead of raising KeyError" | a frame without columns, no forecast published | treat an answer without hours as an SRG failure | SRG sends no hours and Open-Meteo is down |
| 247 | README:708 "SRG-SSR → Open-Meteo fallback" | a missing temperature counts as 0 °C, a null one stops the update | fall back to Open-Meteo | SRG sends an hour without temperature |
| 47 | comment at 370: "missing data is imputed by median" | a null value stops the fetch | null becomes NaN | Open-Meteo sends null sunshine |
| 102 | CHANGELOG:271 "retries … connection/timeout errors" | gives up at once | retry this error too | the connection breaks during the archive download |

None of these changes a forecast in normal operation.
