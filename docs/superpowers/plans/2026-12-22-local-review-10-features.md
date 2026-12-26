# Local review 10, features: fix plan

**Base:** snapshot `2f67656` of `train/next`. Run plan: `2026-12-22-local-review-run.md` on `docs/local-review`. Files: `apps/energy_forecast/const.py`, `model.py`; tests in `tests/test_local_review_10_features.py`. Risk tag: BEHAVIOUR.

| Line | Documented behaviour | Bug | Fix | Applies when |
|---|---|---|---|---|
| const 74 | comment in `_supplement_from_open_meteo`: "utc=True normalises them" | `strip_tz` raises on mixed UTC offsets and no forecast is published | parse again with `utc=True` | SRG data spans a clock change while Open-Meteo is down |
| 3269 | comment at 3268 "default to 70 % RH when missing — avoids all-NaN dropna in training" | an existing but empty column drops every training row | use the default there too | the weather service sends no humidity |

None of these changes a forecast in normal operation.
