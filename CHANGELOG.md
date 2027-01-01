# Changelog

All notable changes to this project are documented here.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [Unreleased]

### Changed

- `backtest/shadow_guard.py`, `backtest/shadow_nightly.sh` — the shadow runner no longer sends a parity alert when its retrained model differs from live only because of rounding between the two CPU types. It checks that live's own model still reproduces the forecast, that nothing in the saved models shows a different training (settings, feature ranges, first tree, saved training values), and that the difference is at most 1.0 kWh/h; otherwise it alerts as before and now names the reason. If only the number of trees differs, in all three models alike, the alert says "possibly rounding". Such forecasts still stay out of the scoring. Backtest tooling only; live forecasts are unchanged.

- **Breaking:** a value that is not known is now shown as `unknown` instead of 0. This applies to the forecast totals, blocks and bands, the model error, the accuracy sensors (some of them were `unavailable` before), the charging sensors and the scenario sensors. In the `forecast` attribute of the hourly sensor, an hour without a value is left out. Past hours of today without a measurement still count as 0 in the total of today, and past blocks of today are 0 in the scenario sensors. Check automations and templates that expect a number.

- **Breaking:** `shap_top_features` now holds the share of each driver from 0 to 1, and `shap_narrative` shows it in percent. Before, the numbers were labelled kWh but were not. `dashboard/shap-importance.yaml` is adapted.

- **Breaking:** with `mqtt_discovery`, the charging sensor for today has the state class `total_increasing`, so Home Assistant handles its reset at midnight. If a wallbox reading later replaces a higher estimate, Home Assistant may take the drop for a reset and count that energy twice in its statistics. The one for yesterday has no state class any more, because it is not a counter; Home Assistant may offer to delete its long-term statistics.

- With `mqtt_discovery`, new installations get the entity ids listed in the README, whatever the Home Assistant version. Entities that already exist keep their ids and history.

- **Breaking:** `physics: false` switches the physics model off; before, it switched it on. A text, a number or a list there also switches it off, with a warning. A `heating_temp_on` above `heating_temp_off` stops the start with an error.

- Settings that take a list also accept a single value or a text with commas. `weight_halflife_days: 0` switches the weighting off instead of stopping the start. A sensor in `baseline_included_sensors` that is not in `sub_energy_sensors` gives a warning.

- **Breaking:** the thermal pressure sensor now has the unit `°C`, which it always was, instead of `°C·m²`. Home Assistant may ask you once whether to convert its long-term statistics; choose to change the unit without converting the values. Until you do, it records no new long-term statistics for this sensor.

- The thermal pressure sensor leaves out rooms whose thermostat is switched off. Before, such a room counted as too cold while it was below its old target. If all thermostats are off, the sensor shows 0.

### Added

- `backtest/claims.py` — recomputes the model comparison tables of the first [blog post](https://m-zenker.github.io/ha-energy-forecast/) from saved backtest results, and limits how strongly a difference may be worded when there are few weeks of data. Nothing changes in the app.

- `regime_temp_gate` (default `true`, no change) — `false` trains and forecasts without the reduction of the typical-day feature on days warmer than a week before. The saved model keeps the value it was trained with, and the "Model trained" log line names it. `backtest/experiments/combo_arms.py` has the arms `dnb_nogate`, `prev` and `prev_s1`; `python -m backtest` now follows `drop_feature_groups` and `regime_temp_gate` from `apps.yaml`.

- `backtest/livetemp.py` — offline test of a live outdoor temperature (#134): replays the stored forecasts with the first hours of the temperature moved towards a weather station, and judges them by a rule fixed beforehand. Not part of the app; forecasts do not change.

- `apps/energy_forecast/energy_history_backfill.py` — new setting `cache_path` for the import tool. Use the same value as in the main app; before, the imported history went to the default place and was not used.

### Fixed

- `backtest/data.py`, `backtest/runner.py` — `python -m backtest`, the cold-day check and the insights script load the weather since the saved weather file ends (at most 92 days back, else they stop), not only the last 7 days, and empty rows in that file no longer hide a gap. `python -m backtest` stops with a message if a scored day or the days before a fold have no weather; before, such days were forecast without weather and counted as not cold. Backtest tooling only.

- `backtest/live_gate.py` — the cold-day check now downloads the weather for every day since the saved weather file ends, not only the last 7. Days in the gap had no temperature and were not counted as cold, so the check could stay inconclusive although it had enough cold days. Backtest tooling only.

- `apps/energy_forecast/model.py`, `apps/energy_forecast/energy_forecast.py` — on the day the clocks go forward, the hour that does not exist is no longer part of the forecast. It added about an hour of consumption to that day. A scheduled appliance run across the change now covers the right hours.

- `apps/energy_forecast/ha_data.py`, `apps/energy_forecast/weather.py`, `apps/energy_forecast/const.py` — excluded ranges and SRG-SSR forecasts around a clock change work with pandas 2 as well as pandas 3, and so do appliances with a `program_sensor`.

- `apps/energy_forecast/energy_forecast.py` — if pandas or numpy is missing, the setup status sensor says so. Before, the app failed to load without a message in Home Assistant.

- `dashboard/` — the ids of the bands and of the unusual-consumption sensor match the entities that the app creates.

- **Every sensor is converted by its own unit.** `apps/energy_forecast/units.py`, `apps/energy_forecast/ha_data.py` — before, only the main meter was converted, and only with `energy_unit`. A solar, battery or appliance meter in Wh or MWh, and a temperature in °F, was used as if it were kWh or °C. Now every reading is converted to kWh or °C, also if the unit of a sensor changes. The import tool uses the unit of the statistics if `energy_unit` is not set. A sensor with an unusable unit, for example kW, is shown in `sensor.energy_forecast_setup_status` as `unsupported_unit`; if it is one of the main meters, there is no training and no forecast until it is corrected. With sensors in kWh and °C nothing changes.

- **After the update:** histories that were stored in another unit are converted once, with a copy, a notification and a new training before the next forecast (`apps/energy_forecast/history_units.py`). `energy_unit` now counts only if it is set, and an unknown value stops the start instead of being taken as kWh. After a conversion, the accuracy sensors can be wrong for up to 30 days, and a rollback to a model from before it gives wrong forecasts.

- `apps/energy_forecast/energy_forecast.py`, `apps/energy_forecast/model.py` — the thermal pressure sensor shows the real demand of the rooms. Before, a room whose readings had not changed for two hours counted as warm enough, and missing radiation data was replaced by a typical value. The sensor now reads the thermostats directly, leaves out rooms without a reading and is unknown if there is none. The forecast does not change.

- **Old forecasts no longer look current.** `apps/energy_forecast/energy_forecast.py` — the forecast sensors become `unavailable` after 3 hours without a successful update, and after a restart if the last forecast is older than that or no model can be used. Automations that read these sensors should handle `unavailable`.

- `apps/energy_forecast/energy_forecast.py` — with `mqtt_discovery`, all entities are sent again after a restart of Home Assistant or the MQTT broker. Before, some stayed missing until AppDaemon restarted.

- **A failed retrain no longer changes anything.** `apps/energy_forecast/energy_forecast.py`, `apps/energy_forecast/model.py`, `apps/energy_forecast/physics.py` — a retrain works on a copy, and the app switches to the new model only when it is complete. Before, a failed one could already have changed the hot-water calibration and the heating thresholds.

- `apps/energy_forecast/energy_forecast.py` — if the weather archive cannot be reached, the current model is kept. Before, the app trained a worse one with typical weather values. A failed retrain is tried again after 6 hours, or every hour without a model, and a Home Assistant notification gives the reason after 24 hours, or at once without a model.

- `apps/energy_forecast/energy_forecast.py` — after a rollback, early retrains and the retrain at startup pause for 24 hours. Before, they could undo the rollback within the hour. An early retrain now also counts only forecasts made by the current model.

- `apps/energy_forecast/energy_forecast.py`, `apps/energy_forecast/model.py` — an update that runs across a full hour no longer loses that hour in `today`.

- `apps/energy_forecast/energy_forecast.py` — the unusual-consumption sensor switches off when there are no new consumption values for 3 hours, for example because the history cannot be read, and when the forecast becomes `unavailable`. A meter that is `unavailable` still counts as 0 kWh. Also, an outdoor temperature that is not a number or outside -60 to 60 °C is ignored.

- `apps/energy_forecast/weather.py` — an SRG-SSR station number that is no longer valid is looked up again. Before, that needed a restart.

- **Saved history is protected.** `apps/energy_forecast/storage.py` (new) — all history, model and state files are now replaced in one step, so a restart or a full disk no longer leaves half a file. A damaged file is no longer overwritten with an empty one: the readable rows are kept, a copy is saved next to it, and one Home Assistant notification names the files. A file that cannot be read, or in which nothing can be read, is not written, and a retrain that needs it is skipped. See "Damaged files" in the README.

- `apps/energy_forecast/energy_history_backfill.py` — imported history is no longer lost when the first training saves the same file at the same time.

- `apps/energy_forecast/model.py` — model files left from two different training runs, for example after a stop during a save, are no longer used together. The app goes on with the newest archived model that loads and starts a new training. If saving a model fails, the previous files are put back.

- `apps/energy_forecast/model.py` — a rollback now uses the newest snapshot that loads, not only the last one, and also restores the learned appliance profiles. A skipped retrain no longer replaces these profiles.

- `apps/energy_forecast/physics.py` — two hot-water schedule changes at the same moment are now both saved.

- `apps/energy_forecast/energy_forecast.py` — warnings of the physics, heating season and clustering modules now appear in the log of the app.

- `apps/energy_forecast/energy_forecast.py` — `adaptive_retrain_threshold: 0` now switches early retrains off, as documented. Before, it caused about one retrain a day.

- `apps/energy_forecast/energy_forecast.py` — a blank or only partly filled key under `physics:` now keeps its default. Before, it could make every hourly update fail.

- `apps/energy_forecast/energy_forecast.py` — a blank or invalid `area_m2` of a room now counts as the default of 20 m². Before, it stopped the app from starting.

- `apps/energy_forecast/energy_forecast.py` — heating thresholds removed from `apps.yaml` no longer come back after a restart.

- `apps/energy_forecast/energy_forecast.py` — in MQTT mode, the setup status sensor now lists the missing packages in its `missing_packages` attribute.

- `apps/energy_forecast/physics.py` — a hot-water schedule with an invalid date or hour is now skipped with a warning, also when an older version already saved it. Before, it made every hourly update fail, even after a restart.

- `apps/energy_forecast/energy_forecast.py` — a retrain that is skipped because of too few usable rows no longer resets the 24 h pause between early retrains, and is no longer logged as "Retrained".

- `apps/energy_forecast/energy_forecast.py` — the hourly update now detects charging by threshold for hours outside the wallbox history, as the retrain does. Before, such hours counted as household consumption.

- `apps/energy_forecast/energy_forecast.py` — if the wallbox history cannot be read, the hourly update falls back to threshold detection. Before, it discarded all recent consumption.

- `apps/energy_forecast/energy_forecast.py` — switching to `mqtt_discovery` now also removes the old P10/P90 sensors of the 3 h blocks.

- `apps/energy_forecast/energy_forecast.py` — `today` and the EV sensors now detect charging by threshold when the wallbox meter is unavailable. An idle wallbox counts as 0 kWh, and its standby power (up to 0.1 kWh per hour) does not count as charging.

- `apps/energy_forecast/energy_forecast.py` — `ev_today` and `ev_yesterday` now show the full energy measured by the wallbox. Before, each hour was capped at `ev_charger_kw`.

- `apps/energy_forecast/energy_forecast.py` — the daily update check announces only releases newer than the installed version, and tries again the next day if the notification could not be sent. If AppDaemon returns no result, it is sent at most twice.

- `apps/energy_forecast/energy_forecast.py` — in MQTT mode, the hourly records are now published before the sensor state, so automations triggered by the state read the new records.

- `apps/energy_forecast/model.py` — a sub-meter without any history (new or misspelled) no longer makes every retrain fail; the model is trained without it.

- `apps/energy_forecast/model.py` — a heating-buffer sensor that was only just created no longer stops training.

- `apps/energy_forecast/model.py` — if training the P10/P90 models fails, the previous ones no longer come back after a restart.

- `apps/energy_forecast/model.py` — a retrain that is skipped or fails no longer changes the day types and fill values of the model in use.

- `apps/energy_forecast/model.py` — if clustering fails in a retrain, the previous regime model is dropped. Before, every forecast then reported an error.

- `apps/energy_forecast/model.py` — a sub-meter that cannot be read no longer stops the forecast; its inputs are filled like those of a meter without data.

- `apps/energy_forecast/model.py` — the heating-buffer reading is now also used when both weather services fail.

- `apps/energy_forecast/capture.py` — a capture that cannot be written, for example because the disk is full, no longer leaves a partial file behind, and old captures are still cleaned up.

- `apps/energy_forecast/model.py` — a rollback no longer keeps parts of the newer model, such as its P10/P90 models, that the restored one did not have. If the files cannot be copied, for example because the disk is full, the current model stays complete.

- `apps/energy_forecast/model.py` — a model whose metadata file is missing is no longer served with default settings; the app retrains instead.

- `apps/energy_forecast/const.py` — forecasts no longer fail around a clock change when Open-Meteo is unavailable and only SRG data arrives.

- `apps/energy_forecast/model.py` — training no longer stops when the weather service sends no humidity values; the documented default of 70 % is used. Forecasts fill missing humidity with the typical value from training.

- `apps/energy_forecast/ha_data.py` — a comma in the reason text of `excluded_ranges.csv` no longer stops forecasts and retraining, in any row and also without quotes.

- `apps/energy_forecast/ha_data.py` — a `device_tracker` or away entity with repeated time stamps no longer stops every retrain.

- `apps/energy_forecast/ha_data.py` — retraining no longer fails when the last presence or away change was in the repeated hour of the October clock change.

- `apps/energy_forecast/ha_data.py` — a thermostat that was unavailable for the whole fetch window, or that reports no room temperature, keeps its cached history.

- `apps/energy_forecast/energy_history_backfill.py` — the backfill can read an existing history file that contains a midnight row without a time.

- `apps/energy_forecast/weather.py` — failed weather requests no longer write the home coordinates to the log. The start line and the error for an invalid latitude or longitude no longer show the location either.

- `apps/energy_forecast/weather.py` — an SRG-SSR answer without hourly rows now falls back to Open-Meteo cleanly; before, no forecast was published when Open-Meteo was down too.

- `apps/energy_forecast/weather.py` — an SRG-SSR hour without a temperature now falls back to Open-Meteo instead of counting as 0 °C or stopping the update.

- `apps/energy_forecast/weather.py` — null sunshine values from Open-Meteo no longer stop the weather fetch; they are filled with the median.

- `apps/energy_forecast/weather.py` — the archive request is also retried when the connection breaks during the download.

- `apps/energy_forecast/physics.py` — `set_dhw_schedule` now skips an unusable date, hour or temperature with a warning; before, it was saved and every later forecast update failed.

- `apps/energy_forecast/physics.py` — a non-numeric target temperature in the override history no longer stops retraining.

## [0.12.2] - 2026-12-26

Better forecasts on cold days and a new hourly forecast sensor. The model no longer uses placeholder averages for recent consumption that has not happened yet; in a 28-day backtest on one house in November and December, the mean daily error fell from 4.6 to 2.5 kWh. `sensor.energy_forecast_hourly` gives you the next 48 hours, hour by hour, for tariff planning and energy-management systems. The app also notices when part of the saved model cannot be loaded, for example after a package update, and trains again. Entries marked as backtest tooling do not touch the running app.

### Upgrading from 0.12.1

- Replace the whole `apps/energy_forecast/` folder and restart AppDaemon. There are no new settings, services or Python packages, and your model, caches and `pred_history.json` keep working.
- **Your forecast will change right after the update**, mostly to lower values on cold days. Days with very high consumption can come out too low, and the P10/P90 bands are slightly narrower.
- The new hourly sensor has large attributes. If you do not need its history, exclude it from the recorder; the README section "Hourly forecast" shows how.
- Known issue, as in 0.12.1: with pandas 2, reading time ranges or weather data around a clock change can fail, and so can reading appliance programmes when Home Assistant returns no history. pandas 3 is not affected. If you pinned pandas to version 2, remove the pin.

### Added

- `apps/energy_forecast/energy_forecast.py` — the hourly forecast sensor (`sensor.ha_energy_forecast_hourly`) now also publishes `history`: the last 48 complete hours as `{start, forecast_day_ahead, actual}` plus `history_basis`. `forecast_day_ahead` is the first stored forecast for that hour (at most 25 h ahead, the value the 7/30-day MAE scores); `actual` is the baseline consumption on the training-target basis (EV and appliance sub-meters subtracted, EV-excluded hours `null`), `null` throughout while the actuals are still on the legacy basis (`history_basis: raw`). Missing hours stay `null` (never zero-filled), the spring-forward hour is dropped, and a failure building the history only logs a warning and never blocks the forecast publish. Additive attribute: the `forecast` attribute and the model are unchanged. Read by the EM dashboard consumption chart (past hours).
- `backtest/experiments/chronos_baseline.py` — offline benchmark that compares the LightGBM forecast with pretrained forecasting models used without any training on this house (Chronos-2 with weather and calendar inputs, Chronos-Bolt on consumption history only). It reuses the forecast times of two earlier backtest windows and scores all arms with the existing backtest scorers. The models run in a separate Python env with PyTorch, so neither project env gains a dependency. The steps are documented in `backtest/README.md`. Backtest tooling, nothing to deploy.

- `backtest/shadow_guard.py`, `backtest/shadow_nightly.sh` — the shadow runner now compares its scikit-learn and LightGBM versions with those of the newest live capture and skips the run if they differ, because its results would not match live. It also reports failed runs as a Home Assistant notification when `EM_HA_TOKEN` is set. Backtest tooling, nothing to deploy.

- `backtest/experiments/origin_known_fills.py` — backtest tool for the new handling of not-yet-known consumption (see Changed). It runs the walk-forward with the change on and off, scores the two against each other, and can show which of the two reproduces a captured live forecast. It does not touch the running app.

- `backtest/hourly_shape.py` — read-only backtest that decides whether ha-energy-manager should split each 3 h load block across its hours by the hourly forecast shape instead of evenly. It replays live predict captures at a 24 h lead against actuals and passes only if the shaped split's hourly error is at least 3 % lower over at least 14 days. First run (31 days): 2.1 % lower, so the gate fails and em keeps the even split.

- `apps/energy_forecast/energy_forecast.py` — New sensor `sensor.energy_forecast_hourly` (MQTT mode: `sensor.ha_energy_forecast_hourly`) with the model's hourly forecast for the next 48 hours, for energy-management systems and hourly tariff planning. Its state is the time the forecast was made (`device_class: timestamp`, no unit); the `forecast` attribute holds one `{start, kwh}` record per hour, with `start` carrying its UTC offset. On the spring-forward day the non-existent 02:00 has no record; on the fall-back day the single 02:00 value is the first 02:00. The values come from the existing forecast, so no extra model work runs, and existing sensors are unchanged. In MQTT mode, discovery payloads now leave out `unit_of_measurement` for sensors without a unit. The README has a new "Hourly forecast" section, including how to exclude the sensor from the recorder.

### Changed

- `apps/energy_forecast/model.py`, `apps/energy_forecast/const.py` — **Forecasts change with this update.** For hours ahead, the model needs recent consumption that has not happened yet. Until now it was given placeholders: averages for the same hour of the last week, and a 24 h variability that shrank to zero. On cold days this pushed the forecast clearly too high. Now the variability is held at its current value, and the recent-consumption inputs follow the forecast itself, hour by hour. In a 28-day backtest (November/December) the mean daily error fell from 4.6 to 2.5 kWh and the cold-day bias shrank by about four fifths. Forecasts are usually lower on cold days and sometimes higher. The daytime window (09–18 h) gets slightly worse: its error rises by 0.1 to 0.2 kWh per day, and by about 0.3 kWh in the colder second half of the backtest. Very high-load days can come out too low. The P10/P90 bands use the same inputs and are slightly narrower, so they contain the actual hour less often: 67 % of hours in the backtest, before 73 %. No retrain or configuration change is needed. To go back to the old behaviour, set `ORIGIN_KNOWN_FILLS = False` in `const.py`.

- `apps/energy_forecast/energy_forecast.py` — The hourly `Interval calibration: status=… n_days=…` log line now logs at INFO only on the first update after a restart and when the calibration status or the number of calibration days changes. Every other update logs it at DEBUG. Before, the same line appeared at INFO 24 times a day. The warning for a calibration factor above the threshold is unchanged.

- `apps/energy_forecast/model.py` — the `lag_24h … NaN values` WARNING no longer fires on every prediction. Of the 48 horizon rows, 24 look up `lag_24h` in the future and are NaN by construction; the warning now counts only NaNs beyond those and fires when more than half of the remaining rows are missing (a real gap in `recent_actuals`). It is also logged once per distinct NaN count, so a burst of `get_scenario` calls (EM's legionella candidate walk scores up to 24 hours back-to-back) no longer repeats the identical line. Lags of 48 h and longer behave as before. Log-only, no change to predictions.

### Fixed

- `backtest/em_score.py` — the EM-rule shadow scorer no longer refuses a window only because older shadow rows outside it were made by an earlier version of the arm code. It now applies `--since` first and checks that the rows left share one arm code. Before, every reading since 2026-12-03 stopped with `rows come from different arm code`. New option `--origin-since` (local time, inclusive) also leaves out forecast runs issued before a given time. Use it after a ship: runs from before the ship look 48 h ahead and would otherwise be scored as if they came from the new code. Backtest tooling, nothing to deploy.

- `apps/energy_forecast/model.py`, `apps/energy_forecast/clustering.py`, `apps/energy_forecast/energy_forecast.py`, `apps/energy_forecast/capture.py` — **a part of the saved model that cannot be loaded is no longer ignored.** Packages that are not pinned can change on any restart, and a new scikit-learn version may not read the old model files. Until now the daily-pattern part could go missing this way without a log line, and the forecast ran without it until the next retrain. For the main model the same error would have stopped the app from starting.
  - Every part that fails to load is logged as a warning.
  - The app retrains at startup when a part is missing, or when scikit-learn or LightGBM changed since the last training (major or minor version), even if the last retrain was less than 6 hours ago. If that does not help, it tries again after an hour, at most three times per start.
  - While something is missing, or the daily-pattern part loads but cannot predict, Home Assistant shows the notification "HA Energy Forecast: model incomplete". It disappears once the model is complete again.
  - A rollback (`energy_forecast_rollback_model`) first checks that the archived model can be loaded and otherwise keeps the current one.
  - No configuration change is needed. The first start after this update does not retrain because of the version check, as older models do not store their versions.

- `backtest/capture_frame.py`, `backtest/audit_features.py` — replays of captured models now stop, or skip the capture and say so, when part of the model cannot be loaded in the current environment. Before, they reported values that live never served.

- `scripts/deploy.py` — the deploy now waits for AppDaemon to come back after the restart instead of exiting right away with "ready in ~2 minutes". It reads the add-on log every 10 s until AppDaemon logs `App initialization complete` after the restart (at most 180 s), then lists ERROR/CRITICAL lines from after the restart (the add-on is shared, so lines may come from ha-energy-manager apps). Prints `AppDaemon started` or `NOT READY after 180s` (exit 0 either way; a slow start is inconclusive), exits 1 on a CRITICAL line. `--no-wait` keeps the old behaviour (restart and exit).

## [0.12.1] - 2026-12-07

Patch release on top of 0.12.0. Three changes reach the live forecast: the DHW override correction now applies only at the override hour (#122), P10/P90 bands move with a pending override, and a weather-provider outage reuses the last good weather forecast instead of training medians. The app also makes fewer HA history calls (#130). Calibrated bands (#121) and `KEEP_NAN_LAG_ROWS` (#123) ship switched **off**. Most entries below are offline backtest and operator tooling that does not touch the running app.

### Upgrading from 0.12.0

- **Replace the whole `apps/energy_forecast/` folder**: `interval_calibration.py` is new and is imported at startup.
- No new config keys, services, sensors or Python packages. Model, caches and `pred_history.json` keep working; `pred_history.json` gains a `"bands"` key on the next write.

### Added

- `backtest/experiments/setpoint_133.py`, `backtest/experiments/setpoint_133_score.py` — #133 replay of the morning room-setpoint jump (offline tooling only, no app change).
  - The runner re-runs every hourly predict capture against the model that served it, unchanged (`base`, must reproduce live) and under three forecast-time variants: `spprofile` (room setpoint from its 7-day hour-of-day pattern), `tpcap` (thermal-pressure features capped at the model's training 99th percentile) and `noss` (diagnostic: the deficit fades to 0). Rows use the shadow row format plus a code-version stamp, so re-running after a code change reprocesses instead of mixing versions.
  - The scorer prints the hour-to-hour jump at morning setpoint steps against all other hours, the EM decision rule per variant, and the decision under the frozen #133 rule.
  - First reading (`docs/analysis/2026-12-04-133-setpoint-replay.md`): no candidate eligible; the diagnostic `noss` passes the EM rule and halves the jump.
- `scripts/pull_ha_data.py`, `scripts/_share.py` — the data pull is now version-controlled and safe to re-run (operator tooling, nothing to deploy).
  - **It never lets a worse copy win.** A remote `energy_history.csv` with fewer than 90 % of the local rows, or a shorter time span, does not replace the local copy. Nor does a smaller `regime_log.jsonl`. The remote file is saved beside the local one as `.remote-<timestamp>` and a WARNING is printed; after a normal pull the previous `energy_history.csv` is kept as `.prev`.
  - **It keeps forecast history beyond HA's 30 days.** Each pull merges `pred_history.json` into `data/pred_history_archive_<basis>.json`. Inside the live 30-day window the live values win, so evicted EV hours also leave the archive. A change of the actuals basis starts a new file.
  - **It always uses the main checkout's `data/`,** also when run from a worktree such as `.worktrees/train`.
  - **It replaces `pull_captures.py`:** use `--only captures`. Exit codes: 1 = a capture folder could not be listed or a capture was skipped, 2 = credentials missing, 3 = connection failure.
  - **Samba credentials have no default user any more.**
- `scripts/check_public_hygiene.py`, `.pre-commit-config.yaml`, `tests/test_public_hygiene.py` — a leak guard for this public repo. A commit fails when it contains a credential with a default value, a token, a private IP address, an e-mail address, a data file under `scripts/`, `backtest/` or `data/`, `apps/apps.yaml`, or a literal listed in your local, gitignored `.hygiene-denylist`. CI runs the same check over every tracked file and now also lints `scripts/`.
- `scripts/README.md`, `tests/test_scripts_catalogue.py` — how operator scripts are organised: the layout, where to run them (`.worktrees/train`), the types of script, a recipe for new ones (including the public-repo checks before `git add -f`), and a catalogue. Every tracked script declares a `SCRIPT_META` header (purpose, reads, writes, credentials, live writes).
- `scripts/deploy.py`, `scripts/check_ha_status.py`, `scripts/check_ha_logs.py`, `scripts/check_cold_onset_gate.py`, `scripts/measure_override_trim_122.py`, `scripts/measure_dhw_cycle_energy_126.py` — now tracked, and cleaned before publishing.
  - `deploy.py` has no default Samba user, and imports without pysmb installed.
  - The check scripts read and write the main checkout's `data/` and `logs/`.
  - The #122 script runs under `python -I`, with no `PYTHONPATH` needed.
- `apps/energy_forecast/const.py`, `apps/energy_forecast/model.py` — switch `KEEP_NAN_LAG_ROWS` (#123 item 1), **off**: forecasts are unchanged. When turned on in a later release, training keeps the rows whose only missing values are lag/rolling features: about 21 % of the rows today, namely the first 14 days of history and the hours after gaps in the energy history. LightGBM handles the missing values; with the scikit-learn fallback the switch has no effect. In the 2026-12-02 simulation this lowered the cold-day over-forecast from +12.9 % to +8.3 %; it is turned on only after an out-of-sample check on 2026-12-03..16. No new config keys or sensors.
- `backtest/walkforward.py` — walk-forward arms `keeplag` (the switch above on), `s1` (LightGBM seed 1, the noise arm of the EM decision rule) and `keeplag_s1`. Offline tooling only.
- `apps/energy_forecast/interval_calibration.py`, `apps/energy_forecast/energy_forecast.py` — calibrated P10/P90 bands for the 3 h blocks, today/tomorrow totals and next 3 h, computed in **shadow** (#121 phase 1). Today's published block and day bands are sums of hourly quantiles and far too wide: block bands cover 92–97 % in winter, day bands 100 % at 26–42 kWh width. The calibrated bands rescale each block's band from the last 28 days of forecast errors, per time-of-day slot. Day and rest-of-today bands combine the calibrated blocks. They need 10 days of stored bands before they appear. Until the switch `INTERVAL_CALIBRATION_LIVE` in `const.py` is turned on in a later release, they are only logged and recorded in predict captures; the published sensors keep the current bands. `pred_history.json` gains a `"bands"` key (served P10/P90 per hour, 30 days). Older files load unchanged. No new config keys or sensors.
- `backtest/interval_shadow.py` — `python -m backtest.interval_shadow data/captures --pred-history data/pred_history.json --since <date>` scores the shadow bands against the current ones on the 06 h and 18 h runs. Verdict rule, fixed before any data: PASS needs interval score ≥ 10 % lower, P90 exceedance ≤ 15 %, P10 undershoot ≤ 20 %, and no week (with ≥ 4 scored days) above 25 % P90 exceedance; fewer than 14 days is INCONCLUSIVE. Offline tooling only.
- `scripts/analyze_energy_signature.py` — `--digest 7` prints what the insights queue would have shown in the last 7 days (alerts found, records still held) for the weekly PM shadow run; `--fetch-tail` now fetches as many past days of weather as needed to close the gap since the weather cache ends (`backtest/data.py`, up to 92 days).
- `scripts/analyze_energy_signature.py` — owner verdict on the replayed insights (175 of 176 right): "month so far" at most weekly, records held 2 days so a streak is shown once and at most weekly per kind, weather-adjusted texts give kWh and name the reference weeks, records say "since <date>" when a meter started mid-year.
- `scripts/analyze_energy_signature.py` — heat-pump efficiency monitoring: `--fetch-ha-stats` reads the heat pump's lifetime heat/electricity statistics from HA (read-only), derives a daily heating COP from heating-only hours and flags days or runs where the COP is unusually low or high for the outdoor temperature.
- `scripts/analyze_energy_signature.py` — month-to-date comparison: from the 7th of the month, the month so far vs the same days of the previous month (measured, with mean temperatures), shown when it differs by 5 % or more.
- `scripts/analyze_energy_signature.py` — night base-load monitoring now judges each night against the heating use of that day (the heating circulation pump is not on the heating sub-meter), so heating-season nights no longer raise false "base load rising" alerts.
- `scripts/analyze_energy_signature.py` — offline, weather-adjusted consumption comparison on `data/`. It fits daily kWh against heating degree-days (base 15 °C) on a reference window and reports how far the current window is above or below what that fit expects at the current weather, with a 90 % interval. It covers last 7 days vs the 4 weeks before, last 4 weeks vs the 4 weeks before, and last 4 weeks vs the same weeks a year ago, for the total and for heating, hot water, appliances and the rest. Significant results are printed as plain sentences. `--walk` replays every day of the history and reports how often a significant insight would have come up. Stage 0 of `docs/superpowers/specs/2026-12-01-energy-insights-vision.md`. Offline tooling only; the live forecast is unchanged.
- `scripts/analyze_energy_signature.py` — stage 0d: plain week-over-week (Mon–Sun) and month-over-month totals with mean temperatures, known breaks in the history (the battery's night-time inverter loss from 2026-07-26) that no comparison, baseline or record crosses, records that say "since <date>" when cut by a break, and low priority for minor records so they only fill quiet days. Offline tooling only; the live forecast is unchanged.
- `scripts/analyze_energy_signature.py` — stage 0c: new insight families from statistical process control on the daily weather-adjusted residual (one unusual day beyond 3σ, 2 of 3 days beyond 2σ, 8 days in a row above or below, 6 days steadily rising or falling; robust to autocorrelated series), a night-time base-load value (01–05 h, without heating and hot water) monitored for drift, and 7-day records. Fewer false alarms: a heating-season start is no longer judged against the summer, comparisons outside the reference weather never become insights, and "since recording began" records need a full year of data. Weekly insights are shown at most one day after they are found. Offline tooling only; the live forecast is unchanged.
- `scripts/analyze_energy_signature.py` — stage 0b: the fit now uses a 2-day smoothed heating degree-day value (the building reacts to temperature with a delay), and each comparison is calibrated against the script's own past results, so a merely colder or warmer window no longer reads as a change in behaviour. Insights are only reported when the calibrated change is unusual and larger than the window's own noise. New: highest/lowest-day records (this year, last 365 days, since recording began) and a simulated delivery queue (one insight per day, shelf life per kind, no repeats) that reports how many days would have had something to show. Offline tooling only; the live forecast is unchanged.
- `backtest/wf_score.py` — EM decision rule for choosing between shadow arms: `em_windows()`, `em_summary()` and `em_verdict()`. An arm is judged on the windows ha-energy-manager acts on. The 06 h run is scored on today's daytime (09–18 h) and the night after it; the 18 h run on tonight (18–09 h) and tomorrow's daytime. Each run is scored on daytime-window error, night-window error and 3 h-block error. An arm must not be worse than base on any of them, beyond 3 %, 0.2 kWh or the `s1` seed noise. It must be better on at least one, by more than that noise. Guardrails: the #118 cold-day bias, block P90 exceedance and next-day swing. This replaces `shadow_verdict()` and `candidate_verdict()` as the deciding verdict; hourly MAE is no longer a criterion. Offline tooling only; the live forecast is unchanged.
- `backtest/em_score.py` — `python -m backtest.em_score <captures> --out <folder> [--out <folder>]` scores one or more shadow output folders with the EM rule. It prints the window summary and one verdict per arm, ranked by day + night error.
- `backtest/experiments/combo_arms.py` — replays stacked cold-bias arms (`droptp_nb` with `shapecl` and/or `clrecent`) on the shadow window into a separate folder. The live shadow window and its arm code are untouched.
- `backtest/shadow.py`, `backtest/shadow_nightly.sh` — shadow runner: logs the frozen backtest arms' forecasts on live captures (real weather forecast included) and scores them. Safe to rerun; missed nights are caught up. Offline tooling only; the live forecast is unchanged.
- `backtest/walkforward.py`, `backtest/regime_arms.py` — three walk-forward arms for the cold-day over-forecast (`shapecl`, `clrecent`, `rescale`). Offline tooling only; the live forecast is unchanged.
- `backtest/wf_score.py` — `candidate_verdict()` scores an arm against fixed criteria: cold-day bias, 6–10 °C bias, 3 h-block error and next-day swing.

### Changed

- `backtest/shadow_nightly.sh` — the 6-hourly shadow pull now calls `scripts/pull_ha_data.py --only captures --data-dir "$DATA"` from the code checkout (the train worktree), instead of the untracked `scripts/pull_captures.py` in the main tree.
- `scripts/archive/backfill_compare_solaredge.py` — the finished one-off moved to `scripts/archive/`.
- `tests/test_weather.py` — the test fixtures use neutral coordinates and postal code (Bern) instead of real-locality values.
- **BEHAVIOUR — P10/P90 follow the DHW override correction (#121).** `apps/energy_forecast/energy_forecast.py`: when a DHW override is pending, the published hourly forecast already includes its energy at the override hour, but the P10/P90 bands did not, so the forecast could sit above its own P90. The bands now shift by the same amount (floored at 0). This affects only hours with a pending override; block and day bands at those hours move with it.
- `apps/energy_forecast/energy_forecast.py` — the physics sensor refresh no longer fetches history for the `room_thermostats[].climate_entity` entries (#130). That copy has had no reader since the physics heating removal, so `recalibrate_physics` and every hourly cycle now make fewer HA history calls. Forecasts are unchanged. `climate_<entity>.csv` caches are no longer refreshed for thermostat entities that are not in `climate_entities`.
- `apps/energy_forecast/physics.py` — dropped the unused `dhw_tank_volume_l` copy from `physics_schedule.json` (#94). The tank volume still comes from `physics.dhw_tank_volume_l` in your config, so forecasts are unchanged. An existing schedule file's stale copy is ignored on load and disappears the next time the file is written.
- `backtest/capture_replay.py` — `replay_train()` can apply a backtest arm, and now raises if `train()` was skipped.
- `backtest/README.md` — new "EM decision rule" section: how ha-energy-manager uses the forecast, the rule's criteria, and how to score stacked arms.
- `backtest/README.md` — how to run and score the new arms. The #120 shadow now counts only days after 2026-11-25.
- **DHW override correction trimmed to the override hour (#122).** When a DHW override (legionella or comfort boost) is committed via `set_dhw_schedule`, the published forecast now adds only that cycle's energy at the committed hour. The modelled knock-on effects later in the day (a second reheat about a day later, and negative "skipped reheat" hours) are no longer applied: on live data they made the forecast worse and produced hours forecast at exactly 0.0 kWh. Measured on 47 live updates with a pending override: 3 h-block error −0.021 kWh, hourly −0.024 kWh, exact-zero hours 45 → 0. Training is unchanged.

### Fixed

- `scripts/check_public_hygiene.py` — the credential-default rule now also catches credential defaults in JSON-escaped form (inside notebooks), which it missed before; such a default had stayed in `notebooks/forecast_performance.ipynb` (removed by the 2026-12-03 history rewrite).
- `apps/energy_forecast/energy_forecast.py`, `apps/energy_forecast/weather.py` — weather-provider outages. When neither SRG nor Open-Meteo returns a forecast that reaches the end of tomorrow, the hourly update now reuses the last good weather forecast (for up to 24 h, as long as it still covers tomorrow) and logs one WARNING per outage. Before, it predicted with weather filled in from training medians: during the 2026-12-02 network outage that gave less than a third of the earlier forecast for the next day. Without a usable earlier frame (for example right after a restart) the median path runs as before, but those hours are no longer recorded in the accuracy history, so they cannot inflate the MAE sensors or trigger an adaptive retrain. No new config keys or sensors.

---

## [0.12.0] - 2026-11-22

First release since 0.11.18 that brings the whole 0.12 line to `main`. It adds accuracy reporting you can read in HA, a more stable day-ahead forecast, and several fixes found on live installs. Details are per-feature below; the alpha-by-alpha history is in the git log.

### Upgrading from 0.11.x

- **Replace the whole `apps/energy_forecast/` folder**, do not copy single files. Four modules are new (`accuracy.py`, `capture.py`, `heating_season.py`, `physics.py`); an old install with only some files updated fails on import. No new Python packages are needed.
- Your existing model, caches and `pred_history.json` keep working. The next scheduled retrain builds the new feature set (87 columns).
- **Check `heating_temp_on` / `heating_temp_off` if you set them.** They are now thresholds on the *daily mean* outdoor temperature (before: hourly temperatures, defaults 14/18 °C). Set both or neither; one alone is ignored with a warning. Unset, they are learned per installation at each retrain.
- With `baseline_mode: true`, the actuals used for MAE/bias now exclude the baseline sub-meters (same definition the model trains on). Expect `mae_*` values to shift once; it is a measurement change, not a forecast change.
- Hourly forecast publishing and sub-sensor history re-derived from HA are unaffected by the upgrade.

### Added

- Accuracy sensors: `sensor.energy_forecast_block_mae_7d` / `_30d` (MAE of 3 h block totals) and `sensor.energy_forecast_daily_bias_7d` / `_30d` (mean forecast minus actual per calendar day, negative = under-forecast), plus a naive same-hour baseline for comparison.
- `get_scenario`: schedule values may be `{"start": "HH:MM", "program": "<label>"}`; appliance bookings can be sized by their upper-quartile profile (`delta_kwh_hi`).
- DHW override handling (`set_dhw_schedule`, `recalibrate_physics`): committed legionella and comfort-boost cycles now correct the published forecast and are replayed in training only if the tank data shows they ran.
- Heating-season detection from daily-mean outdoor temperature with learned thresholds; `heating_season` attribute on `sensor.energy_forecast_today`; example automation in `docs/examples/heating_season_automation.yaml`.
- Daily update check: a persistent notification when a newer release exists (skipped on alpha/beta builds; `update_check_enabled`).
- Opt-in `capture_inputs` (default `false`) records exact retrain inputs for offline replay; opt-in `drop_feature_groups` (default `[]`).
- Regime stability log (`regime_log.jsonl`), standalone Docker example files, and a developer `backtest/` package (not deployed to HA).

### Changed

- The day-ahead forecast is steadier: the heating-buffer feature is a trailing 24 h mean, the regime feature uses out-of-fold labels (no more flips when the weather source changes), and the heating projection runs once per day from the forecast daily mean instead of per hour.
- With `ev_charging_sensor` set, EV-charging days are no longer excluded from regime clustering or MAE tracking.
- The earlier physics space-heating model was evaluated, found to add no measurable accuracy, and removed before this release; the DHW/legionella and scenario features that remain do not depend on it.

### Fixed

- Over-forecast of heating-season consumption after heating onset (indoor-temperature projection, per-room setpoints, live-setpoint blend).
- DST fall-back crashes (duplicate 02:00 hour, ambiguous floor) and a weather-fetch failure that broke the whole sensor update.
- Open-bucket cache poisoning for high-frequency meters, the 10 s history timeout on weekly resync, Open-Meteo archive retry on 5xx/429, counter resets zeroing battery/appliance sub-sensors.
- Retrain-age gates read in the wrong time zone; `set_dhw_schedule` no longer blanks `get_scenario` until the next publish; today's P10/P90 block totals now blend elapsed actuals like the P50.

---

## [0.12.0-alpha-44] - alpha development log (summarised in 0.12.0 above)

### Added
- `backtest/arms.py`, `backtest/runner.py`, `backtest/experiments/halflife.py`, `backtest/README.md` — `Arm` gets an optional `patch(fold, weather)` hook, a context manager entered around `train()`, for arms that need to change something `train_kwargs` cannot reach (for example scaling the LightGBM `sample_weight`). New experiment `halflife` compares `weight_halflife_days` 30–180 and temperature-similarity sample weights against the live 60 days; result in ROADMAP #88 (no gain on cold days, 60 kept). Backtest tooling only, not uploaded by `deploy.py`, no change to forecasts.
- `apps/energy_forecast/model.py`, `energy_forecast.py`, `const.py` — new opt-in config key `drop_feature_groups` (default `[]`, no change to forecasts). Listing `thermal_pressure` trains the model without the six thermal-pressure and infiltration features; listing `heating_buffer` also drops `heating_buffer_temp`. It takes effect at the next retrain, including when you remove it again; a saved model keeps its own feature list, so a restart in between changes nothing. An unknown group name stops startup with an error instead of silently training the full model. `sensor.energy_forecast_thermal_pressure_net` keeps its value when the features are dropped. Experimental: leave it empty until the shadow check passes (ROADMAP #120).
- `backtest/walkforward.py`, `backtest/wf_score.py`, `backtest/README.md` — the `droptp` arm now trains through the real `drop_features` argument, a new `droptp_nb` arm also drops `heating_buffer_temp`, and `wf_score.shadow_verdict()` applies the #120 criteria (hourly and 3 h MAE non-inferior at 2 %, next-day swing at least 25 % lower, cold-day bias not larger in magnitude) and returns PASS, FAIL or INCONCLUSIVE. The README gains a "Shadow check for #120" runbook. Developer tooling, not deployed to HA.
- `backtest/live_gate.py`, `backtest/README.md` — new command `python -m backtest.live_gate data --since "<deploy or retrain time>"` reads the live `pred_history.json` and prints the cold-day gate of ROADMAP #118: PASS when the pooled cold-day bias is within −12 % to +6 % of consumption on at least 14 cold days (daily mean ≤ 10 °C), FAIL outside the band, INCONCLUSIVE with fewer cold days or when the stored actuals do not carry the `"actuals_basis": "target"` marker (appliance-free actuals, #117). Only target hours from 24 h after `--since` count. Days the weather data does not cover are never cold and are named in a WARNING. Developer tool, not deployed to HA; no change to the app.
- `apps/energy_forecast/accuracy.py`, `apps/energy_forecast/energy_forecast.py` — four new accuracy sensors (ROADMAP #114). `sensor.energy_forecast_block_mae_7d` / `_30d` is the MAE of 3 h block totals (kWh per block; clock-aligned blocks, counted only when all 3 hours have actuals). `sensor.energy_forecast_daily_bias_7d` / `_30d` is the mean of forecast minus actual per day (kWh/day, negative = under-forecast) over days with at least 22 hours of actuals; its attribute `bias_pct` is in % of consumption. The block sensors carry the naive same-hour mean (days −2..−8) as a guardrail: `skill_vs_naive_pct` is above 0 when the forecast beats it, and they also report the hourly figures as `hourly_mae`, `hourly_naive_mae` and `hourly_skill_vs_naive_pct`. A window with no data publishes `unavailable` with null attributes, never 0.0, also in MQTT mode. They use the same stored actuals as `mae_7d`. The per-hour definitions mirror `backtest/wf_score.py` (the naive mean is pinned by a parity test). The live sensors pool every complete block in the window, while the backtest averages per scored day, so the two agree only on days without gaps. States are rounded to 4 decimals (block MAE) and 3 decimals (daily bias). Existing `mae_*` and `relative_mae_*` sensors are unchanged. A failure in the computation logs a warning and never stops the forecast publish. No config change required.
- `backtest/runner.py`, `backtest/score.py` — the lean backtest kit summary gains `mae3` (3 h-block MAE), `dMAE3%` and a naive same-hour-mean line per segment. Developer tool, not deployed to HA. Result files from before this change still summarize, with the new columns empty.
- `backtest/capture_frame.py`, `backtest/walkforward.py`, `backtest/wf_score.py`, `backtest/audit_intervals.py`, `backtest/audit_features.py`, `backtest/README.md` — walk-forward backtest on a live retrain capture, for developer use; not deployed to HA and no change to the app. One retrain capture holds the full live history, so cutting it at a date gives the inputs live had then: `python -m backtest.walkforward data/captures --start … --end … --arms base jit` runs the real `train()` / `predict()` / `predict_intervals()` day by day (daily retrain, four forecasts a day), including climate, tank and sub-meter inputs and the P10/P90 bounds that the lean kit frame lacks. `wf_score` reports 3 h-block and daily errors, a naive same-hour-mean baseline, the cold-day bias gate from ROADMAP #118 and how much the next-day total moves between forecasts; hourly MAE is secondary. The `jit` arm (same model retrained one hour earlier) is the noise floor to compare against. `audit_intervals` reports interval coverage as shipped and after recalibration on served errors; `python -m backtest.audit_features data/captures` compares every feature as served with the value later trained on. Needs the env that matches the HA host, like `capture_replay`. Findings from the first use are in `docs/analysis/2026-11-13-forecast-improvement-audit.md`; follow-ups are ROADMAP #117–#123.
- `apps/energy_forecast/model.py`, `energy_forecast.py`, `const.py` — `get_scenario` now supports sizing an appliance booking by its upper-quartile power. (1) The `schedule` values of `energy_forecast/get_scenario` may be a dict `{"start": "HH:MM", "program": "<label>"}` as well as a plain `"HH:MM"`, `"off"` or `None`; the program selects that program's learned profile. (2) `_learn_appliance_signatures()` additionally stores `hourly_profile_hi` (column-wise mean of the outlier-filtered cycles whose total kWh is at or above the 75th percentile of the retained cycle totals; mean of all windows when fewer than 4) for each signature and each program; signature files written before this change lack the key and fall back to the mean profile. (3) Each record of the `energy_forecast_scenario_result` event carries a new `delta_kwh_hi` column, the appliance overlay built from the upper-quartile profiles (program hi, then program mean, then combined hi, then combined mean). It is appliance-only: the DHW-schedule delta is added to `delta_kwh` but not to `delta_kwh_hi`. `predicted_kwh` and `delta_kwh` are unchanged (guarded by a golden-output test).
- `apps/energy_forecast/capture.py`, `energy_forecast.py`, `weather.py`, `const.py`, `backtest/capture_replay.py` — opt-in live input capture for exact offline replay. Set `capture_inputs: true` in `apps.yaml` (default `false`) and the app records, under `apps/energy_forecast/captures/`, exactly what each retrain passes to `train()` (plus a pre-train physics state copy and a `.ref/` copy of the resulting model files) and what each hourly update passes to the prediction path (raw inputs including the served weather frame and its source, physics state, pre-override model output, and the published vector). Files are gzip-pickle with a JSON sidecar holding library versions; retention is 45 days with a 1 GB hard cap, and capture writes never raise. Published values are identical with the flag on or off. `fetch_forecast` now tags its frame with `attrs["weather_source"]` (`srg` or `open_meteo`), metadata only. Capture warnings go to the AppDaemon app logger. New developer tool `python -m backtest.capture_replay <captures_dir>` replays captures and reports (without pass/fail) two round-trip checks: predict within 1e-6 kWh/h, and retrain followed by next-day total within 0.1 %. Purpose: live currently loses to a naive same-hour mean and over-forecasts cold days by about 2.5 kWh/day, and no offline replay reproduces it; captures make exact replay possible.
- `backtest/` — new offline backtesting package for developer use; not deployed to HA (`deploy.py` does not upload it). Replays the real `EnergyForecastModel.train()`/`predict()` under declarative arms (feature drops, weather transforms, LightGBM seed overrides) across time-series folds and scores each arm against a base arm via a (fold, ISO-week) block-bootstrap CI, with an optional seed noise floor (`--seeds`) and cold/warm split. Leak guards: training is strictly before each fold, the system clock is frozen per fold origin, and each forecast window carries 15 days of weather history (a prototype without this understated the base arm and overstated temperature's value). `--repro` replays the base arm at 25 h lead over the last 28 days (weekly retrains) and reports, without pass/fail, how far it is from live `pred_history.json`. Run via `python -m backtest <experiment>`; ships with a first experiment `temp_ablation`.
- `apps/energy_forecast/energy_forecast.py`, `model.py`, `clustering.py`, `const.py` — regime stability log (ROADMAP #110, Part A). Each hourly sensor update now appends one JSON line to `regime_log.jsonl` (next to `pred_history.json` in the app directory) recording tomorrow's regime: `ts` (timezone-aware), `last_trained` (the model's stored training timestamp, unconverted, to identify retrains), `target_date`, `tomorrow_kwh` (the published value), `label`, and `proba` (class probabilities). Purpose is to measure how often the hard regime label flips tomorrow's forecast before choosing a fix. Logging is observation only: no forecast values change (guarded by a golden-output test), it is skipped when regimes are disabled, and any failure to capture or write only logs a warning. The file grows unbounded and is gitignored. Adds `RegimePredictor.predict_proba()` in `clustering.py`. No config change required.
- `README.md`, `standalone/` — added a Standalone Docker Deployment section and example files (`Dockerfile`, `docker-compose.yml`, `appdaemon.yaml.example`, `secrets.yaml.example`) for running AppDaemon outside the HA Supervisor add-on. Uses a plain `python:3.12-slim` base rather than an Alpine image, and wires credentials through AppDaemon's `!secret` mechanism against a gitignored `secrets.yaml` instead of typing them directly into `appdaemon.yaml`. Addresses discussion #6. (Ported from GitHub PR #23 by @housemaister.)
- `apps/energy_forecast/physics.py`, `model.py`, `energy_forecast.py`, `const.py` — UA_eff
  calibration eligibility rework (ROADMAP #92): replaces the old November–March month-list gate
  with a three-tier eligibility resolver, `_resolve_heating_eligibility()`. **Tier 1
  (`sub_meter`)**: when a `heating_sub_meter_sensor` (space-heating-only kWh) is configured, night
  windows are gated on measured sub-meter draw exceeding `HEATING_SUB_METER_MIN_KWH`, and the
  regression target switches to the sub-meter's own kWh series instead of
  `gross_kwh - Q_base_el` — the most direct measurement available. **Tier 2 (`heating_active`)**:
  falls back to the existing `heating_active_entity` boolean when no sub-meter is configured.
  **Tier 3 (`temperature_fallback`)**: last resort when neither sensor exists — gates on outdoor
  temperature alone until `Q_base_el` has been calibrated at least once (`q_base_el_calibrated`
  flag, newly set in `calibrate()` immediately after a successful base-load fit), then adds a
  load-floor condition (`gross_kwh - Q_base_el > UA_EFF_FALLBACK_MIN_LOAD_KWH`) once that
  calibration is trustworthy. `_calibrate_ua_eff()` also now excludes EV-charging and away hours
  from its candidate windows (previously only `_calibrate_dhw_daily`/`_calibrate_base_load` did),
  requires ≥10 distinct calibration nights (not just ≥30 rows, which a single long night could
  satisfy on its own), and sanity-bounds the fitted UA_eff to
  `[UA_EFF_SANITY_MIN_W_PER_K, UA_EFF_SANITY_MAX_W_PER_K]`, discarding and logging a WARNING on
  violation. `_find_passive_windows()` (`model.py`) accepts a `dhw_rising_precomputed` mask so the
  DHW-rising diff is computed on contiguous nighttime data before eligibility filtering, not on
  the already-gapped eligible subset (which would compare non-adjacent hours across a gap).
  `calibrate()`, `EnergyForecastModel.train()`, and both `EnergyForecast` call sites
  (`_retrain()`'s `self._ml_model.train(...)` and the on-demand `recalibrate_physics` service)
  now thread `heating_active_df`, the new `heating_sub_meter_df`, `ev_df`, and `away_df` through
  to `_calibrate_ua_eff()` end to end; `_retrain()` caches all four alongside the existing
  energy/weather cache so `recalibrate_physics` resolves the same eligibility tier the scheduled
  path would, rather than silently falling back to a weaker one. New `heating_sub_meter_sensor`
  config key (default `None`) under `physics:`. **Manual step required to activate tier 1 on the
  live instance**: add `heating_sub_meter_sensor: sensor.em_kermi_bridge_kermi_electricity_heating`
  to the live `apps.yaml`'s `physics:` block — without it the install falls through to tier 2
  (`heating_active`, already configured via `heating_system_active_entity`), a strict improvement
  over the old month-list gate on its own but not the sub-meter-measured target this feature
  exists for.
- `apps/energy_forecast/energy_forecast.py`, `const.py` — daily update-check: compares the running `__version__` against the latest GitHub release tag (`GET /repos/m-zenker/ha-energy-forecast/releases/latest`) once a day at 09:00 local time, and creates a `persistent_notification` when a newer release is available. Skipped entirely on `-alpha`/`-beta` builds (the maintainer's own dev instance always runs ahead of `main`). Dedup state persisted to `update_check_state.json` so each new version notifies at most once. New `update_check_enabled` config key (default `true`) disables the check entirely — no scheduling, no network calls. #91
- `apps/energy_forecast/physics.py` — DHW Override Deterministic Forecast Correction, Phase A
  (closes ROADMAP #93 / #84). Three interlocking additions. **(1)** `override_history` — the
  persisted DHW schedule data model (`physics_schedule.json`) gains an append-only list that
  records every committed override: kind (`legionella` or `comfort_boost`), date, hour, target
  temperature, UTC commit timestamp, and an optional `cancelled_at` timestamp. Cancellation
  stamps a history entry rather than deleting it, keeping the list auditable and enabling correct
  reconstruction during future retrains. `commit_dhw_schedule()` is rewritten with merge
  semantics: multiple override kinds coexist independently so a comfort_boost commit in a future
  phase does not evict a pending legionella entry; last-write-wins dedup prevents duplicate
  `(kind, date, hour)` entries on repeated commits. **(2)** `compute_training_override_delta()`
  — for use in `train()`: simulates one joint with-overrides DHW tank trajectory (applying all
  entries in `override_history` at once, not per-override diffs summed), diffs it against an
  override-blind baseline, terminates the energy tail at the first hour the two trajectories
  reconverge within 0.1 °C, and clips each hour to a sanity bound (`|delta| ≤
  max(with_overrides_kwh, baseline_kwh)`) — logging a WARNING on any violation. **(3)**
  `compute_serving_override_delta()` — the serving-side counterpart, driven from the current
  `committed_override`, for use in `_update_sensors()`.
- `apps/energy_forecast/model.py` — `train()` now subtracts the training-side override delta
  (computed via `compute_training_override_delta()` from the full `override_history`) from
  `gross_kwh` once, upstream of both physics calibration and the LightGBM training target —
  a single shared correction that closes the 2026-08-04 retrain bug where reconstruction
  replayed only the most-recently committed override, not the override actually in effect for
  each historical row. Training rows predating the earliest `override_history` entry (rows
  recorded before this fix shipped, with no override to reconstruct from) are down-weighted
  via the existing sample-weight mechanism so any override-shaped noise in those rows fades
  out more quickly.
- `apps/energy_forecast/energy_forecast.py` — `_update_sensors()` now adds
  `compute_serving_override_delta()` to `predicted_kwh` unconditionally after `model.predict()`
  returns, then floors the result at zero. The correction is additive and post-model — never
  fed back into `physics_kwh` or the trained model — so the tree's own feature weighting
  cannot discount it. Direct serving-path fix for the 2026-08-04 live bug where a committed
  legionella override barely moved the published forecast.
- `apps/energy_forecast/ha_data.py` — two new helpers support hybrid EV-detection when a
  wallbox sensor is configured alongside a threshold. `ev_sensor_coverage()` returns the
  `(start, end)` hour-floored timestamp range the wallbox sensor cache actually contains, or
  `None` when the cache is empty — gives `_retrain()` a precise boundary for which rows the
  sensor can speak for. `split_ev_charging_hybrid()` uses exact per-hour wallbox kWh inside
  that coverage window and falls back to threshold detection outside it, so pre-wallbox EV
  sessions are correctly excluded from training rather than silently retained as normal
  household load.
- `apps/energy_forecast/energy_forecast.py` — `heating_season` attribute added to `sensor.energy_forecast_today` showing the active on/off thresholds, their source (learned/config/default), the label source (meter/entity/none), the number of labelled days used for learning, and the mismatch rate. Visible under the sensor's attributes in the HA developer tools.
- `docs/examples/heating_season_automation.yaml` — example HA automation for a stable daily heating-season switch: uses the daily-mean outdoor temperature forecast, enforces a 48 h minimum dwell time to avoid toggling on unsettled weather, and includes a frost-override that forces heating on below 4 °C regardless of dwell state.
- `scripts/backtest_heating_feature.py` — gitignored offline analysis script comparing heating-feature variants on historical data; meter label paired with the daily-mean rule cut day-ahead MAE by 5 % for September 2026 against the old hourly hysteresis projection.
- `apps/energy_forecast/ha_data.py` — the climate cache (`climate_*.csv`) now also records each Netatmo room's `heating_power_request` (valve demand, 0–100) per hour. The hourly value is the max of the states seen during the hour and the state in force at the hour's start, so a valve that was open at the top of the hour and closed minutes later still counts as heat delivered. The state carries across quiet hours with no recorder rows. An unavailable state ends the carry: those hours stay NaN rather than being read as "closed". The column is optional: old cache rows and non-Netatmo setups stay NaN. Existing climate-cache readers are unaffected (full suite green). No forecast change; this starts collecting data for the planned valve-closed τ estimator.
- `scripts/check_regime_stability.py` — post-deploy check for #110 comparing pre/post share of >2 kWh forecast jumps from `regime_log.jsonl` and daily MAE from `pred_history.json`.

### Fixed
- `apps/energy_forecast/energy_forecast.py` — The SHAP narrative now gives per-sub-sensor features a readable name instead of the raw column name. For example, `sub_em_kermi_bridge_kermi_electricity_heating_lag_168h` reads "last week's kermi electricity heating consumption". It covers the four sub-sensor features (`lag_24h`, `lag_168h`, `active_24h`, `runs_7d`) for every configured sub-sensor, with no config change. `shap_top_features` and the SHAP importance dashboard still show the raw column names.
- `energy_forecast.py` — `energy_forecast/set_dhw_schedule` accepts a `clear` list (e.g. `clear: [legionella]`) that cancels the named DHW overrides. AppDaemon strips `None` values from service calls, so the old `dhw_schedule: {kind: None}` cancel never arrived and stale commits stayed in the forecast; a list of strings survives. The legacy `None` form still works. Unknown kinds are ignored with one warning.
- `apps/energy_forecast/energy_forecast.py`, `model.py` — `get_scenario` no longer implies a DHW delta it never delivered: a `dhw_schedule` argument is accepted but ignored (logged at DEBUG), and `delta_kwh` covers appliance bookings only. Callers, including `ha-energy-manager`, must add their own DHW cycle energy.
- `apps/energy_forecast/accuracy.py`, `apps/energy_forecast/energy_forecast.py` — `sensor.energy_forecast_daily_bias_7d` / `_30d` (and their `bias_pct`, `daily_abs_error` and `n_days` attributes) only changed between 22:00 and 03:00 and stayed the same for the rest of the day. The rolling hourly window cut the oldest calendar day short (it dropped out at 03:00, once it had fewer than 22 hours) and counted today as soon as it reached 22 hours (22:00), so `n_days` switched between 6 and 7 and incomplete days were averaged in. Daily metrics now use complete local calendar days ending at midnight: the last 7 for the 7d sensor, the last 29 for the 30d sensor (hourly pruning to 30 days cuts the 30th day short), and today is never counted. The sensors now change once a day just after midnight, and `n_days` stays steady. Expect a one-off jump in the 7d value after deploy (on today's live data, 2.47 → 1.68 kWh/day). Block MAE and hourly MAE sensors are unchanged. No config change required.
- `apps/energy_forecast/physics.py`, `model.py` — **forecast-changing (takes effect at the next retrain)**: training now replays only the DHW overrides (legionella / comfort boost) that the tank data shows actually ran (ROADMAP #124). Before this change, every committed override was replayed as if it had happened. That included same-day re-commits, overrides the heat pump never executed, and targets the tank never reached, so the training target carried phantom DHW energy. For each (kind, date), only the last commit is kept. It is dropped when the tank rose by less than 2 °C from the hour before the slot to the peak over the next 3 h. When the tank peaked 2 °C or more below the committed target, the target is capped at that peak. An override is kept unchanged when the tank data around its slot is missing (fewer than 4 readings, or none for the hour before). Cancelled overrides stay excluded, as before. Each retrain logs one INFO line with the counts. The stored `override_history` and the serving-side override handling are unchanged. On the live history up to 2026-11-11, 34 of 48 commits are replayed (6 duplicates and 8 not-run overrides dropped, 8 targets capped). No config change required.
- `apps/energy_forecast/energy_forecast.py` — the retrain-age gates now measure the model's true age. The model's `last_trained` stamp is the container's local time, but it was read as UTC and shifted a second time, so the age came out 1 h short in winter and 2 h short in summer (live log: "last retrain was -0.9h ago" for a model trained minutes earlier). The startup-retrain skip (< 6 h) and the 24 h adaptive-retrain cooldown therefore ran 1–2 h late; they were never early. A naive stamp is now read as system-local time (a UTC Docker container still converts correctly) and a tz-aware stamp is converted once. Nothing stored changes, so no migration. Behaviour change in retrain timing only (ROADMAP #116).
- `apps/energy_forecast/model.py`, `apps/energy_forecast/energy_forecast.py` — **BEHAVIOUR** (ROADMAP #113, Phase 2 `use_physics_residual` stays off, so the published forecast and intervals are unchanged; capture replay of the live captures: 116 PASS, 1 retrain check SKIP (no seed), max difference 0.0 kWh/h. Only the diagnostic `physics_base_today` and `ml_adjustment_today` hourly values change at deploy, because of the current tank seed and the floor below). Fixes three failures that would have occurred once Phase 2 is enabled, on the live forecast frame (≈170 rows: 3 days of past rows plus the 48 predicted hours): (1) the physics baseline is now aligned on the 48 predicted hours instead of on the whole weather frame, so the Phase 2 point forecast is no longer silently replaced by the bare residual after a shape-mismatch error; (2) `predict_intervals()` now adds the same baseline in Phase 2 (bands are gross kWh) and returns nothing, with a warning, when the baseline is unavailable, instead of publishing residual-scale bands; (3) the serving physics simulation now starts at the first predicted hour instead of ~3 days in the past, so the `physics_kwh` feature is seeded with the current DHW tank state (this is the only change for a Phase 1 model: the `physics_kwh` feature value on a frame with a past tail; it has no weight in the live model). A frame with no rows at or after the first predicted hour skips physics with a warning and still returns the ML forecast. The diagnostic physics sensors get the same cut, and `physics_base_today` is floored at 0 when a pending DHW override delta exceeds the baseline (it could show a negative value before); `ml_adjustment` still sums with it to the forecast. Phase 2 intervals are still not conformally calibrated.
- `apps/energy_forecast/energy_forecast.py` — **BEHAVIOUR** (ROADMAP #117): with `baseline_mode: true`, the actuals stored for scoring now exclude the energy of the `baseline_mode` sub-meters, which is the same definition the model trains on. Before, they were stored ahead of that subtraction, so MAE, bias and the anomaly score compared a forecast without appliance energy against actuals with it (about 0.8 kWh/day on this install). `mae_7d`, `mae_30d`, the relative MAE sensors and the anomaly sensor now score against appliance-free actuals, and their readings step once at the first update after deploy. The 30 days already stored are converted once, at the first update where every sub-meter history is loaded; if one is missing or empty the conversion waits and retries each cycle, scoring stays on the old basis meanwhile, and a WARNING names the missing sub-meters once. `pred_history.json` gains a top-level `actuals_basis` key (`target` or `gross`) recording this. Older versions ignore the key, and a file without it is treated as `gross` and converted once. After a rollback to an older version, delete `pred_history.json` or set `"actuals_basis"` by hand before re-deploying, or the stored days are converted a second time. With `baseline_mode: false` or no `sub_energy_sensors`, stored values and the published forecast are unchanged. No config change required.
- `apps/energy_forecast/capture.py`, `apps/energy_forecast/energy_forecast.py`, `backtest/capture_replay.py` — round-trip criterion 2 (retrain replay) reported a false FAIL on the first live retrain capture: the replay started `train()` from an empty model dir while the live run had prior model state on disk, so the replay produced 152 trees against live's 174 and the next-day total diverged by 0.79 % against the 0.1 % limit. Training is deterministic; seeded with the live pre-train state, the replay matched exactly (0.0000 %). With `capture_inputs: true`, each retrain capture now also snapshots the model dir (regular files, not `archive/`) into `<id>.pre/` before `train()` runs. `python -m backtest.capture_replay` seeds the replay from that `.pre/`; captures made before this fix fall back to the previous retrain's `.ref/`; a capture with neither available is reported as SKIP ("no seed") instead of FAIL, and the summary counts skipped checks. The tool still always exits 0. Storage cost is about +2.3 MB per retrain capture; `.pre/` counts toward the 1 GB cap and is pruned with its capture. No change to training, prediction, or any published value. Takes effect at the next deploy; the existing 2026-11-09 live capture has no seed and will show as SKIP.
- `apps/energy_forecast/energy_forecast.py` — `set_dhw_schedule` no longer resets `_cached_forecast_df` after committing a DHW schedule override. The reset caused `get_scenario` to return no result for the interval between a commit and the next scheduled `:01` publish cycle (up to ~59 minutes), so callers that awaited a response timed out or treated the absent result as failure. Live incident 2026-11-07: a comfort-boost commit at 05:04 made ha-energy-manager's 06:00 legionella check fail open and book hour 12 without a coverage score. The frame holds raw weather inputs that the `:01` cycle unconditionally overwrites, and the committed override is applied at prediction time rather than stored in the frame, so skipping the reset does not affect the next published forecast. Behaviour change: callers that query `get_scenario` in the window between a `set_dhw_schedule` commit and the next publish now receive scores based on the new schedule rather than timing out; a legionella candidate can therefore score below minimum and move on or defer instead of always failing open.
- `apps/energy_forecast/energy_forecast.py` — the post-model DHW override correction no longer simulates over `forecast_df`'s past tail (`past_days=3`). It previously started from a tank reading up to 3 days old and let a finished override, which `committed_override` keeps, shift future hours by about ±1 kWh, floored at 0 (isolated spikes and exact 0.0 forecasts). Introduced in v0.12.0-alpha-13. The correction now covers only hours from the first predicted hour on and applies only to overrides still ahead; a finished override's modelled tail is deliberately dropped. Estimated effect on 2026-10-22..11-03 (simulated, lead 25 h): hourly MAE 0.500 → 0.463, 3 h blocks 0.888 → 0.822. Daily error is not expected to improve (simulated 2.46 → 2.77).
- `apps/energy_forecast/energy_forecast.py`, `tests/test_energy_forecast.py` — `blocks_today_low` / `blocks_today_high` (today's P10/P90 3h blocks) summed raw quantile predictions over the whole day, so elapsed blocks ignored what had actually been consumed while `blocks_today` (P50) and the `today_low` / `today_high` totals already blended elapsed actuals. They now reuse the block dicts from `_blend_today_totals` (actuals for hours before the current hour, quantile predictions for the rest), so all three interval series share the same semantics. Tomorrow's blocks are unchanged.
- `apps/energy_forecast/ha_data.py` — on the DST fall-back night, the four energy-cache writers (`fetch_energy_history`, `fetch_recent_energy`, `fetch_energy_history_15m`, `fetch_recent_energy_15m`) raised `AmbiguousTimeError` when computing the open-bucket cutoff, losing lag features and skipping the 15 m cache write for the ambiguous hour. `fetch_climate_history` and `fetch_recent_climate` had the same class of bug via `.dt.floor("1h")` on tz-aware HA history timestamps, crashing for any fetch window that contained the fall-back hour (2 days on the hourly run, 30 days on the weekly retrain) and leaving room-temperature data fed to the physics model stale. Energy writers now strip the timezone before flooring so the operation is unambiguous; climate writers drop the redundant floor — `_hourly_climate`'s `resample("1h")` is DST-safe and already performs the bucketing.
- `tests/test_ha_data.py` — test helpers with the same tz-aware floor pattern are updated so the suite no longer fails when run during the ~3 h window around a DST fall-back.
- `apps/energy_forecast/const.py`, `apps/energy_forecast/energy_forecast.py`, `apps/energy_forecast/ha_data.py` — hourly forecast publishing crashed with "cannot reindex on an axis with duplicate labels" from 2026-10-22 13:01, once the forecast horizon reached the DST fall-back night (Oct 25): the SRG-SSR forecast arrives in UTC, and stripping the timezone maps both 02:00 CEST and 02:00 CET onto the same naive 02:00 label. New `const.drop_dst_duplicates` keeps the first (summer-time) row; applied to the forecast frame right after the tz strip in `_update_sensors`, and to the away-mode (`fetch_boolean_entity_history`) and presence (`fetch_presence_history`) hourly histories, and to the fresh frame in `fetch_sub_sensor_history` / `fetch_recent_sub_sensor` (whose program-label merge would otherwise raise for appliances with a `program_sensor`), which had the same collapse and no deduplication. Known trade-off: the fall-back day has 24 naive hourly rows instead of 25, so its daily forecast total under-counts about one hour.
- `apps/energy_forecast/energy_forecast.py` — "Sensor update failed" errors now log the full traceback (`exc_info=True`) so the raise site is visible in AppDaemon logs.
- `apps/energy_forecast/weather.py`, `model.py` — when the Open-Meteo forecast request failed (timeout, 5xx), `fetch_open_meteo()` returned a columns-only frame with `object` dtype. The all-NaN `temp_c` then made `np.exp()` in the defrost-risk feature raise, failing the whole sensor update. The fallback now returns float64/datetime64 columns, `_engineer_features()` coerces weather columns with `pd.to_numeric(errors="coerce")` so the existing median/NaN imputation applies, and the failure is logged as a warning instead of degrading silently. (Ported from GitHub PR #25 by @housemaister.)
- `apps/energy_forecast/model.py`, `tests/test_setpoint_projection.py` — `sensor.energy_forecast_thermal_pressure_net` could report a stale, non-zero deficit when heating was genuinely off (e.g. summer mode), because indoor-temperature projection used the seasonal hysteresis-projected setpoint instead of the live thermostat setpoint for the current hour — a manual override (thermostats set to 7°C) was masked by the model's own "should be on" projection, producing a spurious ~7.2 reading. Fixed by blending the live setpoint (near-term, full trust) with the hysteresis-projected setpoint (far-term forecast) in `_project_indoor_temps()`/`_engineer_features()`. The multi-hour-ahead forecast horizon (beyond the blend window) still transitions to the seasonal hysteresis projection as before — only the current-hour published sensor and the near-term blend window are affected by this fix.
- `apps/energy_forecast/energy_forecast.py` — `heating_active` was projected ON for every forecast hour below `heating_temp_on` using per-hour outdoor temperatures, ignoring the real heating switch. On cold autumn nights with heating still off, the model predicted winter heat-pump load — the root cause of the live MAE rise from mid-September 2026 (mean bias ≈ +0.3 kWh/h below 12 °C). The projection now makes a single daily decision from the forecast daily mean temperature and holds that state for the full calendar day.
- `apps/energy_forecast/energy_forecast.py` — installations with `heating_system_active_entity` but no `climate_entities` never entered the heating-active projection path, so the model predicted with `heating_active=1` while training used the real switch. The projection no longer requires climate entities to be configured.
- `apps/energy_forecast/ha_data.py` — the still-open hourly or 15-min bucket (at most ~1 min of accumulated kWh when the update runs at HH:01) was stripped from the return value of all four energy-cache writers but written to `energy_history.csv` / `energy_history_15m.csv` before the strip. Because the hourly append-only path skips timestamps already present in the CSV, the partial value persisted indefinitely — only the weekly 30-day compaction could overwrite it. Until compaction ran, the partial row was read back as `lag_72h`, `lag_168h`, and `lag_336h` at prediction time, producing train/serve skew for all users. When the compaction also failed (e.g. due to the API timeout fixed below), the model retrained on a near-zero pattern and forecasts collapsed toward 0. All four writers (`fetch_energy_history`, `fetch_recent_energy`, `fetch_energy_history_15m`, `fetch_recent_energy_15m`) now strip the open bucket before the write rather than after, so the partial row never enters the CSV. Existing poisoned rows up to 30 days old are corrected on the next successful weekly resync. Reported in GitHub issue #24 by @Yersi88.
- `apps/energy_forecast/ha_data.py` — the weekly 30-day history resync exceeded AppDaemon's hard 10 s HA API timeout for high-frequency meters (~10 s update interval, ~120k+ recorder states over 30 days); AppDaemon returned `None` and `_fetch_history` silently treated it as an empty window, leaving the cache unchanged and allowing partial-bucket rows (see above) to go uncorrected. `_fetch_history` now fetches windows longer than 2 days (`_HISTORY_CHUNK_DAYS`) as contiguous 2-day chunks — the window size already proven safe by the hourly `fetch_recent_*` path. Chunked fetching is all-or-nothing: a failed chunk returns an empty DataFrame rather than forward-filling a gap into 0-kWh rows that would overwrite good cached data. Boundary states between chunks are deduplicated. A new `_history_states()` helper parses AppDaemon's response more defensively, covering dict, flat-list, and nested-list formats and guarding against AppDaemon versions that may ignore the entity filter when `end_time` is set. `_fetch_history` logs a WARNING when `get_history` returns a `None`/unusable response; `fetch_energy_history` and `fetch_energy_history_15m` also WARN when the full 30-day resync returns no usable data. GitHub issue #24. Chunk bounds are passed as naive local datetimes (AppDaemon 4.2–4.4 pytz-localize them and reject tz-aware values), with 1 day of slack on the final window so an AppDaemon/HA timezone mismatch can't cut off the latest hours.
- `README.md` — Requirements now note that high-frequency meters are supported via the chunked resync, and what the new `30-day history resync ... returned no data` warning means. Test badge updated to 1146. GitHub #24.
- `apps/energy_forecast/weather.py` — `fetch_historical_weather()` (Open-Meteo Archive API, used during backfill/retrain) now retries up to 3 times with exponential backoff (2/4/8 s) on HTTP 5xx, HTTP 429, and connection/timeout errors before falling back to the existing median-imputation path. Previously a single transient 503 degraded a whole retrain's weather features. Other 4xx responses and JSON-parsing failures still fail immediately, unchanged. Worst case on a hung connection is ~134 s (4 × 30 s timeout + 14 s backoff) before the fallback. ROADMAP #97, GitHub Issue #21.
- `apps/energy_forecast/model.py` — Forecast over-predicted heating-season consumption by ~6 kWh/day since heating onset (2026-10-08). The 48 h indoor-temperature projection (`_project_indoor_temps`) let rooms cool toward outdoor temperature while heating was on, and compared every room to one shared mean setpoint, which inflated projected thermal pressure ~6× beyond anything seen in training (4.6 °C projected vs 0.02 °C real at 24–35 h lead). Rooms now hold their own thermostat setpoint (and their current deficit) while heating is on; heating-off hours still free-float. Replay of the live model over 2026-10-08..14: MAE at 24–47 h lead 0.485 → 0.255 kWh/h, bias +6.9 → −2.2 kWh/day. The same projection feeds physics (`physics_kwh`, DHW-override tank ambient), so those follow. Behaviour change for installs without `heating_system_active_entity`: rooms are now treated as thermostat-held at their own setpoint for the whole window (previously free-floated), closer to how training data looks. No retrain needed (training rows already use measured deficits). Known limitation: when heating only switches on later in the window the room snaps to the shared setpoint, so warm-up demand at the first cold day of a season isn't shown as pressure.
- `apps/energy_forecast/model.py`, `apps/energy_forecast/const.py` — the 48 h indoor-temperature projection held a room's hour-0 deficit (setpoint minus current temperature) flat across the full horizon. A transient morning setpoint step-up — typically the 04–05 h wake-up ramp — therefore drove thermal pressure features near their training maximum for one hourly run and swung the next-day total by several kWh between consecutive hourly runs (live-model replay: the largest jump fell from 13.0 to 6.9 kWh with this fix; the remainder comes from `heating_buffer_temp`, a separate issue). The deficit now decays from its hour-0 value toward the room's steady-state deficit (median deficit at the same setpoint over the last 24 h, falling back to 0 when fewer than 3 same-setpoint rows exist) with a 2 h time constant fitted from 64 real setpoint step-ups in the live climate caches. A trailing entity-unavailable (NaN) climate row no longer makes the room's whole projection NaN — unavailable rows are skipped when picking the latest observation, and a room with no valid row still yields an all-NaN frame to preserve thermal pressure's area weighting. The same NaN-row rule now applies to the live setpoint used for the heating-on/off projection (`energy_forecast.py` `_build_heating_active_projection`), where one unavailable room made `setpoint_on`/`setpoint_off` NaN. Hour 0 (the published thermal-pressure sensor) is unchanged; no retrain needed.
- `apps/energy_forecast/ha_data.py`, `apps/energy_forecast/const.py` — cumulative sub-sensor counter resets zeroed the whole reset hour — battery charge/discharge (SolarEdge b1 meters reset twice daily, so actuals read ~0 kWh at 06:00/20:00) and per-cycle appliance counters (first-hour energy of a new cycle was lost). Transient counter glitches are ignored. Sub-sensor history re-derived from HA (last ~10–30 days) will differ slightly from older cached rows.

### Changed
- `apps/energy_forecast/model.py`, `physics.py`, `energy_forecast.py`, `const.py` — the physics heating model is removed (it carried no measurable forecast value). Gone: the `physics_kwh` feature (new retrains train 87 feature columns instead of 88), the Phase 2 residual path, and the `UA_eff` / solar-gain heating calibration. Models saved before this change still load and predict exactly as before (a legacy `physics_kwh` column is filled with 0 at DEBUG level, no warning), and an existing `physics_calibration.json` containing `UA_eff` / `solar_gain_area` still loads (the keys are ignored). Kept unchanged: the DHW override correction, `set_dhw_schedule`, `recalibrate_physics` and open-window detection.
- `apps/energy_forecast/energy_forecast.py` — `sensor.energy_forecast_physics_base_today` and `sensor.energy_forecast_ml_adjustment_today` are no longer published; their retained MQTT discovery configs are cleared once at startup, so the entities disappear from HA. The `model_phase` attribute is removed from the `today` sensor, and `cop_sensor` is no longer fetched. The config keys `use_physics_residual`, `cop_sensor`, `internal_gains_fraction` and `heating_curve_sensor` are now ignored; an `apps.yaml` that still lists them keeps working, and you can delete them.
- **Behaviour change (accepted):** `ha-energy-manager`'s legionella boost hand-off gates on its v2 coverage figure. Because hef no longer publishes `model_phase`, v2 now always adds the cycle energy (1.5 + 3.5 kWh), so the hand-off becomes stricter. A replay of the three past hand-offs: 10-15 5.54 → 1.39 (still passes), 10-31 3.34 → 0.72 (still passes), 11-09 0.94 → 0.20 (would now be below the minimum). Watch the first hand-offs after deploy.
- `apps/energy_forecast/model.py` — regime feature now uses out-of-fold soft labels with blocked folds (ROADMAP #110): training builds `regime_kwh` from class probabilities of a RandomForest that never saw the scored day (contiguous KFold(5)), the same kind of quantity prediction uses, instead of the true clusterer labels. The day-ahead forecast no longer flips when the weather source changes (sunshine sensitivity of tomorrow's total 3.1 → 0.5 kWh in the backtest, primary-fold MAE 1.92 → 1.51 kWh/day). Takes effect at the next retrain (startup retrain or `RELOAD_ENERGY_MODEL`); models trained before keep the old hard-label path until then. Not configurable; the out-of-fold accuracy is logged at INFO. Rollback note: reverting requires a code revert, since each retrain trains with the new default.
- `README.md` — docs refresh: install file trees now list every required module (`heating_season.py`, `physics.py`, `clustering.py`, `requirements.txt`) so hand-copied installs no longer fail on import; history requirement clarified (≥ 48 h history, ≥ 100 clean rows to train); documented `physics.heating_sub_meter_sensor`, `physics.c_building_wh_k` and the UA_eff calibration tiers; removed the outdated `get_scenario` heating-input limitation; documented the daily update check; badges now reflect `main` (v0.11.18, 864 tests).
- `apps/energy_forecast/model.py`, `const.py` — the heating buffer feature (`heating_buffer_temp`) is now trained and predicted as a causal trailing 24 h mean instead of a heat-pump-cycle snapshot. Before, training used the same-hour reading and prediction broadcast the single latest reading (28-36 C) flat over the 48 h horizon; the model responds as a step between 34 and 35 C, so tomorrow's forecast could swing by up to ~5-6 kWh between hourly refreshes. Training now uses the mean of strictly-past readings in the window; prediction uses the mean of readings in [current hour - 24 h, current hour), held flat over the horizon, and falls back to the training-median fill if the window has no valid reading. New constant `HEATING_BUFFER_SMOOTH_H = 24` in `const.py` (0 = off, restores the old behaviour); new helpers `smooth_heating_buffer` and `heating_buffer_level` in `model.py`. No feature is added, removed or renamed. The window is persisted in `meta.pkl` as `heating_buffer_smooth_h`, so a model trained before this change keeps the raw-latest broadcast until its next retrain. Backtest (4 folds): MAE essentially unchanged (0-23 h 0.2029 -> 0.2009, 24-47 h 0.2115 -> 0.2090). Refit replay: mean change of the next-day total between hourly origins 0.90 -> 0.07 kWh, max 5.89 -> 0.71 kWh. Deployed 2026-10-20 ahead of the cold-onset C verdict (by decision; the C count restarts at the first retrain); takes effect at the first retrain after deploy. Rolling back the code while a smoothed model is on disk requires a retrain or restoring the previous model archive. Tests: `tests/test_model.py::TestHeatingBufferSmoothing`.
- `apps/energy_forecast/energy_forecast.py`, `apps/energy_forecast/heating_season.py` — `heating_temp_on` / `heating_temp_off` are now optional overrides of daily-mean thresholds (previously hourly outdoor temps, defaults 14/18 °C). They must be set together; one alone is ignored with a warning. When unset, thresholds are learned per installation at each retrain from historical data (fallback 12/16 °C until ≥60 labelled days with ≥4 season transitions exist).
- `apps/energy_forecast/model.py`, `apps/energy_forecast/energy_forecast.py` — when `physics.heating_sub_meter_sensor` is configured, the `heating_active` training feature now uses the sub-meter "heating day" label (>0.5 kWh space heating per day) rather than the raw switch state. The switch is still used for τ and physics calibration.
- `apps/energy_forecast/ha_data.py`, `apps/energy_forecast/model.py`, `apps/energy_forecast/energy_forecast.py` — with `ev_charging_sensor` configured, EV-charging days are no longer excluded from regime clustering and EV hours are no longer dropped from MAE tracking — the wallbox subtraction is exact (sensor EV hours are stored net of wallbox kWh in the actuals history). Threshold-only setups unchanged. Expect `mae_*` to shift slightly at deploy (more scored hours).

---

## [0.11.18] - 2026-10-26

### Fixed
- `apps/energy_forecast/ha_data.py` — on the DST fall-back night, the four energy-cache writers (`fetch_energy_history`, `fetch_recent_energy`, `fetch_energy_history_15m`, `fetch_recent_energy_15m`) raised `AmbiguousTimeError` when computing the open-bucket cutoff, losing lag features and skipping the 15 m cache write for the ambiguous hour. `fetch_climate_history` and `fetch_recent_climate` had the same class of bug via `.dt.floor("1h")` on tz-aware HA history timestamps, crashing for any fetch window that contained the fall-back hour (2 days on the hourly run, 30 days on the weekly retrain) and leaving the climate cache stale. Energy writers now strip the timezone before flooring so the operation is unambiguous; climate writers drop the redundant floor — the following `resample("1h")` is DST-safe and already performs the bucketing.
- `tests/test_ha_data.py` — test helpers with the same tz-aware floor pattern are updated so the suite no longer fails when run during the ~3 h window around a DST fall-back.

---

## [0.11.17] - 2026-10-22

### Fixed
- `apps/energy_forecast/const.py`, `energy_forecast.py`, `ha_data.py` — DST fall-back (last Sunday of October): converting timestamps to naive local time maps both 02:00 hours onto one `02:00` label, and later timestamp-indexed lookups failed with `cannot reindex on an axis with duplicate labels`. With SRG-SSR weather (UTC timestamps) the duplicate already appears once the forecast horizon reaches the fall-back night, about 2.5 days early, and the heating-active projection fails with a warning. From that night on, appliances with a `program_sensor` dropped out of the hourly update and of every retrain for up to 30 days. New `const.drop_dst_duplicates` keeps the first (summer-time) row; it is applied to the forecast frame after the timezone strip, to the away-mode and presence hourly histories, and to the fresh frame in both sub-sensor fetchers. Trade-off: the fall-back day has 24 hourly rows for 25 real hours, so its forecast and training total under-count about one hour.
- `apps/energy_forecast/energy_forecast.py` — "Sensor update failed" now logs the full traceback, so the failing line is visible in the AppDaemon log.

---

## [0.11.16] - 2026-10-19

### Fixed
- `apps/energy_forecast/weather.py`, `model.py` — when the Open-Meteo forecast request failed (timeout, 5xx), `fetch_open_meteo()` returned a columns-only frame with `object` dtype. The all-NaN `temp_c` then made `np.exp()` in the defrost-risk feature raise, failing the whole sensor update. The fallback now returns float64/datetime64 columns, `_engineer_features()` coerces weather columns with `pd.to_numeric(errors="coerce")` so the existing median/NaN imputation applies, and the failure is logged as a warning instead of degrading silently. (Ported from GitHub PR #25 by @housemaister.)

---

## [0.11.15] - 2026-10-06

### Fixed
- `apps/energy_forecast/ha_data.py` — the still-open hourly or 15-min bucket (at most ~1 min of accumulated kWh when the update runs at HH:01) was stripped from the return value of all four energy-cache writers but written to `energy_history.csv` / `energy_history_15m.csv` before the strip. Because the hourly append-only path skips timestamps already present in the CSV, the partial value persisted indefinitely — only the weekly 30-day compaction could overwrite it. Until compaction ran, the partial row was read back as `lag_72h`, `lag_168h`, and `lag_336h` at prediction time, producing train/serve skew for all users. When the compaction also failed (e.g. due to the API timeout fixed below), the model retrained on a near-zero pattern and forecasts collapsed toward 0. All four writers (`fetch_energy_history`, `fetch_recent_energy`, `fetch_energy_history_15m`, `fetch_recent_energy_15m`) now strip the open bucket before the write rather than after, so the partial row never enters the CSV. Existing poisoned rows up to 30 days old are corrected on the next successful weekly resync. Reported in GitHub issue #24 by @Yersi88.
- `apps/energy_forecast/ha_data.py` — the weekly 30-day history resync exceeded AppDaemon's hard 10 s HA API timeout for high-frequency meters (~10 s update interval, ~120k+ recorder states over 30 days); AppDaemon returned `None` and `_fetch_history` silently treated it as an empty window, leaving the cache unchanged and allowing partial-bucket rows (see above) to go uncorrected. `_fetch_history` now fetches windows longer than 2 days (`_HISTORY_CHUNK_DAYS`) as contiguous 2-day chunks — the window size already proven safe by the hourly `fetch_recent_*` path. Chunked fetching is all-or-nothing: a failed chunk returns an empty DataFrame rather than forward-filling a gap into 0-kWh rows that would overwrite good cached data. Boundary states between chunks are deduplicated. A new `_history_states()` helper parses AppDaemon's response more defensively, covering dict, flat-list, and nested-list formats and guarding against AppDaemon versions that may ignore the entity filter when `end_time` is set. `_fetch_history` logs a WARNING when `get_history` returns a `None`/unusable response; `fetch_energy_history` and `fetch_energy_history_15m` also WARN when the full 30-day resync returns no usable data. GitHub issue #24. Chunk bounds are passed as naive local datetimes (AppDaemon 4.2–4.4 pytz-localize them and reject tz-aware values), with 1 day of slack on the final window so an AppDaemon/HA timezone mismatch can't cut off the latest hours.
- `README.md` — Requirements now note that high-frequency meters are supported via the chunked resync, and what the new `30-day history resync ... returned no data` warning means. Test badge updated to 851. GitHub #24.
- `apps/energy_forecast/weather.py` — `fetch_historical_weather()` (Open-Meteo Archive API, used during backfill/retrain) now retries up to 3 times with exponential backoff (2/4/8 s) on HTTP 5xx, HTTP 429, and connection/timeout errors before falling back to the existing median-imputation path. Previously a single transient 503 degraded a whole retrain's weather features. Other 4xx responses and JSON-parsing failures still fail immediately, unchanged. Worst case on a hung connection is ~134 s (4 × 30 s timeout + 14 s backoff) before the fallback. ROADMAP #97, GitHub Issue #21.
- `apps/energy_forecast/model.py`, `tests/test_setpoint_projection.py` — `sensor.energy_forecast_thermal_pressure_net` could report a stale, non-zero deficit when heating was genuinely off (e.g. summer mode), because indoor-temperature projection used the seasonal hysteresis-projected setpoint instead of the live thermostat setpoint for the current hour — a manual override (thermostats set to 7°C) was masked by the model's own "should be on" projection, producing a spurious ~7.2 reading. Fixed by blending the live setpoint (near-term, full trust) with the hysteresis-projected setpoint (far-term forecast) in `_project_indoor_temps()`/`_engineer_features()`. The multi-hour-ahead forecast horizon (beyond the blend window) still transitions to the seasonal hysteresis projection as before — only the current-hour published sensor and the near-term blend window are affected by this fix.

---

## [0.11.14] - 2026-09-21

### Added
- `README.md`, `standalone/` — added a Standalone Docker Deployment section and example files (`Dockerfile`, `docker-compose.yml`, `appdaemon.yaml.example`, `secrets.yaml.example`) for running AppDaemon outside the HA Supervisor add-on. Uses a plain `python:3.12-slim` base rather than an Alpine image, and wires credentials through AppDaemon's `!secret` mechanism against a gitignored `secrets.yaml` instead of typing them directly into `appdaemon.yaml`. Addresses discussion #6. (Ported from GitHub PR #23 by @housemaister.)

---

## [0.11.13] - 2026-09-17

### Fixed
- `apps/energy_forecast/model.py` — `_prepare_prediction_X()` was calling `_engineer_features()` without `country=self._country`, so predictions silently used CH holidays regardless of the user's configured country/canton. Training (`train()`) already passed `country` correctly, making training and prediction inconsistent. Fixed by adding the missing `country=` argument. Regression test added to `TestHolidayCountry`. (Ported from GitHub PR #22 by @GreenNothing.)

---

## [0.11.12] - 2026-08-30

### Added
- `scripts/backfill_compare_solaredge.py` — one-off analysis and apply tool (gitignored) used to
  rebuild `data/energy_history.csv`'s post-cutover tail from SolarEdge's own cumulative energy
  counters after switching away from gplugk. In `--dry-run` mode (default) it prints a side-by-side
  kWh comparison between the two meter sources; with `--apply` it overwrites the post-cutover rows
  in-place and prints a summary. Credentials via `EM_HA_TOKEN` env var; cutover boundary configurable
  at the top of the file (`CUTOVER_DATE = "2026-07-25"`). Not run automatically by `deploy.py`.

### Fixed
- `data/apps.yaml` (gitignored, deployed via Samba) — `energy_sensor` (ML training target) and
  `grid_export_sensor` (rolling export correction input) switched from `sensor.gplugk_z_ei` /
  `sensor.gplugk_z_ee` to `sensor.solaredge_i1_m1_ac_energy_imported` /
  `sensor.solaredge_i1_m1_ac_energy_exported`. gplugk has been freezing valid-but-stale (the
  "unavailable" watchdog does not catch frozen reads), most recently a live ~4 h+ data gap this
  session. A full-window comparison (`scripts/backfill_compare_solaredge.py`) found the two meters
  agree within ~1 %/~10 % (import/export) from 2026-07-25 onward. The first ~9 days
  post-commissioning (2026-07-16 → 07-25) showed 400–600 % disagreement, root-caused to a
  documented phase-C sign-flip and a lifetime-counter-reset event on gplugk around commissioning.
  The cutover splits `energy_history.csv` at 2026-07-25: pre-cutover rows are kept gplugk-sourced
  (the SolarEdge commissioning window is unreliable); the 2026-07-25-onward tail was rebuilt from
  SolarEdge and re-uploaded to the live instance. `grid_export_sensor` is a lower-stakes correction
  input (rolling ~30-day fetch, not a persisted backfill) — its switch is architecturally
  independent of the training-target switch.

- `ha_appdaemon_config.yaml`, `README.md` — Updated add-on Configuration for AppDaemon add-on **v0.19.0** (Alpine → Debian base image). On v0.19.0 the old config causes a fatal install error that prevents the add-on from starting: `system_packages` listed Alpine apk names (`build-base`, `g++`, `gfortran`, `openblas-dev`, `python3-dev`) that do not exist on Debian apt, and `init_commands` shelled out to `pip install` with the alpine-wheels mirror — `pip` is no longer on `PATH` in v0.19.0's uv-managed runtime. On Debian/glibc, PyPI's standard manylinux wheels install pandas, numpy, scikit-learn, and LightGBM without a compiler or third-party wheel index: all four move to `python_packages`. `system_packages` is reduced to `libgomp1` (Debian's OpenMP runtime, required by scikit-learn at import). `init_commands: []` is set explicitly — the add-on schema rejects the block if the key is missing entirely, even unused. armv7 fallback block (no prebuilt LightGBM wheel on PyPI) updated in parallel: drop `lightgbm` from `python_packages`, no build toolchain needed. README timing note updated: prebuilt wheels install well under a minute on v0.19.0, replacing the previous first-start 5–10 minute LightGBM source compile. A compatibility callout with a link to the pre-v0.19.0 instructions is added for users still on v0.18.x.
- `apps/energy_forecast/requirements.txt` — Removed the dead `--extra-index-url https://alpine-wheels.github.io/index` line (Alpine/musl-specific, not applicable on Debian), dropped the `scikit-learn<=1.6.0` cap (was an Alpine wheel-mirror constraint, not a code requirement), and aligned the `lightgbm` pin to `>=4.7.0,<5.0` (was `>=4.0.0`). File header updated to clarify that the add-on does not read `requirements.txt` — declare packages via `python_packages` in the add-on Configuration tab.
- `apps/energy_forecast/energy_forecast.py` — MQTT Discovery registrations for forecast, block, MAE, scenario, and physics sensors carried `device_class: energy` paired with `state_class: measurement`, which Home Assistant rejects at startup with a warning ("state class 'measurement' is impossible considering device class ('energy')") for every affected entity. Fixed by removing `device_class` from all sensors that publish forecasts or error metrics rather than meter readings: next_1h / next_3h / today / tomorrow totals, all eight 3 h block sensors for each day, the 32 lazily-registered P10/P90 interval sensors, `model_mae` / `mae_7d` / `mae_30d`, all scenario sensors, and — when `physics:` is configured — `physics_base_today` and `ml_adjustment_today`. The two EV actual sensors (`ev_today` / `ev_yesterday`) are genuine accumulators (detected charging kWh that reset at midnight), so they keep `device_class: energy` and move to `state_class: total` instead of losing the device class. Fixes #19.
- `apps/energy_forecast/energy_forecast.py` — `_build_shap_narrative()` fell back to showing raw internal column names in the dashboard's "Why today?" text card whenever a top-ranked SHAP feature was missing from `_SHAP_FEATURE_LABELS`. Five unlabelled features now have human-readable labels: `hp_heating_degree`, `temp_in_neutral_zone`, and `heating_active` (static feature columns present in all configurations); `physics_kwh` and `heating_buffer_temp` (appended to the feature set only when a physics model / `heating_buffer_temp_sensor` is configured). Three stale entries were also corrected: `lag_24h`, `lag_168h`, and `lag_336h` were not real model feature columns — the dictionary now maps their `_tgated` equivalents (`lag_24h_tgated`, `lag_168h_tgated`, `lag_336h_tgated`) instead. A regression test guards against this silently drifting again. (#90)
- `apps/energy_forecast/ha_data.py` — a persistent problem with `excluded_ranges.csv` (unreadable file, missing columns, a malformed row, a date in a DST spring-forward gap) or an escalation condition in `filter_excluded_ranges()` (range spans >14 days, or drops >10 % of rows) logged the same WARNING every hour because both functions are called from the hourly `_update_sensors()` cycle. A new `_warn_once()` helper accepts an optional dedup `warned` set: it logs at WARNING the first time a given condition key is seen and demotes to INFO on repeats. All seven warning sites across `load_excluded_ranges()` and `filter_excluded_ranges()` route through it when a set is supplied; omitting `warned` (default `None`) preserves the original always-warn behaviour for any caller that doesn't pass it. ROADMAP #95.
- `apps/energy_forecast/energy_forecast.py` — wires the dedup set from the above fix into both call sites: `_retrain()` and `_update_sensors()` now pass a shared `self._excluded_range_warned` instance attribute (initialised in `initialize()`) to both `load_excluded_ranges()` and `filter_excluded_ranges()`. Each distinct condition key warns once per AppDaemon process lifetime — a new or changed exclusion range still warns immediately because it is a new key. The set resets on AppDaemon restart, so a condition that persists across a restart re-warns once on the next startup. ROADMAP #95.
- `apps/energy_forecast/ha_data.py` — follow-up correction to ROADMAP #95: `filter_excluded_ranges()` still logged a per-range INFO line on every hourly `_update_sensors()` call even when that range matched zero rows — the steady-state for any `excluded_ranges.csv` entry whose `end` timestamp has passed the current rolling data window (e.g. a hardware-fault exclusion left in place after the fault period ended). This was the actual source of the ongoing log noise reported after alpha-11; the #95 `_warn_once()` severity-demotion fix only gated WARNING escalation, not whether anything was logged at all. The per-range logging block is now wrapped in `if n_dropped:`, matching the pattern already used for the aggregate summary line. A range with no overlap in the current data window now logs nothing. ROADMAP #95.
- `apps/energy_forecast/physics.py` — two pre-existing bugs in `_dhw_kwh_series()` found and
  fixed during the Phase A implementation (both affect every install, override use or not).
  **(1)** The reheat trigger used `t_tank < t_lower` (strict less-than), but the passive-decay
  branch clips the tank to exactly `t_lower` on any crossing. Once the tank reached the floor,
  the strict `<` check could never be true again — reheat was permanently disabled for the rest
  of any forecast window. Fixed to `t_tank <= t_lower`. **(2)** The normal (non-override)
  reheat cycle clipped the target temperature to `T_legionella` (60 °C) instead of the correct
  `T_dhw_upper` (55 °C) ceiling; the legionella/comfort_boost override branch is a separate
  code path and is unaffected. Because `_dhw_kwh_series()` charges one full hour of
  `dhw_power_w` per cycle regardless of ΔT actually reached, a lower ceiling means more cycles
  at the same per-cycle energy cost — the direction of the change may be counterintuitive. This
  measurably changes modelled DHW electricity for every installation. The fixed-hour charge vs.
  actual ΔT mismatch is a known limitation and a candidate for a separate follow-up.
- `apps/energy_forecast/physics.py` — follow-up to the T_dhw_upper ceiling fix (b68b25d): the
  normal (non-override) reheat branch in `_dhw_kwh_series()` billed a full rated-power hour of
  electricity on every cycle, even when the tank reached the upper-setpoint ceiling partway
  through the hour (clipped short). With the ceiling corrected to 55 °C, cycles became more
  frequent while per-cycle cost stayed constant, inflating modelled DHW electricity by +29 % in a
  14-day test scenario (50.26 → 64.62 kWh/14d — the wrong direction for a tighter ceiling).
  Electricity per cycle is now prorated to the temperature rise actually achieved that hour rather
  than the full nominal hour. Re-measured after the fix: ~−7 % (46.40 vs 49.72 kWh/14d),
  confirming the correction.
- `apps/energy_forecast/energy_forecast.py` — `sensor.energy_forecast_ml_adjustment_today`
  was misattributing the new override correction to "ML Adjustment" instead of "Physics Base".
  `_publish_physics_sensors()` computed the physics baseline via an override-blind
  `predict_series()` call while `predicted_kwh` already carried the per-hour override delta,
  so the full correction appeared in `predicted_kwh − physics_vals` as if the ML model had
  produced it. Fixed by threading the same `override_delta` into `_publish_physics_sensors()`,
  which now folds it into the physics baseline before computing the ML adjustment. Also:
  `predict_scenario()`'s (`energy_forecast/get_scenario` service) natural-baseline construction
  was relying on a silent committed-override fallback inside `predict_series()` that this plan
  intentionally removed; fixed by making that call site pass the committed override explicitly,
  preserving its pre-existing behaviour.
- `apps/energy_forecast/model.py` — the pre-migration training-row cutoff derived from
  `override_history` entries' `committed_at` timestamps (UTC-aware ISO strings) was being
  compared against naive-local training timestamps after a bare `tz_localize(None)` that
  stripped the UTC label without converting to local time first, silently misclassifying every
  training row within the local UTC offset of the true cutoff as post-migration (fully weighted)
  when it should have been down-weighted. Fixed to `tz_convert(timezone).tz_localize(None)`.
- `apps/energy_forecast/energy_forecast.py` — `_retrain()` called `split_ev_charging_from_sensor()`
  directly when `ev_charging_sensor` was configured. That function fills rows predating the sensor's
  first record with 0 kWh, so real EV sessions from before the wallbox was installed were silently
  treated as normal household load and included in training rather than excluded. Fixed by switching
  to `split_ev_charging_hybrid()`: sensor readings are used inside the wallbox sensor's history
  window; threshold detection covers the earlier period.
- `apps/energy_forecast/energy_forecast.py` — `_retrain()` applied ±1h adjacent-hour padding
  (to absorb charger ramp-up/down noise around threshold-detected EV hours) to every EV hour,
  including hours with exact wallbox sensor readings. Sensor-detected hours need no padding and
  discarding them is wasteful; for long solar-surplus charging sessions spanning most of the day,
  the extra drops pushed days below regime clustering's 18 h/day completeness floor, silently
  removing them from cluster training entirely rather than counting them as EV-excluded (6 of 8
  post-wallbox EV days were affected). The padding is now restricted to threshold-detected hours
  only (hours outside the sensor's coverage window).
- `apps/energy_forecast/model.py` — `predict_scenario()` had no `heating_buffer_temp_recent` parameter, so every `energy_forecast/get_scenario` service call (legionella DHW candidate scoring, appliance what-if queries from `ha-energy-manager`) silently predicted with a phantom `heating_buffer_temp=0.0` instead of the real live sensor value whenever `heating_buffer_temp` appeared in the model's feature set. Added the parameter (matching the identical one already on `predict()`) and forwarded it to both internal `predict()` calls — the natural-baseline and the scenario-baseline.
- `apps/energy_forecast/energy_forecast.py` — `_get_scenario_cb` (the `energy_forecast/get_scenario` service handler) now passes the cached `_physics_heating_buffer_df` attribute as `heating_buffer_temp_recent` to `predict_scenario()`, completing the fix above: the live heating-buffer temperature is used for all scenario comparisons instead of zero.

---

## [0.12.0-alpha-8] — 2026-07-19

### Added
- `scripts/check_ha_status.py` — new diagnostic script (gitignored; a smaller, hef-specific variant of `ha-energy-manager`'s counterpart): queries HA's `/api/states` endpoint and writes a timestamped snapshot to `logs/ha_status.md`. Covers the shared AppDaemon add-on's running state, this app's `model_phase` attribute (read from `sensor.energy_forecast_today`), and the `energy_forecast_setup_status` self-reported health sensor. The same add-on `/info` 401 limitation applies — add-on state shows `unknown (fetch failed: ...)` with the current `EM_HA_TOKEN` until Supervisor credentials are configured.
- `tests/test_check_ha_status.py` — pure-function tests for `check_ha_status.py`'s filter, classify, and render helpers; no network I/O.
- `apps/energy_forecast/ha_data.py` — `load_excluded_ranges(path, timezone, logger)` parses a hand-edited `excluded_ranges.csv` (columns `start`, `end` required; `reason` optional) into a list of `(start, end, reason)` timestamp tuples, letting an operator exclude known-bad hardware-fault windows from both training and live prediction without a code deploy. Dates must match `YYYY-MM-DD` or `YYYY-MM-DD HH:MM` exactly (no lenient parsing, no timezone offsets); a bare-date `end` expands to end-of-day. Flags (but still loads) start/end values that fall in a DST spring-forward gap. Never raises — degrades to `[]` on any file/row problem. `filter_excluded_ranges(df, ranges, logger)` drops matching rows from any timestamp-indexed DataFrame, with per-range and total-unique-dropped row-count logging that escalates from INFO to WARNING when a single range drops >10% of rows or spans >14 days (typo tripwire). Also never raises — degrades to returning the input unfiltered on any unexpected failure.
- `apps/energy_forecast/energy_forecast.py` — both `_retrain()` (training path) and `_update_sensors()` (live prediction path, applied to `recent_actuals`) now load and apply `excluded_ranges.csv` before the data reaches the model. `_retrain()` re-checks `MIN_HISTORY_HOURS` after filtering — an exclusion can push history below the minimum even if the pre-filter count passed — and logs a WARNING if the post-filter training data's recency anchor is more than 24 h behind `now()`.

### Changed
- `README.md` — Phase 2 (`use_physics_residual: true`) is now marked **experimental and not
  recommended for active use** in three locations: the Stage 5 feature-list bullet, the
  `physics.use_physics_residual` config-table row, and a new blockquote callout in the Physics-ML
  Hybrid prose section. All three make explicit that Phase 2 is the same codebase as Phase 1
  behind a single config flag with no field validation yet — treat it as observation-only until the
  post-activation 30-day prediction-interval coverage check (see ROADMAP.md) has passed.
- `apps/energy_forecast/energy_forecast.py` — `_effective_use_physics_residual()` now logs an
  AppDaemon WARNING on every retrain while Phase 2 is **active** (cold-start gate cleared and
  `use_physics_residual: true`), complementing the existing WARNING that fires while the gate is
  still blocking activation. The message identifies the code path as experimental and unvalidated,
  serving as a standing reminder until the post-activation interval-coverage check passes.

### Fixed
- `apps/energy_forecast/const.py` — `resolve_timezone()` now coerces `ha_timezone` to `str`
  before comparing or returning it. AppDaemon's `get_timezone()` is type-hinted as `-> str`,
  but the installed runtime validates `AppDaemonConfig.time_zone` through `pytz.timezone(...)`
  and returns a `pytz.tzinfo` object instead of a plain string when no explicit `timezone:`
  override is set in `apps.yaml`. That object flowed straight into `urllib.parse.quote()` in
  `weather.py`, crashing every `_retrain()` call with
  `TypeError: quote_from_bytes() expected bytes` and leaving the model stuck on stale data —
  reported as "forecast keeps climbing" in GitHub Discussion #15. As a side effect, a spurious
  "configured timezone doesn't match HA's" startup WARNING that fired on every launch is also
  fixed: the old `tzinfo_object != str` comparison always evaluated `True` across types, even
  when both represented the same zone.
- `apps/energy_forecast/weather.py` — `fetch_historical_weather()` and `fetch_open_meteo()` now
  coerce their `timezone` argument to `str` before passing it to `urllib.parse.quote()`.
  Defense-in-depth for the same Discussion #15 crash: both functions are public and independently
  callable, so they should not rely on callers having gone through `resolve_timezone()` first.
- `apps/energy_forecast/energy_forecast.py` — `_fetch_physics_sensor_histories()` independently
  re-fetched and re-cached HA history for entities the ML pipeline (`_retrain()` /
  `_update_sensors()`) had already fetched moments earlier in the same cycle, for both DHW tank
  temp and every configured room thermostat's temperature. `physics.dhw_tank_temp_sensor` and the
  top-level `dhw_buffer_sensor` were confirmed both pointing at the same live entity
  (`sensor.em_kermi_bridge_kermi_hot_water_temperature`), yet the physics side wrote a second,
  shorter-history CSV (`physics_dhw_tank_*.csv`) for it. Two new optional parameters, `climate_dfs`
  and `dhw_df`, now let the caller pass in its already-fetched DataFrames; when the
  physics-configured entity matches the ML pipeline's entity, the physics side reuses that data
  instead of re-fetching — falling back to the original independent fetch when the entities differ
  or no shared data is available (e.g. `_recalibrate_physics_cb`'s on-demand service call, which has
  no such data to share). Separately, the room-thermostat `temp_sensor` fetch and its
  `self._room_thermostat_temp_dfs` attribute were deleted outright: a repo-wide grep confirmed
  nothing downstream ever reads it — `physics.py` only ever consumes `self._physics_climate_dfs`,
  which already carries the same Netatmo-bridge-republished temperature via `climate_dfs`/
  `climate_entities`. Once deployed, this stops 11 orphaned CSV cache files (1 DHW + 10 room-temp,
  ~107 KB total) from being written and eliminates 11+10 redundant HA Recorder history API calls
  per retrain/hourly cycle, with no change to forecast output. (#89)
- `apps/energy_forecast/ha_data.py` — `fetch_recent_generic_sensor()` gained a `quiet_if_empty`
  parameter (default `False`, unchanged behaviour), and `_fetch_physics_sensor_histories()` now
  passes it for `cop_sensor`'s hourly `recent_only` fetch only. A heat pump's live COP sensor only
  reports while actively heating, so "no recent data" is an expected, seasonal condition (e.g. all
  summer) rather than an error — a side effect of the hourly-refresh fix below, which made that
  fetch run every cycle instead of only at retrain. Logged at DEBUG instead of WARNING for that one
  call site; the other three physics sensors and the weekly full-history fetch are unaffected and
  keep their normal WARNING.
- `apps/energy_forecast/energy_forecast.py` — `_fetch_physics_sensor_histories()` only ever ran
  once per training cycle (weekly, or gated behind adaptive-retrain's 24h cooldown + MAE
  threshold), so DHW tank / heating buffer / COP / room-thermostat data populated by
  `initialize()`'s defensive reset (`None`/`{}`) stayed that way for up to a week after any
  AppDaemon restart. Every hourly predict cycle during that gap hit the model-artifact
  portability fallback and silently filled the corresponding feature with a constant `0.0`,
  drifting predictions off the distribution the model was actually trained on. Added a
  `recent_only: bool = False` parameter — mirroring the existing `dhw_buffer_sensor`/
  `climate_entities` hourly-refresh pattern — and wired `_update_sensors()` to call
  `_fetch_physics_sensor_histories(recent_only=True)` every hourly cycle using the lighter
  `fetch_recent_generic_sensor`/`fetch_recent_climate` helpers. A failed or empty recent fetch
  now leaves the attribute unchanged for that cycle rather than clobbering an already-good value
  from a prior retrain; the full `recent_only=False` retrain path is unchanged and still always
  resets first and replaces on empty.
- `apps/energy_forecast/model.py` — the physics-calibration holdout cutoff in `train()` used
  `len(energy_df) / 24` as a proxy for calendar-day span, which silently undercounts once a
  multi-day gap (e.g. an excluded date range) exists between rows. Now computed from the actual
  `(max_ts − min_ts).days` span.
- `apps/energy_forecast/energy_forecast.py` — `_get_scenario_cb`'s `energy_forecast_scenario_result`
  event never echoed back a caller-supplied `request_id`, even though the service accepts one.
  Callers with more than one `get_scenario` request potentially in flight at once (e.g.
  `ha-energy-manager`'s `ScenarioScorer`, used by both its appliance scheduler and its legionella
  DHW-schedule gate) had no way to tell which in-flight request a given response event answered,
  and had started rejecting every response as uncorrelated. `request_id` (or `None`, if the caller
  didn't send one) is now echoed back verbatim in the fired event.
- `apps/energy_forecast/energy_forecast.py` — `_retrain()` and `_update_sensors()` passed the
  bound method `self._ev_charging_cache_path` (instead of calling it) to
  `fetch_sub_sensor_history()` / `fetch_recent_sub_sensor()` whenever `ev_charging_sensor` was
  configured, crashing retraining with `AttributeError: 'function' object has no attribute
  'exists'`. Reported in GitHub discussion #15.
- `apps/energy_forecast/energy_forecast.py` — `_update_sensors()` never applied the solar/grid-export/battery target correction that `_retrain()` uses to convert raw grid import into true household consumption. On the first day correction sensors go live (e.g. commissioning a SolarEdge inverter + battery), every battery charge cycle inflated raw grid import in `recent_actuals` (which feeds the model's lag features) and `full_actuals` (which drives the anomaly detector and MAE sensors), causing false "unusual consumption" alerts and forecasts that chased battery-charging draw as if it were rising real consumption. The correction-sensor fetch loop has been extracted from `_retrain()` into a new shared function `_fetch_correction_dfs()` — parameterized by fetch function (`fetch_sub_sensor_history` for training, the lighter `fetch_recent_sub_sensor` for the hourly live path) — and wired into `_update_sensors()` so both `recent_actuals` and `full_actuals` now use the same "true household consumption" definition the model was trained on.
- `apps/energy_forecast/ha_data.py`, `apps/energy_forecast/energy_history_backfill.py`, `apps/energy_forecast/model.py` — Hourly grid-import diffs of exactly `0.0` — possible once solar can fully cover household load — were silently excluded from `energy_history.csv` and from model training because all four filter sites used a strict `> 0` bound (`_raw_to_kwh_diff()`, `validate_energy_cache()`, the backfill tool's diff step, and `EnergyForecastModel.train()`). From solar commissioning (2026-07-16) onwards, those real zero-import hours formed genuine gaps in the cache, starving `lag_24h` features of history and producing NaN warnings each hourly cycle; this is also the suspected root cause of the previously-logged "actuals_history freeze." Fixed by widening the accepted range to `>= 0` at all four sites. A companion fix (found in code review) ensures meter resets are still dropped rather than kept as fabricated `gross_kwh=0` rows: a negative raw diff that `clip(lower=0)` had previously made indistinguishable from a real zero reading is now filtered on the pre-clip raw diff directly, so only a diff that is truly `0` produces a valid zero-consumption cache entry.
- `apps/energy_forecast/energy_forecast.py` — `_retrain()` and `_update_sensors()` both ran EV threshold detection (`ha_data.split_ev_charging`) on raw grid-import `gross_kwh` *before* the solar/grid-export/battery target correction (`_apply_target_correction`) was applied. Once solar can cover part of a charging session's load, raw grid import for that hour can fall below `ev_charging_threshold_kwh` (default 7 kWh/h) even though corrected total consumption is well above it — observed 2026-07-17 with 0.5 kWh raw import against ~8.6 kWh corrected consumption during a midday charge session. This caused two silent failures: `binary_sensor.ha_energy_forecast_unusual_consumption` fired spuriously during legitimate solar-covered EV charging, and those same hours trained into the model as normal baseline household load instead of being excluded, biasing forecasts upward as more solar-covered sessions accumulate. Fixed by moving `_apply_target_correction` before `split_ev_charging` in both methods. In `_update_sensors`, `recent_actuals` is now derived from the already-corrected `full_actuals` via the EV split, so the now-redundant second correction call on `recent_actuals` has been removed.
- `apps/energy_forecast/ha_data.py` — `_raw_to_kwh_diff()` gains an opt-in `end_time` parameter that extends the resampled series through that timestamp (via `reindex`) before forward-filling. Without it, `resample().last()` stopped generating bins at the last actual state received from HA — so a `total_increasing` cumulative meter that stops emitting updates entirely (e.g. a grid-import meter while solar is covering 100% of household load, which has nothing new to report) produced no rows at all for those silent hours instead of the genuine `0.0`-kWh diffs they represent. All four fetch call sites — `fetch_recent_energy()`, `fetch_energy_history()`, `fetch_energy_history_15m()`, and `fetch_recent_energy_15m()` — now pass `end_time=pd.Timestamp.now(tz=timezone)`, backfilling trailing sensor silence through the current time. Fixes the recurring "insufficient lag features" / `lag_24h has N/48 NaN` WARNING that fired each hourly cycle during normal solar-covered operation, where those dropped hours caused `lag_24h`/`lag_168h` features to fall back to training medians instead of reflecting the real (zero) consumption.
- `ha_appdaemon_config.yaml` — `system_packages` now includes `g++` explicitly. Alpine 3.23 (shipping in HA OS 18.1) split the C++ compiler out of the `build-base` metapackage, so `lightgbm`'s CMake build failed with `Could not find the compiler specified in the environment variable CXX: c++` and AppDaemon never started (4 consecutive restart-loop failures observed 2026-07-21). `README.md` and the local dev/test environment's `system_packages` guidance updated to match.
- `apps/energy_forecast/model.py` — the three `LGBMRegressor.fit()` call sites in `train()`'s CV loop used the deprecated `eval_set=[(X_val, y_val)]` kwarg, which LightGBM ≥4.7.0 flags with `LGBMDeprecationWarning` (observed in production logs 2026-07-21) ahead of removal in a future major release. Migrated to the replacement `eval_X=X_val, eval_y=y_val` kwargs — passed directly, not wrapped in a list; LightGBM's `_validate_eval_set_Xy` only accepts a **tuple** for multiple eval sets, and wrapping a single set in a list raised `TypeError: Data list can only be of ndarray or Sequence`. `ha_appdaemon_config.yaml`'s `init_commands` now pins `lightgbm>=4.7.0,<5.0` (previously unpinned, which is how a breaking-API version silently reached production) — floor set to the version the new fit API requires, ceiling to block a future major bump from doing the same thing again unnoticed.

## [0.12.0-alpha-1] — 2026-07-10

Physics-ML Hybrid, complete: core physics engine (Plan A), Phase 1 ML integration (Plan B),
Phase 2 residual-target training (Plan C, dormant behind a cold-start gate), and the DHW
scenario/commit API (Plan D). Also includes the unrelated τ-calibration-drift-fix. Consolidates
all physics-branch work developed since `v0.11.7`; supersedes this branch's own prior (never
publicly released) `0.11.8` heading below, which predates `dev`'s actual `v0.11.8` release.

### Added
- `apps/energy_forecast/model.py` — `train()` accepts a new `use_physics_residual: bool = False`
  parameter. When `True` and a physics model with `physics_kwh` data is available, LightGBM trains
  on `gross_kwh − physics_kwh` instead of raw consumption; the log1p transform is disabled because
  residuals can be negative. Predictions are reconstructed as
  `(physics_kwh + lgbm_residual).clip(lower=0)`; Phase 1 continues to use
  `lgbm_raw.clip(lower=0)`. Any exception from the physics predictor at inference time falls back
  silently to ML-only output — two independent `try/except` layers ensure a physics error never
  crashes a forecast cycle. `last_mae` (the HA-facing metric) always reports gross-kWh MAE across
  all three computation sites (holdout, CV hyperparameter sweep, and CV-fold loop); a new
  `last_residual_mae` attribute carries the Phase 2 residual MAE as an internal diagnostic only
  (not published to any HA sensor). The cold-start gate (`_effective_use_physics_residual()`)
  keeps Phase 2 dormant until ≥ 30 winter UA_eff calibration windows have been collected — not
  expected before winter 2026/27. No config change is needed when the gate clears; the next
  scheduled weekly retrain promotes automatically.
- `apps/energy_forecast/energy_forecast.py` — Two new sensors published whenever `physics:` is
  configured, active in both Phase 1 and Phase 2: `sensor.energy_forecast_physics_base_today`
  (physics-model-only hourly kWh estimate for today) and
  `sensor.energy_forecast_ml_adjustment_today` (net ML correction over the physics baseline,
  `main_forecast − physics_base` kWh; negative when the ML model corrects the physics estimate
  downward). Both sensors respect `mqtt_discovery` (full MQTT discovery-config registration with
  state and attribute publish parity matching existing sensors) and are registered in
  `_cleanup_legacy_states()` so no ghost entities persist when switching between MQTT and
  `set_state` modes.
- `apps/energy_forecast/energy_forecast.py` — `model_phase` attribute (`"phase1"` or `"phase2"`)
  added to `sensor.energy_forecast_today` whenever `physics:` is configured; absent entirely when
  `physics:` is omitted. Allows `ha-energy-manager` to detect which training phase is active
  without polling a separate sensor.
- `ROADMAP.md` — Operator reminder to verify empirical prediction-interval coverage on gross kWh
  once Phase 2 has been live for ≥ 30 days, following the existing "SHAP check due" convention.
- `apps/energy_forecast/physics.py` — `ThermalPhysicsModel.commit_dhw_schedule(override: dict)`
  persists a confirmed DHW schedule override to `physics_schedule.json`. Because an
  operator-confirmed reschedule is not unexpected drift, the legionella instability guard is
  bypassed; the committed schedule becomes the new natural baseline for every subsequent prediction
  until superseded by another commit.
- `apps/energy_forecast/model.py` — `predict()` and `predict_scenario()` accept a new optional
  `dhw_schedule_override` dict (e.g. `{"legionella": ["2026-01-16", 10]}`). A per-call override
  takes precedence over the committed baseline for that call only, leaving the persisted schedule
  untouched. `predict_scenario()`'s `delta_kwh` now reflects the combined signed difference of
  both appliance-schedule and DHW-schedule overlays vs. the currently-committed natural baseline —
  never vs. zero, never vs. the scenario's own override.
- `apps/energy_forecast/energy_forecast.py` — `energy_forecast/get_scenario` extended with an
  optional `dhw_schedule` kwarg (transient per-call DHW schedule override, e.g.
  `{"legionella": ["2026-01-16", 10]}`). Designed for "what if DHW/legionella ran at a different
  time?" queries from `ha-energy-manager`. A `dhw_schedule` supplied here overrides the committed
  baseline for that call only and does not persist.
- `apps/energy_forecast/energy_forecast.py` — New AppDaemon service
  `energy_forecast/set_dhw_schedule`. Commits a DHW schedule override persistently: writes
  `physics_schedule.json` and immediately invalidates the forecast cache so the next scheduled
  cycle reflects the new baseline. Requires `physics:` to be configured; logs a WARNING if the
  physics model is unavailable. **Caller-cache contract for `ha-energy-manager`**: flush your own
  scenario cache after calling this service — any cached `get_scenario` result keyed without
  `dhw_schedule` is stale after a commit.
- `apps/energy_forecast/energy_forecast.py` — New optional `physics:` block in `apps.yaml`.
  When present (even as an empty `physics: {}`), the app instantiates the thermal physics model and
  fetches sensor histories for COP, DHW tank temperature, heating buffer temperature, and configured
  room thermostats before each retrain. Supported sub-keys: `cop_sensor`, `dhw_tank_temp_sensor`,
  `heating_buffer_temp_sensor`, `heating_curve_sensor`, `cop_formula`, `dhw_tank_volume_l`, `dhw_power_w`,
  `internal_gains_fraction`, `heating_curve_points`, `room_thermostats`, `use_physics_residual`.
  Absent the block, no code paths change.
- `apps/energy_forecast/energy_forecast.py` — New AppDaemon service
  `energy_forecast/recalibrate_physics`. Call it from **Developer Tools → Services** to trigger
  physics model recalibration on demand without waiting for the next scheduled weekly retrain.
  Logs a WARNING if `physics:` is not configured.
- `apps/energy_forecast/model.py` — Two new LightGBM features added to the trained feature set when
  physics is configured and sensor data is available: `physics_kwh` (physics-model estimate of
  heating energy in kWh for that training hour) and `heating_buffer_temp` (°C). These are never
  constant-zero filler columns — they are omitted entirely when the underlying data is absent.
  LightGBM still trains on `gross_kwh` (log1p-transformed) unchanged; this is a purely additive
  input feature, not a target or architecture change.
- `apps/energy_forecast/model.py` — `train()` now triggers physics model calibration automatically
  when its stored calibration is stale, using a holdout cutoff consistent with the existing MAE
  holdout. Training hours flagged as single-hour open-window shocks (by the physics model's
  open-window detector, when climate sensors are configured) are down-weighted to 0.5× their normal
  exponential sample weight.
- `apps/energy_forecast/model.py` — Phase 1 physics validation diagnostic
  (`physics_phase1_diagnostic`). After each retrain with physics enabled, logs whether `physics_kwh`
  ranks in the SHAP top-5 features and whether a through-origin OLS slope of `physics_kwh` against
  actual `gross_kwh` falls in the well-calibrated range 0.8–1.2. Purely informational — does not change any behaviour;
  used to assess readiness for a future Phase 2 (residual-target training, a separate not-yet-built
  plan).
- `apps/energy_forecast/model.py` — Model-artifact portability for `physics_kwh` and
  `heating_buffer_temp`. If a saved model artifact contains these features but physics is disabled
  or a sensor is unavailable at prediction time, the missing columns are filled with `0.0` and a
  WARNING is logged. Applies to `predict()`, `predict_intervals()`, and `shap_summary()` via the
  shared `_prepare_prediction_X()` path — prediction never crashes on a physics-trained artifact.

### Fixed
- `apps/energy_forecast/model.py` — `_calibrate_tau()` had a binary spring-bias guard that could allow a single qualifying nighttime window (e.g. all-night but still warm) to fully rescue trust in a bad τ estimate, producing unconstrained drift toward a biased value during spring/summer transitions. Replaced with a continuous confidence weight (0–100%) that requires both a sufficient nighttime fraction and a cold-enough outdoor median among quality-selected candidates (geometric-mean-composed with a sample-size term), capping how much a single retrain can shift the stored τ to at most 20% of the gap to the new estimate.
- `apps/energy_forecast/model.py` — Added a two-tier rolling drift cap to bound cumulative τ movement to ±35% over any 30-day window and ±50% over any 180-day window. Per-update damping from the confidence-weight fix above slows convergence to a biased value but cannot prevent it over many retrains; this cap makes the bound absolute and independent of retrain frequency or per-step confidence.
- `apps/energy_forecast/energy_forecast.py` — Two defects allowed an AppDaemon restart to fire two uncapped τ retrains in rapid succession: `_last_adaptive_retrain` was reset to `datetime.min` on every restart instead of being seeded from the persisted `last_trained` timestamp (also fixing a UTC-vs-local timezone mismatch in that seeding); and the unconditional startup retrain now skips if a retrain completed within the last 6 hours (`STARTUP_RETRAIN_MIN_GAP_HOURS`).
- `apps/energy_forecast/energy_forecast.py` — `energy_forecast/get_scenario` never passed the
  instantiated physics model to the scenario path, causing every scenario call when `physics:` was
  configured to fall back to `physics_kwh=0.0` with a WARNING. The physics model is now always
  forwarded, so scenario calls use real cached sensor data — identical to the main forecast path.
- `apps/energy_forecast/ha_data.py` — DHW tank physics sensor history was fetched under the wrong
  column name, causing a `KeyError` when the physics model attempted to read buffer temperature from
  the returned DataFrame. Fixed the internal column label to `buffer_temp`.
- `apps/energy_forecast/model.py` — `heating_buffer_temp` was missing its portability fallback,
  unlike `physics_kwh` which already had one. A saved model trained with `heating_buffer_temp` would
  crash `predict()` if the sensor was later removed from config. Fixed to apply the same 0.0-fill +
  WARNING path.
- `apps/energy_forecast/energy_forecast.py` — `_fetch_physics_sensor_histories()` was never
  actually called from `_retrain()`, so physics sensor data (DHW tank, heating buffer, COP, room
  thermostats) was never populated during any real training cycle regardless of config — only
  exercised in isolation by its own unit tests. Wired the call into `_retrain()` before
  `train()` is invoked.
- `apps/energy_forecast/energy_forecast.py` — `_publish_physics_sensors()` (run every hourly
  update cycle) raised `AttributeError` the first time `physics:` was enabled on a live instance,
  because only `_physics_heating_buffer_df` was defensively initialized in `initialize()` — the
  other four attributes populated by `_fetch_physics_sensor_histories()` (`_physics_climate_dfs`,
  `_physics_dhw_tank_df`, `_physics_cop_df`, `_room_thermostat_temp_dfs`) don't exist until the
  first `_retrain()` completes, which can be up to a week away on a freshly-configured instance.
  Found live during the v0.12.0-alpha-1 rollout; fixed by initializing all five attributes
  together at the same point in `initialize()`.

### Notes
- `use_physics_residual: true` in the `physics:` block is accepted but held dormant behind a
  cold-start gate (`_effective_use_physics_residual()`, wired into `train()` — see Plan C): it
  requires ≥ 30 winter UA_eff calibration windows, not expected before winter 2026/27. No config
  change is needed when the gate clears; the next scheduled weekly retrain promotes automatically.

### Tests
- 865 passing (up from 649 in v0.11.7; new tests cover physics config ingest, sensor fetch, feature
  threading, train/predict wiring, portability fallbacks, open-window down-weighting, the Phase 1
  validation diagnostic, the `recalibrate_physics` service, Phase 2 residual-target training +
  reconstruction, the DHW scenario/commit API, the hourly physics-sensor refresh fix
  (`TestPhysicsSensorRecentFetch`, `TestUpdateSensorsCallsPhysicsRecentFetch`), and the cop_sensor
  quiet-if-empty fix).

## [0.11.8] - 2026-07-07

### Added
- `apps/energy_forecast/const.py` — new `resolve_timezone()` shared helper used by both the main
  app and the backfill tool. Precedence: explicit `timezone:` key in `apps.yaml` → Home Assistant's
  configured timezone → `Europe/Zurich`. Logs a startup WARNING when `timezone:` is set but
  differs from HA's own timezone; a mismatch shifts every historical timestamp by the UTC-offset
  difference between the two zones (daytime consumption appears to occur at night). ([#15])
- `apps/energy_forecast/energy_forecast.py` — sensor-type validation runs once at startup and logs
  a WARNING for each configured sensor whose live `unit_of_measurement` or `state_class` does not
  match its role. Energy sensors (`energy_sensor`, `ev_charging_sensor`, `sub_energy_sensors`, and
  the solar/grid/battery correction sensors) must be cumulative `total_increasing` kWh/Wh/MWh
  meters; `outdoor_temp_sensor` and `dhw_buffer_sensor` must report in °C/°F. Directly surfaces the
  "power sensor configured where an energy sensor was required" class of misconfiguration from
  discussion #15, which previously only appeared as a downstream forecast-quality symptom. ([#15])

### Fixed
- `apps/energy_forecast/energy_history_backfill.py` — backfill timestamps were computed in
  `Europe/Zurich` regardless of the user's actual HA timezone, silently shifting all backfilled
  historical data for non-CH-timezone users (daytime consumption appeared to occur at night). The
  tool now calls `resolve_timezone()` with the same precedence as the main app. ([#15])

## [0.11.7] - 2026-06-30

### Added
- `apps/energy_forecast/ha_data.py` — New `split_ev_charging_from_sensor()` function splits EV charging energy directly from a cumulative kWh wallbox sensor (e.g. `sensor.wallbox_total_energy`). Produces cleaner EV/house energy splits than the threshold heuristic on installations where an explicit wallbox meter is available.
- `apps/energy_forecast/energy_forecast.py` — New optional config key `ev_charging_sensor`. Set it to a HA entity ID for a cumulative energy sensor on your wallbox (e.g. `sensor.wallbox_total_energy`) to replace threshold-based EV inference in both training and live sensor updates. The existing `ev_charging_threshold_kwh` / `ev_charger_kw` keys remain as a backward-compatible fallback for installations without a direct wallbox sensor.
- `apps/energy_forecast/energy_forecast.py`, `apps/energy_forecast/ha_data.py`, `apps/energy_forecast/energy_history_backfill.py` — New optional config key `energy_unit` (`kWh` / `MWh` / `Wh`, default `kWh`). Set to `MWh` if your grid-import sensor reports in megawatt-hours (some integrations default to MWh). Values are converted to kWh before storage so the model always trains on consistent units. If you add this after the app has been running, delete `energy_history.csv` so it rebuilds with correct values. The backfill tool accepts the same key. ([#15])

### Fixed
- `apps/energy_forecast/energy_forecast.py` — `_compute_anomaly` now returns `None` instead of `float('nan')` when fewer than 10 matched hours are available (cold start). Prevents `AttributeError: 'float' object has no attribute 'attributes'` when publishing the anomaly binary sensor on a fresh install.
- `apps/energy_forecast/energy_forecast.py` — Feature importance attribute now formats correctly as a list of `{feature, importance}` dicts. Was previously emitting raw numpy floats that the HA frontend could not render.

## [0.11.6] - 2026-06-25

### Fixed
- `apps/energy_forecast/clustering.py` — Module-level sklearn import now logs the actual `ImportError` (including the missing shared-library name) at WARNING level instead of swallowing the exception. On Alpine/aarch64 systems without `libgomp`, the import error was silently discarded, making the root cause invisible in AppDaemon logs. ([#10])
- `apps/energy_forecast/model.py` — `ensure_ml_packages()` error message and `train()` RuntimeError now point users to the AppDaemon add-on `init_commands` configuration and the README rather than the non-existent `requirements.txt`. ([#10])
- `README.md`, `ha_appdaemon_config.yaml` — The "skip LightGBM" instructions previously advised removing all of `system_packages`. On Alpine/aarch64, `build-base` provides `libgomp`, the OpenMP runtime scikit-learn requires at import time. Removing it causes sklearn to fail to import even after a successful pip install. The docs now show the correct minimal no-LightGBM config with `system_packages: [libgomp]`. ([#10])

## [0.11.5] - 2026-06-22

### Fixed
- `apps/energy_forecast/requirements.txt`, `ha_appdaemon_config.yaml`, `README.md` — Pinned `scikit-learn<=1.6.0` in install instructions and requirements. The alpine-wheels index (which provides musl-compatible wheels for AppDaemon's Alpine Linux environment) only carries scikit-learn up to v1.6.0. Without this cap, pip resolved to PyPI's manylinux 1.8.0 wheel, which installs "successfully" on aarch64/armv7 but fails to import at runtime on Alpine/musl (Home Assistant Green, Raspberry Pi, and other ARM devices). ([#10])
- `apps/energy_forecast/model.py` — `_try_import_sklearn_gbr()` now logs the actual `ImportError` at WARNING level before returning `None`, so users can see the real failure reason (e.g. missing shared library, ABI mismatch) in AppDaemon logs instead of only the generic "Check AppDaemon requirements.txt." message. ([#10])

## [0.11.4] - 2026-06-16

### Added
- `apps/energy_forecast/energy_forecast.py` — When quantile models are trained, publishes 32 new sensors (`sensor.energy_forecast_{today|tomorrow}_{slot}_10th_pct` / `_90th_pct`) for all 8 three-hour slots in each day. Enables ha-energy-manager's battery manager to use pessimistic/optimistic per-slot consumption estimates for overnight planning. MQTT discovery for these sensors is registered lazily on first interval publish to avoid orphan entities when quantile models are absent. ([cross-repo gap A])
- `apps/energy_forecast/ha_data.py` — Background 15-minute energy history cache (`energy_history_15m.csv`) — accumulates alongside the hourly cache during every retrain and hourly sensor update. Not yet consumed by the model; data collection for a future sub-hourly upgrade. ([#85])

### Fixed
- `apps/energy_forecast/energy_forecast.py` — `_maybe_adaptive_retrain` now acquires `self._lock` in non-blocking mode before calling `_retrain()`, preventing a race condition with the scheduled weekly retrain. If the lock is already held, the adaptive retrain is deferred (cooldown timestamp is not updated so it retries on the next cycle). Lock is always released in a `finally` block.
- `apps/energy_forecast/energy_forecast.py` — `_get_scenario_cb` no longer crashes for users with appliances configured. It was calling `.keys()` on `sub_energy_sensors`, which is a list; fixed to build valid prefixes via a set comprehension over `_sub_sensor_prefix()`. The `energy_forecast/get_scenario` service now returns results correctly.
- `apps/energy_forecast/energy_forecast.py` — `shap_summary` today-slice now uses `pd.Timestamp.now(tz=self._timezone).tz_localize(None)` instead of the bare UTC system clock. On container-hosted HA instances (UTC timezone) the "today" window was offset by the local UTC delta, producing a misleading SHAP summary for the current day.
- `apps/energy_forecast/weather.py` — SRG-SSR token is now cleared (and expiry reset) on a 401 response so the next call triggers a full re-authentication. Previously the stale token was left cached for up to 55 minutes, causing every subsequent call in that window to silently fall back to Open-Meteo.
- `apps/energy_forecast/weather.py` — `fetch_open_meteo` now returns an empty DataFrame with the full `_WEATHER_COLUMNS` column set on failure instead of a bare columnless DataFrame. On fresh installs with no weather tail, the columnless fallback caused `KeyError: 'timestamp'` in `_engineer_features`; with typed columns the median imputation path applies correctly instead.
- `apps/energy_forecast/model.py` — Training lag and rolling features in `_add_lag_and_rolling_training` and `_add_sub_sensor_lags_training` now reindex the history DataFrame to a continuous hourly grid before calling `shift(N)`. Previously, gaps in the training data (e.g. missed hours, DST transitions) made `shift(N)` step N rows rather than N hours, causing a train/predict semantic mismatch where a "24h lag" in training could actually refer to a value from 25 or 48 hours ago. The fix ensures lags in training carry the same meaning as at prediction time.
- `apps/energy_forecast/model.py`, `apps/energy_forecast/weather.py` — The last 5 days of training data no longer receive median-imputed weather values due to the Open-Meteo archive API's 5-day lag. A new `_stitch_recent_weather` helper fetches `past_days=7` from the Open-Meteo forecast endpoint and stitches the recent tail into the training weather frame, so temperature, radiation, and humidity features are grounded in real measurements rather than medians for the most recent training rows.
- `apps/energy_forecast/model.py` — Holdout MAE (used when training data is fewer than 500 rows, i.e. new installs) is now computed from a model trained on the first 90% of data evaluated against the withheld 10%, rather than the full model evaluating its own training rows. The previous approach produced an optimistically biased in-sample MAE that could suppress warranted adaptive retrains on fresh installs.
- `apps/energy_forecast/energy_forecast.py` — `_accumulate_pred_history` now only stores prediction entries where the horizon is ≤ 25 h. Previously, the look-up always matched the first prediction stored for each timestamp (typically the ~47 h-out prediction issued two cycles earlier), so `mae_7d` / `mae_30d` were measuring 47 h-ahead accuracy rather than genuine day-ahead quality. Extracted a dedicated `_accumulate_pred_history` helper; resolves L7 partial.
- `apps/energy_forecast/energy_forecast.py` — EV sessions are now stripped from `blended_actuals` unconditionally in `_aggregate`, regardless of `baseline_mode`. Previously the strip only applied in `baseline_mode=True`, so the "today" consumption sensor included EV charging kWh in non-baseline mode.
- `apps/energy_forecast/energy_forecast.py` — `predict_scenario()` now accepts a `room_areas` parameter and forwards it through `_get_scenario_cb`, so the scenario baseline uses the same area-weighted thermal pressure as the live published forecast. Previously the scenario call always used the default equal-area weights, causing subtle divergence between scenario deltas and actual forecasts on multi-room configurations.
- `apps/energy_forecast/energy_forecast.py` — `_publish_scenario_forecast` now routes through MQTT Discovery when `mqtt_discovery=True`. All 11 scenario sensors are lazily registered on first publish and then updated via `_mqtt_set_sensor`. Scenario entity IDs are also added to `_cleanup_legacy_states` so no ghost `set_state` entities persist after switching to MQTT mode.
- `apps/energy_forecast/clustering.py` — `_strip_partial_last_day()` now filters the last date from clustering input when it has fewer than 24 complete hours. Retrains firing between 18:xx–23:xx no longer produce a bfill-interpolated column 23 in the KMeans pivot, which was distorting late-evening centroids and degrading regime classification for evening-heavy consumption profiles. (#86)
- `scripts/deploy.py` — removed unused `repo_data` variable; narrowed the `_ensure_dir` exception handler from bare `Exception` to `OperationFailure` (pysmb) so network-level errors during directory creation propagate instead of being silently swallowed.
- `.gitignore` — added `htmlcov/`, `.coverage`, and `work/` entries; changed `.ipynb_checkpoints` to the recursive `**/.ipynb_checkpoints/` pattern so nested checkpoint directories are also ignored. Coverage config updated to omit checkpoint directories from measurement.

### Changed
- `apps/energy_forecast/energy_forecast.py`, `apps/energy_forecast/model.py` — Feature matrix (`_prepare_prediction_X`) is now built once per hourly update in `_update_sensors` and passed via a `_prepared` parameter to `predict()`, `predict_intervals()`, and `shap_summary()`. Previously each of the three calls rebuilt the matrix independently, adding two redundant feature-engineering passes per cycle.
- `apps/energy_forecast/clustering.py` — Removed the informational `RegimePredictor` fit from `find_optimal_k`. A full Random Forest was being trained solely to log an OOB score during auto-K selection; replaced with a single log line. The OOB tie-breaking fit (which does influence K selection) is retained.
- `apps/energy_forecast/weather.py` — `numpy`, `pandas`, and `requests` imports are now deferred to function bodies, matching the established lazy-import pattern used in `model.py`, `ha_data.py`, and `clustering.py`. Reduces AppDaemon startup time when the module is imported but weather fetching is not immediately triggered.

## [0.11.3] — 2026-06-09

Stable release consolidating three alpha iterations. All fixes address EV-charging hour
contamination that inflated rolling MAE metrics and triggered spurious adaptive retrains:
incomplete hours at session boundaries were leaking into the actuals cache, the
`_actuals_for_retrain` exclusion window was too narrow (exact EV hours only, not ±1 h
ramp-down neighbours), and the retrain baseline filter did not match the live MAE
exclusion. A complementary partial-hour trim in `fetch_energy_history` /
`fetch_recent_energy` prevents sub-hour accumulations from entering training in the first
place.

### Fixed
- `apps/energy_forecast/ha_data.py` — `fetch_energy_history` and `fetch_recent_energy` now trim the still-open hourly bucket before returning. A `completed_cutoff` guard drops the partial row from the returned DataFrame; the partial row is still written to CSV so the next weekly compaction can fill it in via HA-wins merge.
- `apps/energy_forecast/energy_forecast.py` — incomplete hours at EV session start are no longer stored in `_actuals_history`; a `completed_cutoff = now_ts.floor("1h")` guard skips any hour `>= completed_cutoff`, eliminating the partial-hour spike that caused +0.034 kWh MAE jumps at session boundaries.
- `apps/energy_forecast/energy_forecast.py` — ramp-down and EV-adjacent hours stored in a previous cycle (before the full session was visible to `ev_mae_excluded`) are now retroactively evicted each cycle via `_actuals_history.pop(ts, None)` for every timestamp in `ev_mae_excluded`. Resolves the +0.025 kWh MAE residual spike and self-heals existing contamination on first restart after deploy.
- `apps/energy_forecast/energy_forecast.py` — `_actuals_for_retrain` (passed to `_maybe_adaptive_retrain`) now filters on `ev_mae_excluded` (EV ±1 h window) instead of the narrower `ev_hour_set` (exact EV hours only). Ramp-down hours that were previously included inflated `_compute_live_mae` and could trigger spurious adaptive retrains.
- `apps/energy_forecast/model.py` — `_retrain()` now drops ±1 h neighbours of EV-charging hours from `baseline_df` after `split_ev_charging`, matching the exclusion applied in the live MAE path. NaN lags introduced by the drop are filled from `meta.pkl` medians.

### Tests
- 589 passing (up from 582 in v0.11.2; +7 covering partial-hour trim, completed-hour guard, retroactive eviction, `_actuals_for_retrain` EV-adjacent exclusion, and `_retrain` baseline neighbour drop).

---

## [0.11.2] — 2026-06-01

Stable release consolidating two alpha iterations. All fixes eliminate silent crashes and correctness bugs introduced during the v0.11.1 alpha cycle (service attribute lookups, timezone handling, actuals source selection, model persistence, MQTT discovery integration, and tau calibration log accuracy).

### Fixed
- `apps/energy_forecast/energy_forecast.py` — `get_scenario` HA service no longer crashes on every call; corrected `_appliance_signatures` (was `_signatures`) and `self.args` (was `self._cfg`) attribute lookups.
- `apps/energy_forecast/model.py` — `_prepare_prediction_X` now uses `tz_localize(None)` to strip tzinfo without shifting timestamps (previous `tz_convert(None)` caused a 2 h offset in CEST). `timezone` is now a constructor parameter (default `"Europe/Zurich"`) wired from the app, replacing the hardcoded constant.
- `apps/energy_forecast/energy_forecast.py` — `_actuals_history` now populates from `full_actuals` (raw pre-EV-split, pre-sub-sensor kWh) instead of `recent_actuals`, so mae_7d / mae_30d reflect true household consumption. EV hours remain excluded via `ev_hour_set`.
- `apps/energy_forecast/model.py` — `_country` now persisted in model meta so holiday features survive restarts (previously reset to `"CH"` on every AppDaemon restart).
- `apps/energy_forecast/energy_forecast.py` — `_publish_thermal_pressure()` now respects the `mqtt_discovery` flag; sensor registered via MQTT discovery and added to cleanup list (was creating a ghost entity outside the MQTT device).
- `apps/energy_forecast/energy_forecast.py` — `tau_hours` attribute now passes `None` as-is when uncalibrated (previously coerced to `0.0`); HP optimiser in ha-energy-manager distinguishes uncalibrated (`None`) from zero-τ (`0.0`).
- `apps/energy_forecast/model.py` — archive sidecar loop now correctly copies `regime_model.pkl.sha256`; previous `_artifacts[:-1]` slice skipped the last pickle. Fixed to filter `.pkl` files only.
- `apps/energy_forecast/model.py` — τ calibration debug log now shows actual selection percentage instead of the constant `100 // divisor` (25 or 50).

### Tests
- 577 passing (up from 569 in v0.11.2-alpha-1; +8 covering get_scenario attribute lookups, timezone handling, _actuals_history source, _country persistence, MQTT discovery flag, tau_hours=None pass-through, archive sidecar filtering, and τ selectivity boundary).

---

## [0.11.2-alpha-2] — 2026-06-01

### Fixed
- `apps/energy_forecast/energy_forecast.py` — `get_scenario` HA service no longer crashes on every call; corrected `_appliance_signatures` (was `_signatures`) and `self.args` (was `self._cfg`) attribute lookups.
- `apps/energy_forecast/model.py` — `_prepare_prediction_X` now uses `tz_localize(None)` to strip tzinfo without shifting timestamps (previous `tz_convert(None)` caused a 2 h offset in CEST). `timezone` is now a constructor parameter (default `"Europe/Zurich"`) wired from the app, replacing the hardcoded constant.
- `apps/energy_forecast/energy_forecast.py` — `_actuals_history` now populates from `full_actuals` (raw pre-EV-split, pre-sub-sensor kWh) instead of `recent_actuals`, so mae_7d / mae_30d reflect true household consumption. EV hours remain excluded via `ev_hour_set`.
- `apps/energy_forecast/model.py` — `_country` now persisted in model meta so holiday features survive restarts (previously reset to `"CH"` on every AppDaemon restart).
- `apps/energy_forecast/energy_forecast.py` — `_publish_thermal_pressure()` now respects the `mqtt_discovery` flag; sensor registered via MQTT discovery and added to cleanup list (was creating a ghost entity outside the MQTT device).
- `apps/energy_forecast/energy_forecast.py` — `tau_hours` attribute now passes `None` as-is when uncalibrated (previously coerced to `0.0`); HP optimiser in ha-energy-manager distinguishes uncalibrated (`None`) from zero-τ (`0.0`).
- `apps/energy_forecast/model.py` — archive sidecar loop now correctly copies `regime_model.pkl.sha256`; previous `_artifacts[:-1]` slice skipped the last pickle. Fixed to filter `.pkl` files only.
- `apps/energy_forecast/model.py` — τ calibration debug log now shows actual selection percentage instead of the constant `100 // divisor` (25 or 50).

### Tests
- 577 passing (up from 569 in v0.11.2-alpha-1; +8 covering get_scenario attribute lookups, timezone handling, _actuals_history source, _country persistence, MQTT discovery flag, tau_hours=None pass-through, archive sidecar filtering, and τ selectivity boundary).

---

## [0.11.2-alpha-1] — 2026-05-31

### Added
- `apps/energy_forecast/energy_forecast.py` — `sensor.energy_forecast_thermal_pressure_net` published via `set_state` each update cycle with `tau_hours` and `unit_of_measurement=°C·m²` attributes, enabling ha-energy-manager heat pump optimiser to read thermal pressure net directly from HA.
- `apps/energy_forecast/model.py` — top-25% τ candidate selection when ≥32 windows are available (previously top-50% for all sample sizes), reducing bias from lower-quality windows in data-rich retrains. Below 32 candidates the existing top-50% logic is retained. Log message now shows the selection percentage.

### Fixed
- `apps/energy_forecast/energy_forecast.py` — EV-charging hours (where `gross_kwh > ev_charging_threshold`) excluded from `_actuals_history` and the adaptive retrain MAE comparison, so EV charging no longer inflates the 7d/30d rolling MAE and does not spuriously trigger adaptive retraining.
- `apps/energy_forecast/energy_forecast.py` — redundant thermal pressure update removed from `predict_intervals()`; added guard for `tau_hours=None` to prevent `AttributeError`.
- `apps/energy_forecast/model.py` — `_latest_thermal_pressure_net` now updated inside `predict()` so it reflects prediction context rather than stale training-time state.

### Changed
- Ruff linter (target-version py313, line-length 120), pre-commit hooks, pytest-cov, and Forgejo CI workflow added to project.
- `holidays>=0.46` added to `requirements-dev.txt` — 6 holiday-feature tests that previously failed due to missing package now pass correctly.

### Tests
- 567 passing (up from 562 in v0.11.1; +5 covering new sensor publication, EV MAE exclusion, and previously-skipped holiday features).

---

## [0.11.1] — 2026-05-11

Stable release consolidating six alpha iterations. All fixes harden the warm-season transition and τ thermal-time-constant calibration that landed in v0.11.0.

### Added
- **`heating_active` feature** (`model.py`) — binary seasonal flag from `heating_system_active_entity`; suppresses HP-related lag features when heating is off. Defaults to 1.
- **`hp_heating_degree`** (`model.py`) — `max(0, 15 − temp_c)`; separates mild/warm days from true heating demand more precisely than the 18 °C baseline.
- **`temp_in_neutral_zone`** (`model.py`) — binary flag: 1 when 15 ≤ temp_c ≤ 22 °C (HP dead-band).

### Fixed
- **τ calibration sub-sequence scanning** (`model.py`) — 12-hour cap now applied per sub-sequence (`e_cap = min(e, s + 12)`) rather than at the block level, so extended mild-weather off-periods (24–48 h) are fully searched. First post-fix retrain: candidates doubled (9 → 18); τ improved from ~1.9 h to 5.5 h.
- **Flat short-lag NaN fill** (`model.py`) — `lag_1h`..`lag_24h` NaN positions now filled with 7-day per-hour-of-day means from `recent_actuals`, replacing flat training medians.
- **EWMA gap warning log pollution** (`model.py`) — single DST/archive gap now logs at DEBUG; multiple gaps (≥ 2) retain WARNING.
- **Retraining crash when weather archive fetch fails** (`energy_forecast.py`) — `_empty_weather_df()` uses explicit `dtype=float`; `end_date` capped to `today − 5 days` to prevent Open-Meteo 400 errors.
- **Warm-season day-ahead over-prediction** (`model.py`) — temperature-delta gated lags (`lag_24h_tgated`, `lag_168h_tgated`, `lag_336h_tgated`) replace raw lag features; `regime_kwh` gated by same discount; `_weather_tail` persisted in `meta.pkl` so prediction-time lag shifts resolve to real historical temperatures.
- **MAE rolling window midnight jump** (`energy_forecast.py`) — `pd.Timestamp.now().normalize()` → `.floor("1h")` at all four window-cutoff sites.
- **EV energy sensor calculation** (`energy_forecast.py`) — corrected to `min(gross_kwh, charger_kw)`.

### Tests
- 562 passing (up from 539 in v0.11.0; +23 covering all fixes above).

---

## [0.11.1-alpha-6] — 2026-05-08

### Fixed
- **τ calibration sub-sequence scanning** (`model.py`) — the 12-hour cap in `_calibrate_tau()` was applied at the heating-off block level (`group = group.iloc[:12]`), causing the scanner to miss nighttime cooling windows when an off-block started in daytime (extended mild-weather off-periods of 24–48 h). The cap is now applied per sub-sequence (`e_cap = min(e, s + 12)`) so the full block is searched but each OLS fit remains limited to ≤12 h (preserving the ambient-drift guard). A `DEBUG` log for the number of heating-off blocks is also added. First post-fix retrain: candidates doubled (9 → 18); raw τ improved from ~1.9 h to 5.5 h (more physically realistic).

### Tests
- 562 passing (up from 560; +2 covering sub-sequence extraction from extended off-blocks and 12 h per-sub-sequence cap).

---

## [0.11.1-alpha-5] — 2026-05-04

### Fixed
- **Flat short-lag NaN fill** (`model.py`) — `lag_1h`..`lag_24h` NaN positions (hours where no real historical lookup exists within the 48 h forecast) were previously filled with flat training medians, producing a constant feature value for most of the forecast. These positions are now filled with the 7-day per-hour-of-day mean computed from `recent_actuals` at prediction time, giving each forecast row a time-of-day-aware fill value grounded in recent consumption patterns. No retraining required.

### Tests
- 560 passing (up from 556 in v0.11.1-alpha-4; +4 in `TestHodLagFill` covering correct HOD bucket selection, per-row variation, sparse actuals, and None-actuals fallback).

---

## [0.11.1-alpha-4] — 2026-05-03

### Fixed
- **EWMA gap warning log pollution** (`model.py`) — the late March DST spring-forward gap in Open-Meteo archive data triggered a WARNING once per `_engineer_features` call (3× per hourly update cycle). Since the gap is expected, correctly handled, and not actionable, a single gap now logs at DEBUG level instead of WARNING. Multiple gaps (≥ 2) retain WARNING level to flag genuine weather API problems.

### Tests
- 556 passing (up from 555 in v0.11.1-alpha-3; +1 split `test_single_gap_logged_at_debug` and `test_multiple_gaps_logged_at_warning` covering the new behaviour, replacing `test_gap_warning_logged`).

## [0.11.1-alpha-3] — 2026-05-02

### Fixed
- **Retraining crash when weather archive fetch fails** (`energy_forecast.py`) — `_empty_weather_df()` returned object-dtype columns (pandas default for empty DataFrames); after a left merge in `_engineer_features`, `df["temp_c"]` remained object dtype with all-NaN, causing `np.exp()` to crash with `"float has no attribute exp"`. Two-part fix: (1) cap `end_date` to `today − 5 days` so the Open-Meteo archive API (5-day lag) never gets a 400 for recent dates, preventing the fallback in the first place; (2) `_empty_weather_df()` now uses explicit `dtype=float` Series so merges always produce float64 columns even when all values are NaN.

### Tests
- 555 passing (up from 554 in v0.11.1-alpha-2; +1 regression test `test_defrost_risk_with_empty_weather_df` in `test_physics_features.py`).

## [0.11.1-alpha-2] — 2026-04-28

### Added
- **`heating_active` feature** (`model.py`) — binary seasonal flag sourced from `heating_system_active_entity`. When 0 (HP off for the season), the model can learn to suppress HP-related lag features. Defaults to 1 (heating on) when entity not configured. Config key: `heating_system_active_entity`.
- **`hp_heating_degree`** (`model.py`) — `max(0, 15 − temp_c)`, calibrated HP cut-off; separates mild/warm days from true heating demand more precisely than the standard 18 °C heating degree.
- **`temp_in_neutral_zone`** (`model.py`) — binary flag: 1 when 15 ≤ temp_c ≤ 22 °C (HP dead-band); signals the "neither heating nor cooling" regime.

### Fixed
- **Warm-season day-ahead over-prediction** (`model.py`) — day-ahead forecasts were anchoring at the prior heating-season level for several days after the HP switched off. Root causes and fixes:
  1. **Temperature-delta gated lags** — `lag_24h_tgated`, `lag_168h_tgated`, `lag_336h_tgated` replace their raw counterparts in `_FEATURES_BASE`. Each is discounted proportionally to how much warmer today is vs the lag period (thresholds: 5 °C/24 h; 8 °C/168 h and 336 h). Raw `lag_24h/168h/336h` removed from `_FEATURES_BASE` and excluded from `active_lag_cols` so the model cannot fall back to unmodified values.
  2. **`regime_kwh` temperature gating** — regime centroids trained on mostly heating-season data overestimate warm-season consumption. `regime_kwh` is now multiplied by the same 8 °C/168 h discount in both the training path (`_engineer_features`) and the prediction path (`_prepare_prediction_X`).
  3. **Weather tail for prediction-time gating** — all gating relies on `temp_lag_168h`/`temp_lag_336h`, but the 48 h forecast window cannot supply a 168-row shift; those columns were NaN at prediction time, making every discount NaN and the gated values worse than before. Fix: the last 400 h of real weather is stored in `self._weather_tail` during training (persisted in `meta.pkl`) and prepended to `forecast_df` in `_prepare_prediction_X`, so all temperature-lag shifts resolve to real historical values.
- **`temp_lag_336h`** added to weather feature computation (needed for `lag_336h_tgated`).

### Tests
- 554 passing (up from 540 in v0.11.1-alpha-1; +14 covering tgated lag behaviour, `_FEATURES_BASE` membership, and `lag_336h_tgated` discount).

## [0.11.1-alpha-1] — 2026-04-27

### Fixed
- **MAE rolling window midnight jump** (`energy_forecast.py`) — replaced `pd.Timestamp.now().normalize()` with `floor("1h")` at all four window-cutoff sites. The old code truncated to midnight, causing the 7d/30d MAE sensors to jump by 24 hours at midnight instead of rolling smoothly by 1 hour. Regression test `test_mae_window_rolls_smoothly_at_midnight` added.
- **EV energy sensor calculation** (`energy_forecast.py`) — corrected from `gross_kwh - charger_kw` (wrong: charger treated as co-load to subtract) to `min(gross_kwh, charger_kw)` (correct: EV draw capped at charger rated capacity, handles partial end-of-charge hours). `sensor.energy_forecast_ev_today` and `sensor.energy_forecast_ev_yesterday` values will differ from prior versions. Tests updated to reflect correct semantics.

### Tests
- 540 passing (up from 539 in v0.11.0; +1 regression test `test_mae_window_rolls_smoothly_at_midnight`).

## [0.11.0] — 2026-04-24

v0.11.0 introduces Daily Regime Clustering, an optional ML subsystem that identifies the household's recurring 24-hour consumption patterns from historical data and uses a weather- and calendar-aware Random Forest classifier to predict which regime to expect each day. The predicted regime's centroid profile is injected as a `regime_kwh` prior into the main LightGBM model, giving hourly forecasts a stable, physics-informed baseline anchored to real behavioral patterns. A 16-alpha hardening cycle refined auto-K elbow selection, added OOB tie-breaking, hardened centroid fitting with outlier guards and inertia normalisation, synced cluster weights to training-data decay, and excluded EV-charging days so centroids encode genuine thermal and occupancy patterns rather than EV session timing.

### Added
- **Daily Regime Clustering** (`clustering.py`, `model.py`) — K-Means on historical 24-hour profiles; a secondary Random Forest classifier (`RegimePredictor`) predicts the daily regime from weather and calendar signals; the predicted centroid profile is injected as `regime_kwh` into the main hourly model. Config keys: `enable_regimes`, `regime_count`. SHAP label added for `regime_kwh`. (#60)
- **Adaptive Regime Selection (Auto-K)** (`clustering.py`, `model.py`) — when `regime_count: 0`, the system selects the optimal number of clusters automatically at each training run. `find_optimal_k()` sweeps K ∈ [2, 8] via inertia elbow detection (second derivative), with OOB-accuracy tie-breaking when multiple K values score within 10% of the best. `model.train()` stores the chosen K for observability. Falls back to `k_range[0]` on insufficient history or sklearn unavailability. (#62)
- **`__version__`** in `__init__.py` as single source of truth; MQTT `sw_version` in both discovery payloads now references it instead of a hardcoded string. (#73)

### Fixed
- **`Series` has no attribute `date`** (`model.py`) — `.date`/`.hour` on a `pd.Series` replaced with `.dt.date`/`.dt.hour` in both the train path (regime_kwh vectorised lookup) and predict path. With `enable_regimes` on, every retraining cycle raised this exception, blocking all subsequent predictions.
- **Regime Clustering NaN crash** (`clustering.py`) — `DailyProfileClusterer.fit()` and `RegimePredictor.fit()` now fill missing sample weights with the mean weight instead of 0; a final guard drops the weight argument entirely if the resulting array is all-zero or contains NaN, preventing KMeans division-by-zero on initialisation.
- **Cluster weights** (`clustering.py`) — synchronised to training-data exponential decay weights (same halflife).
- **Thermal pressure discontinuities at heating on/off** (`model.py`, `energy_forecast.py`) — `_project_indoor_temps()` now accepts `heating_active_series` and computes a smooth per-hour setpoint trajectory using outdoor-temperature hysteresis (configurable `temp_on`/`temp_off` with dead-band hold). `_build_heating_active_projection()` generates the series from current heating state and outdoor forecast before each prediction cycle. No model retrain required.
- **`fillna(method=)` crash in heating active projection** (`energy_forecast.py`) — `pandas 3.x` removed the `method=` kwarg; replaced with `.ffill().bfill()` chain.
- **RegimePredictor overfitting** (`clustering.py`, `model.py`) — added `max_depth=6` and `min_samples_leaf=3`; enabled `oob_score=True`; logs WARNING when OOB < 0.5. Added `is_away` and `people_home` as daily regime features.
- **Auto-K silhouette K=2 bias** (`clustering.py`) — `find_optimal_k()` replaced `silhouette × OOB` product scoring with inertia elbow detection (second derivative of KMeans inertia). Silhouette score peaks at K=2 for daily energy profiles regardless of gate thresholds, systematically under-clustering. Elbow method selects K=4–6 for real household data. (#80)
- **Auto-K OOB tie-breaking** (`clustering.py`, `model.py`) — when multiple K values have elbow scores within 10% of the best, fits `RegimePredictor` at each tied K and selects the K with highest OOB accuracy. TSCV logging retained for observability but no longer influences selection. (#82)
- **EV day exclusion from centroid fitting** (`clustering.py`, `model.py`) — `model.train()` now passes the EV-subtracted DataFrame to `DailyProfileClusterer.fit()`. Of 194 valid history days, 29 (15%) had EV charging (any hour > 7 kWh), causing 3 of 5 clusters to encode EV session timing rather than thermal or behavioral patterns. Expected outcome: cleaner K=2–3 clusters representing seasonal scale and genuine intra-day shape variation. (#82)
- **CQR calibration exchangeability** (`model.py`) — uses a reproducible random holdout (RNG seed 42) instead of a temporal tail slice, satisfying the exchangeability assumption for valid ≥80% marginal coverage guarantees across all hours of the day. (#64)
- **RegimePredictor WARNING threshold** (`clustering.py`) — `RegimePredictor.train()` now runs TimeSeriesSplit CV alongside OOB scoring; the WARNING threshold uses TSCV mean (forward-generalisation measure) instead of OOB accuracy, which overestimates performance on time-series data. (#65)
- **`find_optimal_k()` homogeneous bail-out** (`clustering.py`) — bails out to `k_lo` immediately when inertia range < 1e-6 (homogeneous daily load), preventing degenerate elbow selection and logging a WARNING with diagnostic context. (#66)
- **Regime label forward-fill in prediction path** (`model.py`) — prediction path now forward-fills regime labels (matching training semantics) instead of using `dict.get(-1)`, which incorrectly dropped gap days at forecast boundaries to zero. (#67)
- **EWMA temperature reset at data gaps** (`model.py`) — `temp_ewma_24h` / `temp_ewma_72h` reset at weather data gaps > 2h by inserting NaN sentinels before `.ewm()`, preventing stale temperature from bleeding across API outages. Logs WARNING with gap count when triggered. (#69)
- **Sub-sensor quality label** (`model.py`) — demotes from `"good"` to `"fair"` when `energy_cov > 0.5` (high cycle variability overrides high sample count); `energy_cov` now stored in signature dict for observability. (#71)
- **`get_scenario` schedule validation** (`energy_forecast.py`) — service now validates schedule keys against known appliance prefixes and HH:MM format; unknown or malformed entries are dropped with WARNING logs. (#72)

### Changed
- **`find_optimal_k()` docstring** expanded to document all algorithm steps: inertia normalisation to [0,1], homogeneous bail-out, 3-point smoothing, 10% d2 tolerance band, and OOB/TSCV informational-only note. (#80)
- **Physics feature scaling constants** (`model.py`) — documented in inline comment block explaining empirical basis and order-of-magnitude normalisation rationale. (#70)
- **Outlier guard** (`clustering.py`) — days with more than 6 hours of missing data are excluded from the auto-K training set (threshold: ≥18 hours present).
- **Inertia normalisation and smoothing** (`clustering.py`) — raw KMeans inertias normalised to [0,1] and passed through a 3-point rolling average before elbow detection, making second-derivative scores comparable across runs with different data volumes.
- **Interpolation tolerance** (`clustering.py`) — raised to 6 h/day (`limit=6`), capping gap-fill at 6 consecutive missing hours per day.

### Tests
- 539 passing (up from 474 in v0.10.0; +65 new tests covering EV day exclusion, OOB tie-breaking, elbow selection, homogeneous bail-out, NaN crash regressions, scenario key validation, weather network errors, training edge cases, and clustering pickle corruption recovery).

---

## [0.10.0] — 2026-04-17

v0.10.0 transforms the forecaster from a weather-correlated statistical model into a
physics-aware, scenario-capable energy planning engine. Four new stages add a passive-house
baseline mode, intent-driven thermal and DHW modelling from climate entity setpoints,
automated appliance load signature discovery, and a what-if scenario API — so the Energy
Manager can ask "what happens if the dishwasher runs at 14:00?" and get a delta-annotated
48-hour forecast in a single service call. A physics feature pack rounds out the release
with solar-compensated thermal pressure, wind-driven infiltration load, heat-pump defrost
risk, and building thermal time-constant calibration — expressed in physical units for
climate-agnostic generalisation. 474 tests; confirmed stable on Home Assistant 2026-04-17.

### Added
- **Stage 1: Passive House Baseline mode** — new `baseline_mode` config flag (default `false`).
  When enabled, all controllable `sub_energy_sensors` are subtracted from the training target,
  keeping appliance noise out of the baseline model so `predict_scenario()` deltas are meaningful.
  Also wires `presence_sensors` config end-to-end into the hourly update and retrain cycle.
- **Stage 2: Intent-Driven Thermal & DHW Modeling** — `fetch_climate_history()` reads setpoint
  and current temperature from HA `climate` entities; `fetch_generic_sensor_history()` reads a
  DHW buffer sensor. Two new model features: `thermal_pressure` (mean setpoint − current-temp
  across configured rooms) and `dhw_pressure` (heat-loss urgency score). Config keys:
  `climate_entities`, `dhw_buffer_sensor`, `heating_system_active_entity`.
- **Stage 3: Automated Load Signature Discovery** — `_learn_appliance_signatures()` scans
  sub-sensor histories for run cycles, computes per-appliance average hourly energy profiles,
  and persists them to `models/appliance_signatures.json`. Supports adaptive cycle windows,
  demand-surge detection for always-on devices, outlier rejection, duration clustering (short/long),
  CoV-based reliability labels, and program-type sensor grouping (per-program profiles stored
  under `sig["programs"][<label>]`).
- **Stage 4: Scenario Modeling & What-If API** — `_composite_forecast()` overlays learned
  appliance profiles onto a 48-hour baseline. `predict_scenario()` returns
  `[timestamp, predicted_kwh, delta_kwh]`. AppDaemon service `energy_forecast/get_scenario`
  fires `energy_forecast_scenario_result` with the full composite; optional `publish=True`
  writes `sensor.energy_forecast_scenario_today/tomorrow/delta_today` and 8 block sensors.
- **Physics feature pack** (`apps/energy_forecast/model.py`, `weather.py`):
  - `humidity` — fetched from Open-Meteo `relativehumidity_2m`; defaults to 70 % when absent (#55).
  - `thermal_pressure_net` — thermal pressure reduced by `weighted_solar_gain`; captures solar
    gain offsetting heat deficit before the heat pump acts (#56).
  - `infiltration_pressure` — wind × thermal gradient interaction term; infiltration load driven
    by both wind speed and indoor–outdoor delta-T (#57).
  - `defrost_risk` — humidity-scaled Gaussian centred at +2 °C; proxy for heat-pump defrost
    cycles that spike power draw (#58).
  - SHAP labels added for all four physics features.
- **Thermal time-constant calibration (τ)** — `_calibrate_tau()` fits log-linear OLS on
  passive-cooling windows (confirmed heating-off periods) to estimate the building time constant.
  Safeguards: daytime exclusion (09:00–15:00), solar radiation mask (>150 W/m²), EMA smoothing
  when estimate changes >50 %. τ persisted in `meta.pkl`; skipped gracefully when
  `heating_system_active_entity` is not configured.
- **RC-ODE indoor temperature projection** — `_project_indoor_temps()` integrates the RC
  heat-balance ODE (Euler forward) to project indoor temperatures for all 48 forecast hours,
  eliminating the zero-fill problem where `thermal_pressure` defaulted to 0 beyond hour 2.
- **Area-weighted thermal pressure** — rooms weighted by floor area via `climate_room_areas`
  config (m² per entity); defaults to 15 m². Secondary features: `thermal_pressure_max`,
  `thermal_pressure_std`. `thermal_pressure_cop` divides heat debt by COP estimate to express
  urgency in electrical terms. `weighted_solar_gain` scales direct radiation by a half-cosine
  window (09:00–17:00, peak 13:00).
- **Program-type sensor support** — sub-sensor CSVs persist a `program` column (LVFC label).
  `_resolve_programs_for_series()` includes a 1-hour forward-lookup pass for late-firing sensors.
  Forward-lookup tolerance widened to 2 hours. `program_type_sensor` config key per sub-sensor.
- **`baseline_included_sensors`** — list of entity IDs to keep in the baseline model target when
  `baseline_mode: true`; heating/DHW can remain in the model while schedulable appliances are
  subtracted.
- **Timezone generalization** — `timezone` apps.yaml key fully wired (was silently ignored);
  all hardcoded `"Europe/Zurich"` strings replaced with `self._timezone`.
- **`holiday_country`** config key (ISO 3166-1 alpha-2, default `CH`); propagated through
  `train()` → `_engineer_features()` → `_add_holiday_feature()`.
- **`DEFAULT_TAU = 12.0 h`** in `const.py` — better residential prior for the RC-ODE before
  calibration data is available (was 24 h).
- **4 new dashboard cards** in `dashboard/`: `MAE_minigraph.yaml`,
  `forecast-over-time_minigraph.yaml`, `overview_today-tomorrow-3h.yaml`, `shap-narrative.yaml`.

### Fixed
- **Logging consistency** — all modules (`energy_forecast.py`, `energy_history_backfill.py`,
  `ha_data.py`, `model.py`, `weather.py`) now route through AppDaemon's per-app logger by
  wiring `self.logger` into the module-level `_LOGGER` in `initialize()` and patching the same
  logger into sub-module globals. Ensures all entries appear under the `energy_forecast`
  AppDaemon app category.
- **pandas 3.x dtype coercion** — `_merge_frames()` coerces the value column back to `float64`
  after `pd.concat()`; pandas 3.0.2 promoted to `object` dtype even on empty DataFrames,
  causing LightGBM to reject the feature matrix.
- **Sub-sensor dtype error** — `fetch_recent_sub_sensor` / `fetch_sub_sensor_history`: fixed
  `merge_asof` `Incompatible merge dtype` error when raw HA fetch returns empty data and
  `program_entity_id` is configured; empty fallback DataFrames now use explicit `dtype=` per column.
- **τ calibration data pipeline** — `_fetch_history()` now maps `"on"` → `1.0` / `"off"` → `0.0`
  before `float()`, fixing silent empty returns for `input_boolean` entities. `_update_sensors()`
  incrementally caches `heating_active` each prediction cycle. Passive-cooling windows trimmed at
  first ΔT ≤ 0 or rising delta; prefix-trim replaced with full sub-sequence scan to capture
  evening cooling windows.
- **Concurrency** — `_update_cb` no longer acquires the training lock; hourly sensor updates
  always run against the last-good model during a background retrain, eliminating the
  ~60-second sensor-silent window.
- **CSV tail read** — `fetch_recent_energy()` uses `deque(maxlen=400)`: O(400) memory instead
  of O(all rows) per hourly call.
- **Rolling MAE persistence** — `pred_history.json` is loaded at startup with 30-day pruning,
  eliminating the ~24-hour recovery period of high-volatility relative MAE after AppDaemon restart.
- **MQTT NaN guard** — relative MAE published safely when mean consumption is zero or undefined.
- **UID slicing robustness** — topic splitting validates segment count before slicing; malformed
  UIDs logged at DEBUG and dropped cleanly.
- Replaced deprecated `datetime.utcnow()` with `datetime.now(timezone.utc)` throughout.
- Eliminated pandas `PerformanceWarning` in lag column accumulation loops.
- Retrain exception handler logs full traceback for diagnosability.
- Replaced three broad `except Exception` clauses with narrower exception types.

### Tests
- 474 passing (up from 325 in v0.9.0; +149 new tests covering all new features, regression
  cases, and edge conditions).

----

## [0.9.1-alpha] — 2026-04-07

### Added
- `apps/energy_forecast/energy_forecast.py` — relative MAE sensors (`mae_7d_pct`, `mae_30d_pct`) express rolling MAE as a percentage of mean consumption, providing a normalized accuracy metric independent of consumption scale. Useful for comparing forecast accuracy across seasons (heating/cooling) and across households. Implements same persistence logic as absolute MAE sensors.
- `apps/energy_forecast/shap_analysis.py` — SHAP narrative attribute (`explanation`) on `sensor.energy_forecast_shap` provides a human-readable "Why today?" summary via SHAP `force_plot` interpretation. Formats feature contributions (base value + top N positive/negative pushes) in a single-line narrative, published as an entity attribute for display in automations/notifications.

### Fixed
- `apps/energy_forecast/energy_forecast.py` — rolling MAE sensors (`mae_7d`, `mae_30d`) now remain stable across AppDaemon restarts. Root cause was loss of `_pred_history` and `_actuals_history` dicts on restart, causing ~24h recovery period with very low `n_pairs` and high volatility. Implemented JSON persistence layer: `_load_pred_history()` reads `pred_history.json` at startup (with 30-day pruning), `_save_pred_history()` atomically writes JSON after each forecast cycle. Includes 7 new tests covering roundtrip, pruning, keep-first semantics, error handling, and atomic writes.
- `apps/energy_forecast/mqtt_mixin.py` — relative MAE percentages are now safely published even when mean consumption is zero or undefined (e.g., first day of month). Prevents NaN/inf from propagating to MQTT and breaking Lovelace graphs. Explicitly sets value to 0.0 and logs WARNING.
- `apps/energy_forecast/mqtt_mixin.py` — topic splitting for sub-entity UID extraction was fragile to extra colons or missing segments. Replaced naive `split(':')[X]` with robust parsing that validates segment count before slicing and logs DEBUG for dropped malformed UIDs.

---

## [0.9.0] — 2026-04-10

Promoted from `dev` → `main`. First stable release with thermal modelling, occupancy, and rolling MAE persistence.

### Summary
- Thermal modelling features (#49–#52): `temp_ewma_24h/72h`, `heating_deg_sum_24h/168h`, `temp_delta_1h/24h`, `temp_lag_24h/168h`
- Occupancy feature (#21): `people_home` integer count via `presence_sensors`
- Relative MAE sensors (`mae_7d_pct`, `mae_30d_pct`) — normalized accuracy independent of consumption scale
- SHAP narrative attribute (`shap_narrative`) on `sensor.energy_forecast_today`
- Rolling MAE persistence via `pred_history.json` — survives AppDaemon restarts
- MQTT NaN guard for relative MAE and UID-slicing hardening

See [[0.9.1-alpha]] and [[0.9.0-alpha]] for detailed per-change descriptions.

---

## [0.9.0-alpha] — 2026-04-02

### Added
- **Thermal modeling features** (`model.py`): eight new engineered features improve heating season
  accuracy by capturing thermal inertia, outdoor temperature trends, and lagged temperature effects:
  `temp_ewma_24h`, `temp_ewma_72h` (exponential weighted moving averages),
  `heating_deg_sum_24h`, `heating_deg_sum_168h` (heating degree sums below 15°C base),
  `temp_delta_1h`, `temp_delta_24h` (short/medium-term deltas),
  `temp_lag_24h`, `temp_lag_168h` (multi-day temperature lags). Documented in #49–#52.
- **Occupancy sensor** (`model.py`): new optional `people_home` feature counts number of people
  present using Home Assistant `person` or `device_tracker` entities (configurable via
  `presence_sensors` in `apps.yaml`). Enables occupancy-correlated consumption patterns (lighting,
  HVAC, cooking). Documented in #21.

### Tests
- 307 tests passing (7 new tests covering thermal features, occupancy sensor, and feature
  engineering edge cases).

### Known Issues
- **SolarEdge entity lookup warnings** (out of scope): entity ID resolution errors for SolarEdge
  sensors originate from `ha-energy-manager` config and do not affect forecast operation.
- **SRG-SSR API 429 error** (observation): one rate-limit error logged during testing despite
  geolocation caching (v0.8.1). Cache verification and monitoring ongoing.

---

## [0.8.1] — 2026-04-01

### Fixed
- **SRG-SSR API quota over-consumption** (`weather.py`): geolocation lookups are now cached at
  module scope (aux storage alongside OAuth token), reducing daily API quota from ~48 calls
  (uncached) to ~24 calls (cached). Fixes repeated 429 rate-limit errors during normal operation
  and aligns with Freemium tier cap (50 calls/day). Includes 1 regression test.

### Tests
- `test_srg_geolocation_caching`: verifies that repeated calls to `_get_srg_geo_id` reuse the
  cached `geo_id` instead of making duplicate API requests.

---

## [0.8.0] — 2026-03-31

### Fixed
- **Temperature sensor blending bias-fade** (`model.py`): the 6-hour outdoor sensor blend now uses
  bias-fade semantics (`temp = forecast[h] + bias * (1 - alpha)`) instead of linear interpolation,
  preserving the forecast's temperature trajectory while smoothly fading the current sensor offset.
  This prevents loss of forecast warming/cooling signals in the blend zone.

### Added
- **Model versioning** (`model.py`, `energy_forecast.py`): before overwriting model files each
  weekly retrain, the previous snapshot is archived to `models/archive/<timestamp>/`. Configurable
  via `model_archive_count` (default 3); set to 0 to disable. Roll back by firing HA event
  `energy_forecast_rollback_model` — sensors update automatically. Includes 6 unit tests
  (`TestModelVersioning`).
- **CSV health checks** (`ha_data.py`): `validate_energy_cache()` runs after every weekly
  retrain merge and logs WARNINGs for: non-monotonic timestamps, gaps > 2 h (with DST note),
  and out-of-range `gross_kwh` values that survived the spike filter. Never raises. Includes 7 unit
  tests + 1 integration test (`TestValidateEnergyCache`, `TestValidateCacheIntegration`).
- **Solar PV + battery target correction** (`energy_forecast.py`): four new optional config keys
  (`solar_production_sensor`, `grid_export_sensor`, `battery_charge_sensor`,
  `battery_discharge_sensor`) allow the training target to be corrected from raw grid import
  to true household consumption:
  `total_consumption = grid_import − grid_export + solar_production − battery_charge + battery_discharge`.
  All sensors must be cumulative kWh entities (`state_class: total_increasing`). Any subset of
  the four sensors can be configured independently; no hardware is required to merge the branch.
  Documented in `apps.yaml.example` with SolarEdge Modbus Multi and Enphase Envoy examples.
  Includes 9 unit tests for `_apply_target_correction`.

### Tests
- `TestBuildPredictionTempDf`: 7 new tests covering temperature blending zones (full-trust, blend,
  forecast), trajectory preservation, bias fade semantics, and fallback behavior.
- `TestModelVersioning`: 6 tests covering model archive creation, rollback, and pruning.
- `TestValidateEnergyCache` + `TestValidateCacheIntegration`: 8 tests for CSV health validation.
- `TestApplyTargetCorrection`: 9 tests for solar/battery target correction logic.

---

## [0.7.2] — 2026-03-27

### Fixed
- **Sub-sensor `object` dtype crash** (`model.py`): sub-sensor reindex now wrapped in
  `pd.to_numeric(..., errors='coerce')` so sensors with mostly-NaN history (e.g. tumbler)
  produce `float64` lag columns instead of `object`, unblocking LightGBM retraining.
- **SRG mixed-timezone error at DST boundary** (`weather.py`): `ValueError` from
  mixed-offset SRG timestamps (spring-forward +01:00/+02:00 mix) is now caught and
  re-parsed with `utc=True`; existing naive-timestamp path preserved.

### Tests
- `test_mixed_offset_srg_timestamps_do_not_raise`: covers the spring-forward timestamp
  mix that triggered the live error.

### Docs
- **README.md `init_commands` section**: expanded with Alpine/armv7 context, pip cache
  note, and corrected formatting.

---

## [0.7.1] — 2026-03-24

### Fixed
- **404 DELETE spam on startup** (`energy_forecast.py`): `_cleanup_legacy_states` now guards
  each `remove_entity` call with `entity_exists`, eliminating ~30 `[404] HTTP DELETE: Not Found`
  log errors on fresh installs where legacy entities were never created (fixes #47).
- **Anomaly binary sensor attributes missing in MQTT mode** (`energy_forecast.py`): `_publish`
  now publishes the four anomaly attributes (`residual_kwh`, `residual_std_kwh`,
  `sigma_threshold`, `n_pairs`) to a dedicated `binary_sensor/.../attributes` MQTT topic.
  Discovery payload for `energy_forecast_unusual_consumption` now includes
  `json_attributes_topic`. State topic path corrected from `sensor/` to `binary_sensor/`.
- **`_mqtt_publish_sensor_attributes` category param**: method now accepts `category`
  (default `"sensor"`) so it can be routed to `binary_sensor/` paths.

### Added
- **Dashboard card — anomaly detection** (`dashboard/anomaly-detection.yaml`): standalone
  vertical-stack with mushroom state card + conditional attribute detail (expands when ON).
- **Dashboard card — SHAP feature importance** (`dashboard/shap-importance.yaml`): native
  Lovelace markdown card with Jinja2 template; no custom card dependency.
- **`dashboard/dashboard.yaml`**: anomaly mushroom card inserted after MAE mini-graph card.

### Tests
- `test_publish_mqtt_mode`: extended to verify anomaly attributes topic and payload keys.
- `test_mqtt_discovery_includes_anomaly_sensor`: extended to verify `json_attributes_topic`
  is present in the binary sensor discovery config payload.

### Docs
- **`assets/` folder**: logo (light + dark), icon (light + dark), and two dashboard screenshots
  added to the repository.
- **README.md**: project logo at top (dark-mode aware via `<picture>`), version badge updated
  to v0.7.1, new **Dashboard** section with side-by-side screenshots of the forecast overview
  card and the SHAP feature importance table.

---

## [0.7.0] — 2026-03-23

### Fixed
- **`_load_interval_correction` stale-value bug** (`model.py`): `_interval_correction` is now
  reset to `0.0` before attempting to parse the JSON file, so a corrupted or unreadable file
  can never leave a stale value from a previous run in place.  `json.JSONDecodeError` added
  explicitly to the except tuple (it is a `ValueError` subclass, so behaviour is unchanged,
  but intent is clearer).
- **SHAP summary early-day fallback** (`model.py`): `shap_summary` now falls back to all 48
  prediction rows when fewer than 3 rows match today's date slice (previously fell back only
  when zero rows matched, producing a misleading 1-hour average late in the day).

### Tests
- `TestPredictIntervals::test_calibrated_intervals_wider_than_raw`: added `assert m._log_transform`
  guard so the interval-widening assertion cannot pass vacuously if log-transform is disabled.
- `TestAwayFeature::test_predict_with_away_series`: rewritten to verify `is_away` propagation
  at the feature-matrix level via `_prepare_prediction_X`, proving a regression that silently
  ignores `away_series` would be caught.



### Added
- **Quantile interval calibration (CQR)** (`model.py`): prediction intervals (10th–90th percentile)
  are now calibrated via split conformal prediction (Conformalized Quantile Regression).  The last
  15% of training rows (≥ 20) are held out as a calibration split; q10/q90 are trained on the
  remaining 85%.  A conformity score `max(q10(x)−y, y−q90(x))` is computed in log-space for each
  calibration row, and the empirical `⌈(n+1)·0.8⌉/n` quantile (`q_hat`) is applied as a symmetric
  additive correction before `expm1` at predict time.  This gives ≥80% marginal coverage on
  held-out data.  `q_hat` is persisted to `energy_model_interval_correction.json` and reloaded on
  startup.  A log line `CQR correction: q_hat=<value> (cal_n=<N>)` is emitted after every retrain.
- **SHAP feature importance (#42)** (`model.py`, `energy_forecast.py`): the top-N driving features
  behind each prediction are exposed as a `shap_top_features` attribute on
  `sensor.energy_forecast_today`.  LightGBM uses native TreeSHAP (`pred_contrib=True`) for
  per-prediction values; sklearn GBR falls back to global `feature_importances_`.  Features are
  ranked by mean absolute contribution over today's prediction slice and returned as a
  `{feature_name: importance}` dict (descending).  New config key: `shap_top_n` (int ≥ 0,
  default 5; set to 0 to disable).  MQTT Discovery mode publishes attributes via
  `json_attributes_topic` on the `energy_forecast_today` discovery payload.
- **Anomaly detection sensor (#39)** (`energy_forecast.py`): new binary sensor
  `binary_sensor.energy_forecast_unusual_consumption` fires when the latest actual consumption
  deviates more than `anomaly_sigma_threshold` (default 3.0) standard deviations from the stored
  day-ahead prediction.  State is `off` during cold-start (< 10 matched pairs).  Attributes:
  `residual_kwh`, `residual_std_kwh`, `sigma_threshold`, `n_pairs`.  Published in both set_state
  and MQTT Discovery modes (`binary_sensor/<uid>/config` topic).  New config key:
  `anomaly_sigma_threshold` (float > 0, default 3.0, validated at startup).
- **Rolling MAE sensors (#41)** (`energy_forecast.py`): two new sensors track live forecast accuracy
  over a rolling window using stored prediction-vs-actual pairs:
  - `sensor.energy_forecast_mae_7d` — mean absolute error over the last 7 days (n_pairs attribute)
  - `sensor.energy_forecast_mae_30d` — mean absolute error over the last 30 days (n_pairs attribute)
  Both sensors are published in set_state and MQTT Discovery modes; state is `"0.0"` until enough
  history accumulates (~15 days to fill the 30d window).  The `_pred_history` prune window is
  extended from 7 to 30 days to support the longer sensor.  Adaptive retrain behaviour is unchanged.
- **Vacation / away flag (#25)** (`model.py`, `ha_data.py`, `energy_forecast.py`): new binary
  `is_away` feature lets the model learn lower consumption during vacations and predict accordingly.
  Two optional config keys: `away_mode_entity` (e.g. `input_boolean.vacation_mode`) and
  `away_return_entity` (e.g. `input_datetime.vacation_return`).  Both are independent and fully
  backward-compatible — when unconfigured `is_away` is 0 everywhere.
  - Training: 30-day state history of `away_mode_entity` is fetched via `fetch_boolean_entity_history`
    and joined to the training DataFrame as hourly `is_away` flags.
  - Prediction: `_build_away_prediction_series` projects `is_away` across the 48-hour window;
    if `away_return_entity` holds a future datetime, `is_away` flips to 0 at the return hour.

---

## [0.6.0] — 2026-03-23

### Breaking Changes
- **MQTT Discovery changes all sensor entity IDs.** Enabling `mqtt_discovery: true` creates entities under the device "HA Energy Forecast" with IDs in the form `sensor.ha_energy_forecast_<unique_id>` (e.g. `sensor.ha_energy_forecast_energy_forecast_today`). The previous `set_state()` IDs (`sensor.energy_forecast_*`) are removed by `_cleanup_legacy_states()` on startup. **Update all automations, dashboards, and template sensors before enabling MQTT Discovery.**

### Fixed
- **Doubled "Energy Forecast" prefix in MQTT Discovery sensor names** (`energy_forecast.py`): HA
  prepends the device name ("HA Energy Forecast") to the sensor `name` field, so names like
  `"Energy Forecast Model MAE"` were displayed as `"HA Energy Forecast Energy Forecast Model MAE"`.
  Discovery `name` values are now short labels (`"Model MAE"`, `"Today"`, `"Setup Status"`, etc.);
  `set_state()` paths are unchanged as they have no device grouping.
- **Doubled sensors after enabling MQTT Discovery** (`energy_forecast.py`): on startup when
  `mqtt_discovery=True`, `_cleanup_legacy_states()` now calls `remove_entity()` for every
  entity_id previously created by the `set_state` path.  Ghost entities from a prior
  `mqtt_discovery=False` run are removed without requiring an HA restart.
- **MQTT publish broken on HASS apps** (`energy_forecast.py`): replaced `self.mqtt_publish()` (only
  available on MQTT-namespace apps) with `self.call_service("mqtt/publish", ...)`, which works from
  any AppDaemon HASS app.  Discovery, state, and availability publishes now succeed at startup and
  after retraining.
- **numpy 2.x retraining error** (`model.py`): `np.log1p` on object-dtype arrays (Python floats)
  raised `"loop of ufunc does not support argument 0 of type float"` on numpy 2.x.
  Fix: `df["gross_kwh"].to_numpy(dtype=float)` forces float64 before the log transform.

### Added
- **MQTT Discovery (#37)** (`energy_forecast.py`): opt-in entity registration via MQTT Discovery.
  Set `mqtt_discovery: true` in `apps.yaml` to register all ~29 sensors in the HA entity registry,
  enabling area assignment and labels.  Requires the AppDaemon MQTT plugin and a running MQTT broker.
  Config keys: `mqtt_discovery` (default `false`), `mqtt_namespace` (default `mqtt`),
  `mqtt_discovery_prefix` (default `homeassistant`).  All sensors grouped under a single
  `HA Energy Forecast` device.  Prediction interval sensors (`*_low`/`*_high`) are registered
  lazily on the first update cycle where quantile models exist.  Availability topic publishes
  `"online"` at startup and `"offline"` on AppDaemon shutdown.  Existing `set_state()` behaviour
  is unchanged when `mqtt_discovery: false`.

### Changed
- README: added MQTT Discovery section (prerequisites, `appdaemon.yaml` snippet, `apps.yaml` example, sensor count table, availability behaviour, revert instructions); added `mqtt_discovery` / `mqtt_namespace` / `mqtt_discovery_prefix` to parameter reference; updated Published sensors intro and Features bullet; added Contents entry

### Fixed
- Align hourly sensor updates to XX:01:00 wall-clock time using `run_hourly`; eliminates startup-time drift
- Downgrade prediction-time sub-sensor NaN log from WARNING to DEBUG; training-time WARNING (weekly) is sufficient

---

## [0.5.2] — 2026-03-20

### Fixed
- **pandas 3.x mixed-format timestamp parse failure** (`ha_data.py`): all four CSV-cache
  `pd.to_datetime()` calls now pass `format="mixed"`, preventing a `ValueError` when a
  date-only midnight entry (e.g. `"2026-03-20"`) appeared alongside full datetime strings
  in `energy_history.csv`.  Without this fix every hourly update after midnight ran with
  `recent_actuals = None`, degrading all lag/rolling features to training medians for the
  rest of the day.  The inner `except` clauses at each load site also widen to include
  `ValueError` so any future parse error degrades gracefully (empty cache, WARNING logged)
  rather than silently losing lag features.

### Added
- **MDI icons on all published sensors** (`energy_forecast.py`): every `set_state()` call
  now carries a `"unique_id"` attribute (stable identifier = entity_id minus `sensor.` prefix,
  reserved for future MQTT Discovery integration) and an `"icon"` attribute.  Icons:
  `mdi:lightning-bolt` (forecast totals + unavailable placeholders), `mdi:arrow-down-bold` /
  `mdi:arrow-up-bold` (prediction interval low/high), `mdi:calendar-clock` (3-hour block
  sensors), `mdi:car-electric` (EV sensors), `mdi:chart-bell-curve-cumulative` (model MAE).

  **Note:** AppDaemon's `set_state()` writes to HA's state machine only; it does not register
  entities in the entity registry.  Area assignment and labels require MQTT Discovery (roadmap
  item #37).

---

## [0.5.1] — 2026-03-19

### Fixed
- **Adaptive retrain cooldown timezone** (`energy_forecast.py`, H1): `_maybe_adaptive_retrain`
  now uses `pd.Timestamp.now("Europe/Zurich").tz_localize(None)` instead of `datetime.now()`
  (system local time), preventing the 24-hour cooldown from firing ±2 h early/late on
  UTC-based Docker/HA systems and across DST transitions.
- **Duplicate numpy import** (`energy_forecast.py`, H2): removed redundant `import numpy as np`
  inside the EV block of `_aggregate`; numpy was already imported at the top of the method.
- **CSV header TOCTOU race** (`ha_data.py`, H3): `stat()` + `to_csv(mode="a")` are now
  wrapped in a single `except OSError` block, preventing a potential race where another
  process deletes/truncates the file between the stat check and the write.
- **Sub-sensor merge deduplication** (`ha_data.py`, H4): both `fetch_sub_sensor_history` and
  `fetch_recent_sub_sensor` now use the shared `_merge_sub_sensor_frames` helper (backed by
  `_merge_energy_frames`) instead of duplicated inline `pd.concat/drop_duplicates` chains.
- **Missing cloud/radiation defaults** (`weather.py`, M2): absent `cloud_cover` / `direct_radiation`
  keys now fall back to `[np.nan]` instead of `[0]`; `0` was interpreted as "perfectly clear sky"
  and biased training. NaN triggers the safety-net median fill in `_engineer_features`.
- **SRG OAuth token cached** (`weather.py`, M1): token is now reused for 55 minutes, reducing
  SRG token-endpoint calls from 24+/day to ~1/day and removing silent Open-Meteo fallbacks
  caused by rate-limit errors.

### Added
- **Sunshine clamp + warning** (`weather.py`, M4): `_parse_sunshine_min` helper converts
  sunshine_duration (seconds → minutes) and clamps values > 60 min/h with a WARNING log.
- **Column guard in `_supplement_from_open_meteo`** (`weather.py`, M3): if Open-Meteo omits
  `cloud_cover_pct`/`direct_radiation_wm2` (API schema drift), the function logs a WARNING
  and returns the SRG DataFrame unchanged instead of raising `KeyError`.
- **No-lag WARNING** (`model.py`, M7): logs a WARNING when all autoregressive lags are
  skipped (history too short for even `lag_1h`), making it visible that the model is
  training without its core predictive features.
- **EV config in apps.yaml.example** (C3): `ev_charging_threshold_kwh` and `ev_charger_kw`
  are now documented with default values in the config template.

### Changed
- `_check_setup` exception narrowed from `except Exception` to
  `except (AttributeError, TypeError, RuntimeError)` (`energy_forecast.py`, L3).
- Redundant `hasattr(col.dtype, "tz")` guards removed; idiomatic `col.dt.tz is not None`
  used directly at all four sites (`ha_data.py`, M8).
- `HOLDOUT_FRACTION` clarified with inline comment that it is the *training* fraction
  (`const.py`, L1).
- `conftest.py` hassapi stub comment expanded to explain the purpose.
- README features table rewritten to cover stages 2–5 additions; sub-sensor feature list
  updated to include `active_24h` and `runs_7d`; activation-threshold wording corrected.
- README Installation step numbering fixed (duplicate step 3 renumbered to 4/5).
- README Published Sensors: `sensor.energy_forecast_setup_status` documented in Model diagnostics table.
- README Sub-energy sensors: feature table expanded to show all four features (`lag_24h`, `lag_168h`, `active_24h`, `runs_7d`) with activation thresholds.
- README Parameter reference: deprecated `plz` parameter removed from table; replaced with a brief callout note.
- README Troubleshooting: MAE guidance reframed as a percentage of average hourly consumption rather than a fixed threshold.
- CHANGELOG version comparison links added for v0.4.0–v0.5.0; `[Unreleased]` pointer corrected to `v0.5.0...HEAD`.
- `apps.yaml.example`: `timezone` line annotated with a change hint for non-Swiss users.

---

## [0.5.0] — 2026-03-19

### Added
- **Setup checker sensor** (`energy_forecast.py`, #17): `_check_setup()` is called on
  `initialize()` and publishes `sensor.energy_forecast_setup_status` (state: `ok` or
  `missing_packages`).  The `missing_packages` attribute lists which pip packages failed
  to import, so users can diagnose install issues directly from HA Developer Tools without
  reading AppDaemon logs.

### Changed
- **CSV append-only writes** (`ha_data.py`, #19): `fetch_recent_energy` (hourly) now
  appends only genuinely new timestamps to the cache CSV instead of rewriting the entire
  file on every sensor update.  `fetch_energy_history` (weekly retrain) continues to do a
  full sort + dedup compaction rewrite, which also corrects any stale values that bypassed
  the append-only path.

---

## [0.4.5] — 2026-03-19

### Added
- **Per-hour-of-week NaN fill medians** (`model.py`, #31): during training, per-HOW
  (168-cell) medians are computed for all lag and rolling columns and stored as
  `feature_medians_by_how` in `meta.pkl`.  At predict time, NaN values in these columns
  are filled using the HOW-specific median for the matching `hour_of_week` slot, falling
  back to the global median when the HOW bucket is empty.  Backward compatible — old
  `meta.pkl` without this key silently defaults to global-median behaviour.

---

## [0.4.4] — 2026-03-19

### Added
- **`{prefix}_active_24h` binary flag** (`model.py`, #35): 1 when the sub-sensor had
  any non-zero reading in the 24h window before each training/prediction row, else 0.
  Provides a "was the appliance recently active?" signal for sparse sensors (~95% zero).
- **`{prefix}_runs_7d` rolling run count** (`model.py`, #36): count of appliance start
  events (0 → >0 transitions) in the past 168h during training.  At predict time the
  count is computed from recent actuals and held constant across the 48-hour horizon
  (future starts are unknown).  Helps the model distinguish heavy-use from idle periods.

---

## [0.4.3] — 2026-03-19

### Added
- **Day-of-year cyclical features** (`model.py`, #33): `doy_sin` and `doy_cos`
  (period 365) added to `_FEATURES_BASE` and `_engineer_features`.  Gives the model
  a smooth, continuous seasonal signal independent of month/season buckets.
- **`hours_ahead` horizon feature** (`model.py`, #34): set to 0 for all training rows
  (actuals) and overwritten with 0–47 in `_prepare_prediction_X` so the model can
  learn horizon-specific bias without distributional leakage.
- **`num_leaves` sweep** (`model.py`, #28): on the last CV fold (LightGBM only), values
  `[16, 31, 63]` are evaluated; the best is selected and used for the final model.
  Results are logged at INFO level.  Falls back to 31 on sklearn GBR.

---

## [0.4.2] — 2026-03-19

### Added
- **Short-horizon lag features** (`model.py`, #27): `lag_1h`, `lag_2h`, `lag_6h`, and
  `lag_12h` added to `LAG_HOURS`.  The existing dynamic-selection gate (`n_rows - lag ≥ 100`)
  activates each as history grows (lag_1h at 101 rows, lag_12h at 112).  At predict time
  only the first `L` future hours carry real lag values; later hours receive the training
  median, which is intentional — the model learns horizon-specific weighting.  Expected
  accuracy improvement is concentrated on hours 1–12 ahead.

---

## [0.4.1] — 2026-03-19

### Added
- **Feature importance logging** (`model.py`, #29): after every training run the top-10
  feature importances (by gain) are logged at INFO level for quick diagnostics.
- **CV fold std logging** (`model.py`, #30): the CV MAE log line now includes
  `mean ± std` across the three TimeSeriesSplit folds alongside the per-fold values.
- **EV threshold / charger_kw mismatch warning** (`energy_forecast.py`, #20):
  `_validate_config` now logs a WARNING when `ev_charging_threshold_kwh ≥ ev_charger_kw`,
  which would prevent any EV session from being detected.

### Changed
- **Holiday distance vectorisation** (`model.py`, #32): `days_to_next_holiday` and
  `days_since_last_holiday` are now computed via `np.searchsorted` on date ordinals
  instead of a per-row Python `bisect` + `.map()` call. Semantics are identical.

---

## [0.4.0] — 2026-03-19

### Fixed
- **NaN warning in `_add_sub_sensor_lags_training`** (`model.py`): mirrors the
  prediction-side check — logs WARNING when sub-sensor reindex introduces >50% NaN
  values, surfacing gap/alignment issues during training.

### Added
- **`sub_energy_sensors` config key** (`ha_data.py`, `model.py`, `energy_forecast.py`):
  Track hourly consumption of custom HA cumulative kWh sensors (e.g. heat pump,
  dishwasher) as `lag_24h` / `lag_168h` features to improve forecast accuracy.
  Sub-sensors must be `total_increasing` kWh meters; zero-kWh hours (appliance off)
  are preserved so lag features correctly return 0 instead of NaN during idle periods.
  All parameters are optional and default to `[]` — no behaviour change for existing
  deployments.

---

## [0.3.0] — 2026-03-13

### Fixed
- **Forecast weather features silently imputed from medians** (`energy_forecast.py`):
  `pd.to_datetime(forecast_df["timestamp"], utc=True)` reinterpreted tz-naive local
  timestamps as UTC, then `tz_convert("Europe/Zurich")` shifted them +1h. The weather
  merge in `_engineer_features` consequently found zero timestamp matches, causing all
  weather features to fall back to training-set medians on every sensor update.
  Replaced with `_strip_tz(forecast_df)` — a no-op for tz-naive input, correct for
  tz-aware. Pre-existing on the Open-Meteo path; also affected SRG after the fix below.
- **`_supplement_from_open_meteo` crash under pandas 3.x** (`weather.py`): SRG-SSR v2
  returns timestamps with UTC offset (e.g. `+01:00`). Comparing that tz-aware Series
  against tz-naive Open-Meteo timestamps raised `"Invalid comparison between
  dtype=datetime64[us] and Timestamp"`, crashing every sensor update. SRG timestamps
  are now stripped to naive Europe/Zurich before the comparison, consistent with the
  rest of the pipeline.
- **SRG-SSR API migrated to v2** (`weather.py`): v1 endpoint
  (`/forecasts/v1.0/weather/7day`) was decommissioned. Updated flow: resolve station
  via `GET /srf-meteo/v2/geolocations?latitude=...&longitude=...`, fetch forecast via
  `GET /srf-meteo/v2/forecastpoint/{id}`. Precipitation field renamed `PRP_MM` →
  `RRR_MM`; response structure changed from nested `forecast[].hours[]` to flat
  `hours[]`. Geolocation now uses lat/lon (not PLZ) to reliably match the registered
  Freemium station.
- **`_retrain_cb` / `_update_cb` crash on `RELOAD_ENERGY_MODEL` event**: Both
  callbacks now accept `(event_name=None, data=None, kwargs=None)` so they work when
  fired by `listen_event` (three positional args) as well as the scheduler (one arg).
- **EV charger power ignored in hourly lag features**: `_update_sensors` was passing
  the default 9.0 kW to `split_ev_charging` regardless of the configured
  `ev_charger_kw`, causing lag-feature drift for non-default charger powers.
- **EV kWh sensors reported threshold energy instead of charger energy**: `ev_today`
  / `ev_yesterday` now subtract `ev_charger_kw` (not `ev_charging_threshold_kwh`)
  from gross import, giving the correct net charger energy estimate.
- **`adaptive_retrain_threshold` accepts negative values at startup**: `_validate_config`
  now raises `ValueError` for values < 0; a negative threshold would have triggered
  retraining on every hourly update.
- **Open-Meteo sunshine hardcoded to zero**: `fetch_open_meteo` previously set
  `sunshine_min = 0` unconditionally, silently degrading forecasts for all
  installations without SRG-SSR credentials. `sunshine_duration` is now requested
  from the API and converted from seconds to minutes.
- **Rolling feature train/predict mismatch**: `rolling_mean_24h`, `rolling_mean_7d`,
  and `rolling_std_24h` were broadcast as a single scalar across all 48 prediction
  hours. These features now slide over an extended actuals + fill series with
  `shift(1)`, mirroring the training computation exactly.

### Changed
- **`_empty_weather_df`** now includes `cloud_cover_pct` and `direct_radiation_wm2`,
  matching the full column contract of the real weather fetchers.
- **`fetch_recent_energy`**: removed unused `hours: int = 6` parameter.
- **Dead URL constants** `METEOSWISS_URL`, `OPENMETEO_FORECAST_URL`,
  `OPENMETEO_ARCHIVE_URL` removed from `const.py` (never imported).
- **`is_public_holiday`** computation vectorised in `_add_holiday_feature`.
- **SRG-SSR fallback** now logged at WARNING so operators know forecast quality may
  be reduced when the SRG API is unavailable.
- **Lock contention** (skipped retrain / sensor-update cycles) now logged at DEBUG.

### Added
- **Prediction intervals**: quantile regression models (α=0.1, α=0.9) trained
  alongside the point-estimate model. Six new sensors:
  `sensor.energy_forecast_{next_3h,today,tomorrow}_{low,high}`. Today's bounds blend
  actuals for elapsed hours with quantile forecasts for remaining hours; the interval
  collapses to zero width for hours that have already passed.
- **Intra-day actuals blending**: `sensor.energy_forecast_today` and the
  `today_HH_HH` block sensors now substitute measured consumption for elapsed hours
  instead of relying on predictions alone.
- **Adaptive retraining**: each hourly update stores the 48h prediction (keep-first,
  preserving the ≈24h-ahead forecast). If live day-ahead MAE exceeds
  `adaptive_retrain_threshold × cv_MAE` with ≥ 24 matched pairs and a 24h cooldown
  has elapsed, an early retrain is triggered. Configure via `adaptive_retrain_threshold`
  in `apps.yaml` (default 2.0).
- **Log-transform target**: `gross_kwh` is `log1p`-transformed before training and
  `expm1`-inverted at prediction time, reducing the influence of high-energy outliers.
  MAE is still reported in kWh. Backward-compatible: existing pickles default to no
  transform until the next retrain.
- **LightGBM early stopping**: CV folds use `stopping_rounds=50`; `best_iteration_`
  from the last fold sets `n_estimators` for the final model.
- **Cantonal holidays**: configure `holiday_canton` (e.g. `"ZH"`, `"BE"`) in
  `apps.yaml`; invalid codes fall back to federal-only with a warning.
- **EV charging pattern feature**: `likely_ev_hour` binary feature marks
  `hour_of_week` slots where EV charging occurred in ≥ 15% of historical occurrences.
- **Cloud cover and direct radiation** (`cloud_cover_pct`, `direct_radiation_wm2`)
  added to archive fetcher, Open-Meteo forecast fetcher, and `_FEATURES_BASE`. SRG
  users receive these via `_supplement_from_open_meteo`.
- **`lag_72h`** autoregressive feature (same time 3 days ago); activates dynamically
  at ≥ 172 h of history.
- **Bridge-day proximity features**: `days_to_next_holiday` and
  `days_since_last_holiday` (integers, capped at 3; 0 on a holiday itself).
- **`fetch_open_meteo` `past_days=3`**: 72 h of measured history anchors
  `temp_rolling_3d` in real observations for both Open-Meteo and SRG users.
- `ROADMAP.md` — forecast accuracy improvement roadmap (15 items across 4 tiers)

---

## [0.2.1] — 2026-03-10

### Added
- `LICENSE` file (MIT)
- `ha_appdaemon_config.yaml` — ready-to-paste AppDaemon add-on dependency config
- `.gitignore` entries for model artifacts (`*.pkl`, `*.sha256`, `energy_history.csv`) and HA database files

### Changed
- README: consolidated `INSTALL.md` content (add-on install step, directory tree, entity ID tip); fixed Licence section to link to `LICENSE`

### Removed
- `INSTALL.md` — content merged into README

### Security
- Rewrote git history to remove SRG-SSR API credentials committed in early history

---

## [0.2.0] — 2026-03-10

### Added
- **Security**: SHA-256 integrity sidecars for model pickle files; integrity mismatch triggers warning and cold-start retrain
- **Correctness**: unified `_merge_energy_frames()` helper — HA data always wins on timestamp conflicts; `apps.yaml` config validation on startup; empty weather guard before model training
- **Observability**: specific exception types throughout (replacing bare `except Exception` in inner catches); ML engine logged at startup (`LightGBM` or `sklearn GBR`); warning when lag features contain NaN
- **Code quality**: all shared constants moved to `const.py` (single source of truth); type hints added; timezone fix (`Europe/Zurich` throughout); vectorised lag feature computation; config-driven cache path
- **DST hardening**: `_check_dst_duplicates()` detects fall-back duplicate timestamps after every merge and logs a warning; spring-forward gap filled by resample/ffill
- **Test suite**: 25 pytest tests covering merge semantics, HA/cache fetch integration, and DST edge cases — no live HA or AppDaemon required
- **README**: full installation, configuration, sensor reference, architecture, backfill, weather sources, EV detection, troubleshooting, and security notes

### Fixed
- SQL injection in `get_history` query (parameterised input)
- Fall-back to Open-Meteo when SRG-SSR forecast is unavailable was silently discarded; now logged as a warning

---

## [0.1.0] — 2026-03-09

### Added
- Initial AppDaemon app (`EnergyForecast`) publishing 48-hour hourly energy forecasts as HA sensor entities
- LightGBM model with automatic scikit-learn GBR fallback for platforms without a C compiler (e.g. armv7)
- Open-Meteo archive weather fetcher for training; SRG-SSR + Open-Meteo forecast fetcher for prediction
- Persistent CSV history cache — survives HA database purges
- EV charging detection: hours above threshold have fixed charger load subtracted before training; detected kWh published as separate sensors
- Live outdoor temperature sensor blending for near-term forecast hours
- Exponential sample weighting (`weight_halflife_days`, default 90 days)
- One-off SQLite backfill tool (`energy_history_backfill.py`) to import up to one year of HA recorder history
- `apps.yaml.example` configuration template

[Unreleased]: https://forgejo.walzen.me/martin/ha-energy-forecast/compare/v0.11.0...HEAD
[0.11.0]: https://forgejo.walzen.me/martin/ha-energy-forecast/compare/v0.10.0...v0.11.0
[0.10.0]: https://forgejo.walzen.me/martin/ha-energy-forecast/compare/v0.9.0...v0.10.0
[0.10.0-alpha]: https://forgejo.walzen.me/martin/ha-energy-forecast/compare/v0.9.0...v0.10.0-alpha
[0.9.1-alpha]: https://forgejo.walzen.me/martin/ha-energy-forecast/compare/v0.9.0-alpha...v0.9.1-alpha
[0.9.0]: https://forgejo.walzen.me/martin/ha-energy-forecast/compare/v0.8.1...v0.9.0
[0.9.0-alpha]: https://forgejo.walzen.me/martin/ha-energy-forecast/compare/v0.8.1...v0.9.0-alpha
[0.8.1]: https://forgejo.walzen.me/martin/ha-energy-forecast/compare/v0.8.0...v0.8.1
[0.8.0]: https://forgejo.walzen.me/martin/ha-energy-forecast/compare/v0.7.2...v0.8.0
[0.7.2]: https://forgejo.walzen.me/martin/ha-energy-forecast/compare/v0.7.1...v0.7.2
[0.7.1]: https://forgejo.walzen.me/martin/ha-energy-forecast/compare/v0.7.0...v0.7.1
[0.7.0]: https://forgejo.walzen.me/martin/ha-energy-forecast/compare/v0.6.0...v0.7.0
[0.6.0]: https://forgejo.walzen.me/martin/ha-energy-forecast/compare/v0.5.2...v0.6.0
[0.5.2]: https://forgejo.walzen.me/martin/ha-energy-forecast/compare/v0.5.1...v0.5.2
[0.5.1]: https://forgejo.walzen.me/martin/ha-energy-forecast/compare/v0.5.0...v0.5.1
[0.5.0]: https://forgejo.walzen.me/martin/ha-energy-forecast/compare/v0.4.5...v0.5.0
[0.4.5]: https://forgejo.walzen.me/martin/ha-energy-forecast/compare/v0.4.4...v0.4.5
[0.4.4]: https://forgejo.walzen.me/martin/ha-energy-forecast/compare/v0.4.3...v0.4.4
[0.4.3]: https://forgejo.walzen.me/martin/ha-energy-forecast/compare/v0.4.2...v0.4.3
[0.4.2]: https://forgejo.walzen.me/martin/ha-energy-forecast/compare/v0.4.1...v0.4.2
[0.4.1]: https://forgejo.walzen.me/martin/ha-energy-forecast/compare/v0.4.0...v0.4.1
[0.4.0]: https://forgejo.walzen.me/martin/ha-energy-forecast/compare/v0.3.0...v0.4.0
[0.3.0]: https://forgejo.walzen.me/martin/ha-energy-forecast/compare/v0.2.1...v0.3.0
[0.2.1]: https://forgejo.walzen.me/martin/ha-energy-forecast/compare/v0.2.0...v0.2.1
[0.2.0]: https://forgejo.walzen.me/martin/ha-energy-forecast/compare/v0.1.0...v0.2.0
[0.1.0]: https://forgejo.walzen.me/martin/ha-energy-forecast/releases/tag/v0.1.0
