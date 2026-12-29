<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/energy_forecast_logo_dark.png">
  <img alt="HA Energy Forecast" src="assets/energy_forecast_logo_light.png" height="60">
</picture>

*Know your electricity bill before the day begins.*

![Version](https://img.shields.io/badge/version-v0.12.2-blue)
 ![License](https://img.shields.io/badge/license-MIT-green) ![Tests](https://img.shields.io/badge/tests-2106%20passing-brightgreen) ![AppDaemon](https://img.shields.io/badge/AppDaemon-4.x-orange)

Plan EV charging, avoid bill surprises, and know your daily energy use before the day starts — using a two-stage machine-learning model trained on *your own* historical grid-import data and local weather. The system identifies your household's "daily regimes" (e.g. Workday vs. Home Office) to provide a stable baseline, then fine-tunes hourly predictions based on real-time weather and lags.

> **Note:** Designed for Home Assistant power users with a smart meter (`total_increasing` kWh sensor). Requires Home Assistant 2023.x+ and AppDaemon 4.x.

**What you get:**
- Trains entirely on *your* historical grid-import data — no generic model, no cloud dependency
- 48-hour hourly forecast updated every hour, with calibrated prediction intervals
- Anticipates heat-pump and DHW cycles from thermal pressure, outdoor temperature, and physics features
- Scenario "what-if" API: ask what happens if you run the dishwasher at 22:00

---

## Dashboard

| Forecast overview | SHAP feature importance |
|---|---|
| ![Forecast overview](assets/dashboard_overview.png) | ![SHAP feature importance](assets/dashboard_shap.png) |

The left card shows today/tomorrow forecasts with prediction-interval min/max and the live ApexCharts "Forecast vs. Real" graph. The right card shows the SHAP feature importance table (rendered via native Lovelace Jinja2 — no custom cards needed).

| What drives today's forecast | MAE & anomaly detection |
|---|---|
| ![What drives today's forecast](assets/dashboard_shap_narrative.png) | ![MAE and anomaly detection](assets/dashboard_mae_anomaly.png) |

Left: SHAP narrative card explaining the top drivers of today's forecast (e.g. "Mainly driven by: daily regime pattern; yesterday's same-hour consumption"). Right: rolling MAE sensors (model-reported, 30-day, 7-day) alongside the unusual consumption binary sensor.

Dashboard YAML is in `dashboard/`.

---

## Contents

- [Quick Start](#quick-start)
- [Features](#features)
- [Scenario / What-If API](#scenario--what-if-api)
- [Requirements](#requirements)
- [Installation](#installation)
- [Standalone Docker Deployment](#standalone-docker-deployment)
- [Configuration](#configuration)
- [Published sensors](#published-sensors)
- [How it works](#how-it-works)
- [Backfilling history](#backfilling-history)
- [Weather sources](#weather-sources)
- [EV charging detection](#ev-charging-detection)
- [Solar PV + battery](#solar-pv--battery)
- [Sub-energy sensors](#sub-energy-sensors)
- [Daily Regime Clustering](#daily-regime-clustering-optional)
- [Vacation / Away mode](#vacation--away-mode)
- [Occupancy / Presence](#occupancy--presence)
- [Baseline / Passive mode](#baseline--passive-mode)
- [Thermal & DHW modeling](#thermal--dhw-modeling)
- [Physics model (DHW and override modelling)](#physics-model--dhw-and-override-modelling-optional)
- [MQTT Discovery](#mqtt-discovery-optional)
- [Dashboard Setup](#dashboard-setup)
- [Troubleshooting](#troubleshooting)
- [Security notes](#security-notes)
- [Licence](#licence)

---

## Quick Start

These four steps get forecasts running. Skip MQTT Discovery, sub-sensors, and backfill for now — link to each is in the relevant section.

**Before you start:**
1. Find your `energy_sensor` entity ID: go to **Developer Tools → States**, filter by `energy` or `kwh`, and look for a sensor whose state increases continuously (never resets daily). Note the full entity ID.
2. Note your home's latitude and longitude in decimal degrees (e.g. from Google Maps).

**1. Install AppDaemon and configure dependencies.**
In HA go to **Settings → Add-ons → Add-on Store**, install **AppDaemon**, then paste the dependency block from [Requirements → AppDaemon add-on configuration](#appdaemon-add-on-configuration) into the add-on's Configuration tab and save.

> **Timing:** on AppDaemon add-on **v0.19.0+** (Debian-based), the first restart installs prebuilt wheels for every dependency — well under a minute, no compiling. On **Raspberry Pi (armv7)**, drop `lightgbm` from `python_packages` if it fails to install — the app falls back to scikit-learn automatically. (Pre-v0.19.0, Alpine-based add-ons compiled LightGBM from source on first restart, ~5–10 minutes — see [git history](https://github.com/m-zenker/ha-energy-forecast/commits/main/README.md) if you're still on an older add-on version.)

**2. Copy the app files** into your AppDaemon apps directory:
```
<config>/appdaemon/apps/
├── apps.yaml                    ← create in step 3
└── energy_forecast/
    ├── __init__.py
    ├── energy_forecast.py
    ├── ha_data.py
    ├── heating_season.py
    ├── model.py
    ├── physics.py
    ├── storage.py
    ├── history_units.py
    ├── units.py
    ├── clustering.py
    ├── weather.py
    ├── const.py
    └── requirements.txt
```
Copy the whole `apps/energy_forecast/` folder rather than picking files — `energy_forecast.py` imports its siblings unconditionally and fails to load if any is missing.

**3. Create `apps.yaml`** from the example and set the three required keys:
```bash
cp apps/apps.yaml.example /config/appdaemon/apps/apps.yaml
```
Open the file and fill in `energy_sensor`, `latitude`, and `longitude`. This file stays in place permanently — it is your live configuration.

**4. Restart AppDaemon.** Watch the log for:
```
HA Energy Forecast ready.
```
Within a minute, `sensor.energy_forecast_setup_status` will read `ok` and forecasts will begin publishing.

**Next steps:**
1. **Import dashboard cards** — YAML files are in `dashboard/`. See [Dashboard Setup](#dashboard-setup) for required custom cards.
2. **Run backfill if you have < 48 hours of history** — see [Backfilling history](#backfilling-history). New installs without backfill will not produce a forecast until enough data accumulates (≥ 48 hours of history, and ≥ 100 clean hourly rows before the first model trains).
3. **Wait 48 hours for the first stable forecast.** Accuracy improves significantly over 2–4 weeks as lag features activate and the model learns your household's weekly rhythm.

---

## Features

### Stage 1 — Core Forecasting
- **48-hour hourly forecast** — trained on your own consumption history, not generic averages
- **LightGBM with scikit-learn GBR fallback** — works on any hardware including armv7 Raspberry Pi (automatic fallback when no C compiler is available)
- **SHAP feature importance** — `shap_top_features` attribute and `shap_narrative` text on `sensor.energy_forecast_today` explain which inputs drove today's forecast
- **Anomaly detection** — `binary_sensor.energy_forecast_unusual_consumption` fires when actual usage deviates by more than σ from the day-ahead prediction
- **Live rolling MAE** — `sensor.energy_forecast_mae_7d` and `mae_30d` track real-world accuracy with calibrated 80% prediction intervals
- **High-resolution local weather** — SRG-SSR forecast (Switzerland) with automatic Open-Meteo fallback
- **EV charging detection** — EV sessions subtracted from the training signal; detected kWh published as separate sensors
- **Solar PV + battery support** — four optional sensors correct the training target to true household consumption
- **Exponential sample weighting** — recent data influences the model more than old data
- **Self-healing** — graceful fallbacks at every external dependency
- **Update notification** — once a day (09:00 local) the app compares its version with the latest GitHub release and raises a one-time persistent notification if a newer one exists; disable with `update_check_enabled: false`

### Stage 2 — Thermal & Occupancy
- **Thermal & DHW intent modeling** — climate setpoint/current-temperature delta (`thermal_pressure`) and DHW buffer temperature (`dhw_pressure`) let the model anticipate heat-pump and water-heater cycles before they start
- **Physics feature pack** — `infiltration_pressure` (wind × thermal gradient), `defrost_risk` (humidity-scaled heat-pump defrost proxy), `thermal_pressure_net` (pressure minus passive solar gain)
- **Thermal setpoint projection** — outdoor-temperature hysteresis projects heating on/off transitions across the full 48-hour window, eliminating step discontinuities in `thermal_pressure`
- **Occupancy detection** — optional `people_home` person-count feature improves accuracy during home/away transitions
- **Vacation / away mode** — `is_away` flag teaches the model lower holiday consumption

### Stage 3 — Appliance Learning
- **Appliance-level context** — optional `sub_energy_sensors` give the model lag, activity, and run-count features per appliance
- **ML appliance signatures** — learned per-appliance 4-hour energy profiles, used by the scenario API
- **Passive / Baseline mode** — strips controllable sub-sensor loads from the training target for cleaner baseline accuracy and meaningful scenario deltas

### Stage 4 — Scenario API & Regime Clustering
- **Scenario / What-If API** — ask "what if I run the dishwasher at 22:00?" without changing the live forecast; results fire an HA event and optionally publish dedicated sensors
- **Daily Regime Clustering** (optional) — clusters historical 24-hour profiles into typical patterns (e.g. Workday, Weekend, High-Heating) and predicts the most likely regime for tomorrow; provides the model with a stable `regime_kwh` prior
- **MQTT Discovery** (optional) — registers all sensors in the HA entity registry for area assignment, labels, and UI renaming

### Stage 5 — Physics model (DHW and override modelling)
- **Heating-buffer feature** — optional `heating_buffer_temp` feature from the heating buffer sensor; injected into LightGBM training only when sensor data is available (never a constant-zero column)
- **Automatic physics recalibration** — `train()` recalibrates the DHW/tank parameters when the stored calibration is stale; holdout cutoff matches the existing MAE holdout so training and calibration windows are consistent
- **Open-window anomaly down-weighting** — training hours flagged as single-hour open-window temperature shocks (detected from climate sensor data) are down-weighted to 0.5× their normal sample weight
- **On-demand recalibration service** — `energy_forecast/recalibrate_physics` AppDaemon service lets you trigger physics recalibration from **Developer Tools → Services** without a full AppDaemon restart
- **Model-artifact portability** — if a model was trained with `heating_buffer_temp` but the sensor later goes offline, `predict()` fills the missing column with `0.0` and logs a WARNING; no crashes, no stale data. Models trained before the physics heating removal that still list `physics_kwh` get it filled with `0.0` silently until the next retrain
- **Persisted DHW schedule commits** — `energy_forecast/set_dhw_schedule` AppDaemon service (registered only when `physics:` is configured), e.g.:
  ```yaml
  service: appdaemon/energy_forecast_set_dhw_schedule
  data:
    dhw_schedule:
      legionella: ["2026-06-25", 10]  # [date string, hour]
  ```
  `get_scenario` ignores its `dhw_schedule` kwarg; this service is the only way to change the DHW schedule, and it **persists** into the physics model; the next hourly cycle picks it up. It's a one-shot exact `(date, hour)` match — inert for every other timestamp, including the next calendar day; it does not "persist until superseded." No response event is fired; check the AppDaemon log for `DHW schedule committed: ...` (success) or a WARNING/ERROR (rejected — e.g. `dhw_schedule` not a dict, or physics not configured).
  A committed override adds its cycle energy to the published forecast **at the committed hour only**; the tank's knock-on effects on later hours are not applied to the forecast (they are still removed from the training data).

---

## Scenario / What-If API

Call the `energy_forecast/get_scenario` AppDaemon service to overlay appliance run schedules onto the current 48-hour baseline forecast.

**Service call (YAML):**
```yaml
service: appdaemon/energy_forecast_get_scenario
data:
  schedule:
    sub_dishwasher: "22:30"        # key = entity ID suffix from sub_energy_sensors
    sub_washing_machine: "off"     # "off" or null to exclude from scenario
    sub_dryer: {start: "23:00", program: "eco"}  # dict form: program = lowercased program_sensor state; unknown program falls back to the combined profile
  dhw_schedule:                    # optional: accepted but ignored (call-shape compatibility)
    legionella: ["2026-06-25", 10] # [date string, hour] — NOT persisted
  publish: true                    # optional: write result to HA sensors
  request_id: "any-string-you-choose"  # optional: echoed back verbatim in the result event
```

Schedule dict keys are the suffix of the `sub_energy_sensors` entity ID after the last `.`, e.g. `sub_dishwasher` from `sensor.dishwasher_energy_kwh`. Alternatively, pass the full entity ID. Unknown keys are silently skipped.

`dhw_schedule` is accepted for call-shape compatibility but **ignored** (DEBUG log): `get_scenario` returns the same frame with or without it, and `delta_kwh` covers the appliance schedule only. A consuming app such as `ha-energy-manager` must add its own DHW/legionella cycle energy. To persist a DHW schedule change instead, use `energy_forecast/set_dhw_schedule` (see [Physics model](#physics-model--dhw-and-override-modelling-optional)).

> **Caller cache contract:** if you cache `get_scenario` results (e.g. in `ha-energy-manager`), `dhw_schedule` is ignored, so it need not be part of your cache key. After a successful `energy_forecast/set_dhw_schedule` call, flush your own scenario cache; this app does not touch any cache kept by the caller.

**Event payload** (`energy_forecast_scenario_result`):
```json
{
  "forecast": [
    {"timestamp": "2024-06-01T00:00:00+02:00", "predicted_kwh": 0.42, "delta_kwh": 0.0, "delta_kwh_hi": 0.0},
    {"timestamp": "2024-06-01T01:00:00+02:00", "predicted_kwh": 0.38, "delta_kwh": 0.0},
    "..."
  ],
  "request_id": "any-string-you-choose"
}
```

`timestamp` is in your configured timezone (ISO 8601 with UTC offset). `delta_kwh` is the net addition from scheduled appliances relative to the baseline forecast — positive values mean higher consumption than baseline. `delta_kwh_hi` is the appliance-only delta built from the upper-quartile-cycle profiles (same sign and units as `delta_kwh`, no DHW delta); absent on older versions.

> **Correlating requests with responses:** pass `request_id` (any string, e.g. a UUID) in the service call and it is echoed back verbatim in the result event's `request_id` field — `null` if you didn't send one. This exists so a caller with more than one `get_scenario` request potentially in flight at once (e.g. two independent AppDaemon apps both calling this service around the same time) can tell which event answers which request, rather than assuming the next fired event is theirs.

**Published sensors** (when `publish: true`):

| Entity ID | Description |
|-----------|-------------|
| `sensor.energy_forecast_scenario_today` | Total scenario consumption today (kWh) |
| `sensor.energy_forecast_scenario_tomorrow` | Total scenario consumption tomorrow (kWh) |
| `sensor.energy_forecast_scenario_delta_today` | Appliance-induced delta vs baseline today (kWh) |
| `sensor.energy_forecast_scenario_today_00_03` … `_21_24` | 8 × 3-hour block sensors for today (kWh) |

All sensors carry `unit_of_measurement: kWh`. Invalid or unknown schedule entries are silently skipped.

---

## Requirements

**Home Assistant 2023.x+ · AppDaemon 4.x**

### Home Assistant side
- Home Assistant with a cumulative grid-import energy sensor (`state_class: total_increasing`, unit `kWh`)
  - High-frequency meters (updating every few seconds) are supported. The weekly 30-day history resync is fetched in 2-day chunks to stay under AppDaemon's 10 s Home Assistant API timeout. If the AppDaemon log shows `30-day history resync ... returned no data`, the resync failed and the cache was not refreshed. Check the AppDaemon add-on log for timeout errors.
- [AppDaemon 4.x](https://github.com/AppDaemon/appdaemon) installed as an HA add-on, or standalone (see [Standalone Docker Deployment](#standalone-docker-deployment))

### AppDaemon add-on configuration
The HA AppDaemon add-on does **not** read `requirements.txt`. Dependencies must be declared in the add-on's own configuration, edited via **Settings → Add-ons → AppDaemon → Configuration** in the HA UI:

```yaml
system_packages:
  - libgomp1
python_packages:
  - requests>=2.31.0
  - holidays>=0.46
  - pandas
  - numpy
  - scikit-learn
  - lightgbm>=4.7.0,<5.0
init_commands: []
```

`system_packages` needs only `libgomp1`, the OpenMP runtime scikit-learn requires at import time. Everything else is a normal PyPI package declared through `python_packages` — as of AppDaemon add-on **v0.19.0**, the add-on runs on Debian instead of Alpine, so pandas/numpy/scikit-learn/lightgbm all install as prebuilt manylinux wheels with no compiler and no third-party wheel index needed. `init_commands: []` is required as an empty key — the add-on's options schema rejects the block if the key is missing entirely, even unused.

> **Note:** on **Raspberry Pi armv7** there's no prebuilt LightGBM wheel — drop it from `python_packages` if it fails to install:
> ```yaml
> system_packages:
>   - libgomp1
> python_packages:
>   - requests>=2.31.0
>   - holidays>=0.46
>   - pandas
>   - numpy
>   - scikit-learn
> init_commands: []
> ```
> The app automatically falls back to scikit-learn's GradientBoostingRegressor. Keep `libgomp1` even here — scikit-learn fails to import without it even though it installs without error (issue [#10](https://github.com/m-zenker/ha-energy-forecast/issues/10), originally an Alpine finding but the same failure mode applies to Debian's `libgomp1`).

> **On AppDaemon add-on v0.18.x or earlier (Alpine-based):** use the [pre-v0.19.0 instructions](https://github.com/m-zenker/ha-energy-forecast/blob/777aff1/README.md#appdaemon-add-on-configuration) instead — this add-on version's `system_packages` still takes Alpine package names and needs the `alpine-wheels` mirror. Upstream release notes: [hassio-addons/app-appdaemon v0.19.0](https://github.com/hassio-addons/app-appdaemon/releases/tag/v0.19.0).

This configuration is also available as [`ha_appdaemon_config.yaml`](ha_appdaemon_config.yaml) in the repository root — copy either source.

### Python packages reference

| Package | Notes |
|---------|-------|
| `pandas` ≥ 2.0.0 | |
| `numpy` ≥ 1.24.0 | |
| `requests` ≥ 2.31.0 | |
| `holidays` ≥ 0.46 | Swiss public holiday feature |
| `scikit-learn` ≥ 1.4.0 | Required — GBR fallback engine + Daily Regime Clustering |
| `lightgbm` ≥ 4.7.0, < 5.0 | Optional — primary engine; uses the `eval_X`/`eval_y` fit API (replaces deprecated `eval_set`) |

Unpinned packages can change on any restart. The app retrains at startup when scikit-learn or LightGBM changed to another major or minor version, or when a part of the saved model cannot be loaded. To avoid the change, pin exact versions in `python_packages`, e.g. `scikit-learn==1.10.0`.

---

## Installation

1. **Install the AppDaemon add-on** if you haven't already:
   - Go to **Settings → Add-ons → Add-on Store**, search for **AppDaemon**, install and start it.
   - Configure dependencies as shown in the [Requirements](#appdaemon-add-on-configuration) section above, then restart the add-on.

2. **Copy the app** into your AppDaemon apps directory so the structure looks like this:
   ```
   <config>/
   └── appdaemon/
       └── apps/
           ├── apps.yaml                    ← create from apps.yaml.example
           └── energy_forecast/
               ├── __init__.py
               ├── energy_forecast.py
               ├── ha_data.py
               ├── heating_season.py
               ├── model.py
               ├── physics.py
               ├── storage.py
               ├── history_units.py
               ├── units.py
               ├── clustering.py
               ├── weather.py
               ├── const.py
               └── requirements.txt
   ```

3. **Create `apps.yaml`** from the provided example and keep it in place permanently — it is your live configuration:
   ```bash
   cp apps/apps.yaml.example /config/appdaemon/apps/apps.yaml
   ```
   Then edit it with your values (see [Configuration](#configuration) below).

   > **Warning:** `apps.yaml` is **gitignored** in this repo because it contains API credentials. Never commit it.

4. **Restart AppDaemon.** The add-on will run the `init_commands` to install dependencies, then start the app. Watch the AppDaemon log for:
   ```
   HA Energy Forecast initialising…
   ML engine: LightGBM
   Config validated — timezone=…
   HA Energy Forecast ready.
   ```

5. **Initial training** runs ~10 seconds after startup. If you have fewer than 48 hours of history (or fewer than 100 clean hourly rows) the app will log a warning and skip training until more data accumulates. See [Backfilling history](#backfilling-history) to import years of history from the HA SQLite database.

   **Verify it's working:** after ~2 minutes, check `sensor.energy_forecast_setup_status` in **Developer Tools → States** — it should read `ok`. See also the [Troubleshooting quick sanity check](#troubleshooting).

---

## Standalone Docker Deployment

Everything above assumes the official HA AppDaemon add-on. Running AppDaemon
standalone — outside HA Supervisor, e.g. in your own `docker-compose` stack — works
too, but differs in two ways the add-on handles for you:

- **No add-on config schema.** There's no `python_packages`/`system_packages`
  Configuration tab — dependencies are baked into your own image instead.
- **No auto-injected auth.** The add-on gets a Supervisor-managed token
  automatically; standalone you create your own **long-lived access token** (Home
  Assistant → your profile → Security tab → Long-Lived Access Tokens → Create
  Token) and store it yourself.

Example files are in [`standalone/`](standalone/): a `Dockerfile`,
`docker-compose.yml`, `appdaemon.yaml.example`, and `secrets.yaml.example`.

**Build your own image (recommended)** using [`standalone/Dockerfile`](standalone/Dockerfile) —
a plain `python:3.12-slim` (Debian/glibc) base with `pip install appdaemon` plus the
same dependencies as the [add-on configuration](#appdaemon-add-on-configuration)
above. AppDaemon is a normal PyPI package, so this installs everything as prebuilt
manylinux wheels with no compiler and no third-party wheel index — the Alpine/musl
wheel-mirror complications older add-on versions had simply don't apply here.

Alternatively, a community-maintained image exists —
[`martinlindelow/appdaemon-ha-energy-forecast`](https://hub.docker.com/r/martinlindelow/appdaemon-ha-energy-forecast)
on Docker Hub (see [discussion #6](https://github.com/m-zenker/ha-energy-forecast/discussions/6)) —
built on an Alpine-based AppDaemon image. Less setup, but check its update cadence
against the version you need.

**Setup:**
1. Copy `standalone/Dockerfile`, `docker-compose.yml`, `appdaemon.yaml.example`, and
   `secrets.yaml.example` into your own deployment repo/directory.
2. Copy `appdaemon.yaml.example` → `conf/appdaemon.yaml` and `secrets.yaml.example` →
   `conf/secrets.yaml` (add `secrets.yaml` to your own `.gitignore` — never commit
   it), then fill in your values. Copy `apps/apps.yaml.example` → `conf/apps/apps.yaml`
   as in [Installation](#installation) above.
3. Create the long-lived access token described above and put it in `secrets.yaml`,
   not directly in `appdaemon.yaml` — AppDaemon resolves `!secret <key>` in any YAML
   config file against `secrets.yaml` automatically.
4. `docker compose up -d --build`.

**Do you need MQTT?** No — the `HASS` plugin block in `appdaemon.yaml` alone is the
complete interface to Home Assistant: it reads your energy/weather/EV history to
train the model and writes the forecast back via `set_state()`. Forecast sensors
work immediately with just that (visible in **Developer Tools → States**, usable in
dashboards/automations) — no MQTT broker involved at all. See
[MQTT Discovery (optional)](#mqtt-discovery-optional) if you additionally want
entity-registry features (area assignment, renaming); it's an enhancement, not a
requirement, standalone or otherwise.

---

## Configuration

All configuration lives in `apps.yaml`. Copy `apps/apps.yaml.example` as your starting point.

```yaml
energy_forecast:
  module: energy_forecast.energy_forecast
  class: EnergyForecast

  # ── Required ──────────────────────────────────────────────────────────────
  energy_sensor: sensor.your_grid_import_sensor
  latitude: 47.0     # decimal degrees
  longitude: 8.0     # decimal degrees

  # ── SRG-SSR weather API (optional) ───────────────────────────────────────
  # High-quality Swiss forecast. If omitted, Open-Meteo is used instead.
  # Obtain credentials free at https://developer.srgssr.ch
  # The nearest weather station is resolved automatically from latitude/longitude.
  # srg_client_id: YOUR_CLIENT_ID
  # srg_client_secret: YOUR_CLIENT_SECRET

  # ── Optional ──────────────────────────────────────────────────────────────
  # outdoor_temp_sensor: sensor.outdoor_temperature
  timezone: Europe/Zurich

  # Exponential sample weight half-life in days (default: 90).
  # Lower = recent data weighted more heavily. 0 = disable weighting.
  weight_halflife_days: 90

  # Only if the unit that Home Assistant shows for your energy_sensor is wrong or missing.
  # It then counts instead of that unit. See "Units" in the README.
  # energy_unit: kWh

  # EV charging detection thresholds (defaults shown).
  # ev_charging_threshold_kwh: 7    # hours above this are classified as EV
  # ev_charger_kw: 9.0              # fixed charger load subtracted from those hours
  # ev_charging_sensor: sensor.wallbox_total_energy  # direct meter (solar-surplus wallboxes)

  # Solar PV + battery target correction (optional).
  # Corrects the training target from grid-import-only to true household consumption.
  # Any subset of the four sensors may be configured independently.
  # solar_production_sensor:  sensor.solaredge_ac_energy_kwh
  # grid_export_sensor:       sensor.solaredge_exported_energy_kwh
  # battery_charge_sensor:    sensor.solaredge_battery_charge_kwh
  # battery_discharge_sensor: sensor.solaredge_battery_discharge_kwh

  # Path override for the energy history CSV (default: next to energy_forecast.py).
  # cache_path: /config/appdaemon/apps/energy_forecast/energy_history.csv

  # Optional: cumulative kWh sub-sensors tracked as lag features (see below).
  # sub_energy_sensors:
  #   - sensor.heat_pump_energy_kwh
  #   - sensor.dishwasher_energy_kwh

  # Daily Regime Clustering (optional, requires scikit-learn).
  # enable_regimes: true
  # regime_count: 5

  # Vacation / away mode (optional).
  # away_mode_entity: input_boolean.vacation_mode
  # away_return_entity: input_datetime.vacation_return

  # Anomaly detection threshold (optional, default: 3.0).
  # binary_sensor.energy_forecast_unusual_consumption fires when the latest
  # actual consumption deviates more than this many std-deviations from the
  # day-ahead prediction. Requires ≥10 matched hours (cold-start safe).
  # anomaly_sigma_threshold: 3.0

  # SHAP feature importance (optional, default: 5).
  # Top-N driving features exposed as shap_top_features attribute on
  # sensor.energy_forecast_today. Set to 0 to disable.
  # shap_top_n: 5

  # Thermal setpoint projection — hysteresis thresholds (optional).
  # Controls when heating is projected on/off across the 48h forecast window.
  # heating_temp_on:      12.0   # optional override: DAILY-MEAN °C below which heating is projected ON (set with heating_temp_off; learned from history when unset)
  # heating_temp_off:     16.0   # optional override: DAILY-MEAN °C above which heating is projected OFF
  # heating_setpoint_on:  20.0   # climate setpoint (°C) used when heating is ON
  # heating_setpoint_off: 12.0   # climate setpoint (°C) used when heating is OFF

  # Physics model (DHW tank and override modelling) — all optional. Omitting this block leaves behaviour
  # identical to prior versions. Even an empty "physics: {}" activates the feature.
  # physics:
  #   dhw_tank_temp_sensor: sensor.dhw_tank_temperature        # °C
  #   heating_buffer_temp_sensor: sensor.heating_buffer_temp  # °C
  #   heating_sub_meter_sensor: sensor.hp_space_heating_kwh    # cumulative space-heating-only kWh meter (heating label for learned thresholds)
  #   cop_formula: {a: 2.5, b: 0.07}                           # fallback Carnot-style COP formula (default shown)
  #   dhw_tank_volume_l: 200                                   # DHW tank volume (litres, default shown)
  #   dhw_power_w: 4000                                        # DHW heater power (W, default shown)
  #   heating_curve_points:                                    # outdoor→flow-temp pairs (default shown)
  #     - [-20, 55.5]
  #     - [-5, 46.0]
  #     - [5, 39.5]
  #     - [20, 25.0]
  #   room_thermostats:                                        # accepted for config compatibility; only unit-validated
  #     - climate_entity: climate.living_room
  #       temp_sensor: sensor.netatmo_living_room_temp
  #       area_m2: 35
```

> **Note:** To find your `energy_sensor` entity ID, go to **Developer Tools → States**, filter by `energy` or `kwh`, and look for your grid-import meter — a sensor whose state increases continuously and never resets to zero each day.

### Parameter reference

A setting that takes a list also accepts a single value.

| Parameter | Required | Default | Description |
|-----------|----------|---------|-------------|
| `energy_sensor` | Yes | — | Entity ID of your cumulative grid-import kWh meter (`state_class: total_increasing`) |
| `latitude` | Yes | — | Home latitude in decimal degrees |
| `longitude` | Yes | — | Home longitude in decimal degrees |
| `srg_client_id` | No | — | SRG-SSR API client ID. If absent, Open-Meteo is used |
| `srg_client_secret` | No | — | SRG-SSR API client secret |
| `outdoor_temp_sensor` | No | — | Entity ID of an outdoor temperature sensor. Blended with forecast for hours 0–6 |
| `timezone` | No | HA's own configured timezone, else `Europe/Zurich` | IANA timezone name. If set and it differs from Home Assistant's own configured timezone, a WARNING is logged at startup — a mismatch shifts historical timestamps by the offset between the two zones (daytime consumption can appear to occur at night). Also honoured by the backfill tool (see [Backfilling history](#backfilling-history)). |
| `weight_halflife_days` | No | `90` | Sample weight half-life in days. Typical range: 60–180 (lower = recent data weighted more heavily). `0` switches the weighting off, and with it the lower weight of hours with an open window. |
| `ev_charging_threshold_kwh` | No | `7` | Hours above this value (kWh/h) are treated as EV charging (threshold-based detection) |
| `ev_charger_kw` | No | `9.0` | Fixed charger power subtracted from EV hours (kW) |
| `ev_charging_sensor` | No | — | Entity ID of a cumulative wallbox energy meter (`total_increasing`, e.g. `sensor.wallbox_total_energy`). When set, actual sensor readings replace threshold-based EV detection within the sensor's own history — required for variable-power solar-surplus charging where grid import never exceeds the threshold. Falls back to threshold detection if the sensor returns no data at all, and automatically for any date outside the sensor's recorded history window (both before it was first configured and after its most recent cached reading). |
| `energy_unit` | No | — | Unit of your `energy_sensor`, used **instead of** the unit that Home Assistant shows for it, also by the import tool. You only need it if that unit is wrong or missing. An unknown unit stops the start with a message. See [Units](#units). |
| `solar_production_sensor` | No | — | Entity ID of a cumulative solar production kWh meter (`total_increasing`). Adds solar generation to the training target. See [Solar PV + battery](#solar-pv--battery). |
| `grid_export_sensor` | No | — | Entity ID of a cumulative grid-export kWh meter (`total_increasing`). Subtracts exported energy from the training target. Recommended when solar is configured. |
| `battery_charge_sensor` | No | — | Entity ID of a cumulative battery charge kWh meter (`total_increasing`). Subtracts battery charging from the training target. |
| `battery_discharge_sensor` | No | — | Entity ID of a cumulative battery discharge kWh meter (`total_increasing`). Adds battery discharge back to the training target. |
| `cache_path` | No | Next to `energy_forecast.py` | Override path for the energy history CSV file |
| `holiday_country` | No | `CH` | ISO 3166-1 alpha-2 country code for public holidays (e.g. `DE`, `GB`, `FR`, `US`). Change to match your country — using the wrong country degrades accuracy around holiday periods. |
| `holiday_canton` | No | — | Two-letter Swiss canton code (e.g. `ZH`, `BE`, `GE`). Adds cantonal holidays to the `is_public_holiday` feature in addition to federal ones |
| `adaptive_retrain_threshold` | No | `2.0` | Ratio of live day-ahead MAE to CV MAE that triggers an early retrain. Set to `0` to disable. |
| `sub_energy_sensors` | No | `[]` | List of cumulative kWh sub-sensor entity IDs (heat pump, dishwasher, etc.) to track as `lag_24h`/`lag_168h` features. Must be `total_increasing` kWh meters. See [Sub-energy sensors](#sub-energy-sensors). |
| `enable_regimes` | No | `false` | Enable [Daily Regime Clustering](#daily-regime-clustering-optional). Groups historical 24h profiles and predicts the regime for tomorrow. Requires `scikit-learn`. |
| `regime_count` | No | `5` | Number of distinct daily patterns to identify (e.g. Workday, Weekend, High-Heating). Typical range: 3–7. Set to `0` to enable Auto-K (selects K ∈ [2, 8] via inertia elbow; experimental). |
| `baseline_mode` | No | `false` | When `true`, subtracts all `sub_energy_sensors` from the training target so the model learns the household baseline without controllable-appliance noise. Mirrors the same subtraction at prediction time. See [Baseline / Passive mode](#baseline--passive-mode). |
| `baseline_included_sensors` | No | `[]` | When `baseline_mode: true`, sensors listed here are **kept** in the training target (not subtracted). Use to include heating/DHW sub-sensors in the baseline model while still removing schedulable appliances (dishwasher, washer) for clean scenario deltas. Sensors absent from this list are subtracted as before. A sensor that is not in `sub_energy_sensors` gives a warning in the log. |
| `drop_feature_groups` | No | `[]` | **Experimental.** Feature groups the model is trained without: `thermal_pressure` (the six thermal-pressure / infiltration features) and `heating_buffer` (`heating_buffer_temp`). An unknown name stops startup with an error. Takes effect at the next retrain (also when you remove it); the saved model keeps its own feature list, so a restart in between changes nothing. `sensor.energy_forecast_thermal_pressure_net` keeps its value either way. Leave empty until the shadow check in `backtest/README.md` has passed (ROADMAP #120). |
| `regime_temp_gate` | No | `true` | **Experimental.** Reduce the typical-day feature (`regime_kwh`) when it is warmer than a week before. `false` switches that off. Only `true` or `false`; anything else stops startup. Takes effect at the next retrain, for training and forecast together: send `RELOAD_ENERGY_MODEL` after the restart and look for `regime_temp_gate=off` in the "Model trained" log line. Set it back to `true` and retrain **before** you go back to an older version, which does not know the setting. |
| `climate_entities` | No | `[]` | List of HA `climate` entity IDs. Used to derive `thermal_pressure` (area-weighted setpoint − current temp, in °C·h). See [Thermal & DHW modeling](#thermal--dhw-modeling). |
| `climate_room_areas` | No | `{}` | Dict mapping `climate` entity IDs to floor areas in m² (e.g. `climate.living_room: 30`). Used to area-weight `thermal_pressure` so larger rooms have more influence. Rooms not listed default to 15 m². |
| `dhw_buffer_sensor` | No | — | Entity ID of a DHW buffer temperature sensor (°C). Used to derive `dhw_pressure`. See [Thermal & DHW modeling](#thermal--dhw-modeling). |
| `heating_system_active_entity` | No | — | Binary sensor or `input_boolean` that is `"on"` only when the heating system is permitted to run (e.g. a Summer Mode switch). Used to isolate passive-cooling windows for τ calibration (log-linear OLS fit on periods where the building decays freely). Enables `thermal_pressure_cop`. Accepts `input_boolean` entities (`"on"`/`"off"` states). See `docs/examples/heating_season_automation.yaml` for a stable daily switch. |
| `away_mode_entity` | No | — | Entity ID of a boolean entity (e.g. `input_boolean.vacation_mode`). When `"on"`, the model learns lower vacation-period consumption from history and predicts accordingly via the `is_away` feature. |
| `away_return_entity` | No | — | Entity ID of a datetime entity (e.g. `input_datetime.vacation_return`). When set, `is_away` flips to 0 at the return hour within the 48-hour forecast window. Requires `away_mode_entity`. |
| `anomaly_sigma_threshold` | No | `3.0` | Std-deviation multiplier for `binary_sensor.energy_forecast_unusual_consumption`. Fires when the latest actual–prediction residual exceeds this multiple of the historical residual std. Must be `> 0`. Typical range: 2.5–4.0. Silent until ≥ 10 matched hours accumulate. |
| `shap_top_n` | No | `5` | Number of top SHAP features exposed as `shap_top_features` attribute on `sensor.energy_forecast_today`. Set to `0` to disable. |
| `presence_sensors` | No | `[]` | List of Home Assistant `person` or `device_tracker` entities used for occupancy counting (`people_home` feature). |
| `model_archive_count` | No | `3` | Number of previous model snapshots to keep in `models/archive/` for rollback. Set to `0` to disable model versioning. Rollback via HA event `energy_forecast_rollback_model` or dashboard. |
| `capture_inputs` | No | `false` | Diagnostics: record exactly what each retrain and each hourly forecast passes to the model under `apps/energy_forecast/captures/`, for offline replay. See [Input capture](#input-capture-diagnostics). |
| `update_check_enabled` | No | `true` | Daily check for a newer GitHub release. Fires a persistent_notification when main is behind the latest tagged release. Skipped on `-alpha`/`-beta` builds. Set to `false` to disable entirely. |
| `mqtt_discovery` | No | `false` | Enable MQTT Discovery mode. Registers all sensors in the HA entity registry (area assignment, labels). Requires a running MQTT broker and the AppDaemon MQTT plugin. See [MQTT Discovery](#mqtt-discovery-optional) |
| `mqtt_namespace` | No | `mqtt` | AppDaemon MQTT plugin namespace. Must match the `namespace:` key in the MQTT plugin block of `appdaemon.yaml` |
| `mqtt_discovery_prefix` | No | `homeassistant` | HA MQTT discovery prefix. Change only if your HA instance uses a non-default discovery prefix |
| `heating_temp_on` | No | learned (fallback `12.0`) | Daily-mean outdoor temperature (°C) below which heating is projected ON for a forecast day. Set **together with** `heating_temp_off` to override the thresholds hef learns at each retrain from the heating label (`physics.heating_sub_meter_sensor` if configured, else `heating_system_active_entity`). Setting only one is ignored with a warning; a value above `heating_temp_off` stops the start with an error. Learned values are shown in the `heating_season` attribute of `sensor.energy_forecast_today`. |
| `heating_temp_off` | No | learned (fallback `16.0`) | Daily-mean outdoor temperature (°C) above which heating is projected OFF. Between the two thresholds the previous day's state is held. |
| `heating_setpoint_on` | No | `20.0` | Climate setpoint (°C) projected when heating is ON. Used to compute `thermal_pressure` for future hours. |
| `heating_setpoint_off` | No | `12.0` | Climate setpoint (°C) projected when heating is OFF (e.g. night/summer setback). |
| `physics` | No | — | Optional block configuring DHW tank and override modelling. Omitting the block leaves behaviour unchanged. Even `physics: {}` (empty) activates the feature; `physics: false` switches it off. See [Physics model](#physics-model-dhw-and-override-modelling-optional). |
| `physics.dhw_tank_temp_sensor` | No | — | Entity ID of a DHW tank temperature sensor (°C). Also sourced as the `buffer_temp` column used for DHW calibration and schedule inference. |
| `physics.heating_buffer_temp_sensor` | No | — | Entity ID of a heating buffer temperature sensor (°C). Sourced as the `heating_buffer_temp` feature. |
| `physics.heating_sub_meter_sensor` | No | — | Entity ID of a cumulative kWh meter measuring **space heating only** (excluding DHW). Supplies the heating label for the learned `heating_temp_on`/`heating_temp_off` thresholds; without it, `heating_system_active_entity` is used. |
| `physics.cop_formula` | No | `{a: 2.5, b: 0.07}` | Coefficients `{a, b}` for a fallback Carnot-style COP formula, used to cost DHW heating energy. |
| `physics.dhw_tank_volume_l` | No | `200` | DHW tank volume in litres. Used by the physics model to compute heat-loss and re-heat energy. |
| `physics.dhw_power_w` | No | `4000` | DHW heater rated power in watts. |
| `physics.heating_curve_points` | No | `[[-20, 55.5], [-5, 46.0], [5, 39.5], [20, 25.0]]` | List of `[outdoor_temp_°C, flow_temp_°C]` pairs defining the heating curve (used for the DHW flow temperature). |
| `physics.room_thermostats` | No | `[]` | List of `{climate_entity, temp_sensor, area_m2}` dicts — kept for config compatibility. After the physics heating removal the entries are only validated (temperature unit check) and have no forecast consumer. Open-window detection uses the `climate_entities` / `climate_room_areas` config instead. Entries missing `climate_entity` or `temp_sensor` are skipped with a WARNING; `area_m2` defaults to `20.0`. |

**`sub_energy_sensors` — dict form with `program_sensor`:**

Each entry in `sub_energy_sensors` may be either a plain entity ID string or a dict with an optional `program_sensor` sub-key:

```yaml
sub_energy_sensors:
  - sensor.heat_pump_energy_kwh          # simple string form
  - entity_id: sensor.dishwasher_energy_kwh
    program_sensor: sensor.dishwasher_selected_program   # learn per-program energy profiles
```

The `program_sensor` sub-key enables per-program appliance signatures (requires ≥ 2 recorded cycles per program). Omitting it uses a single aggregate signature for that appliance.

---

## Published sensors

After install you will see sensors in **Developer Tools → States** under the `sensor.energy_forecast_*` prefix. With [MQTT Discovery](#mqtt-discovery-optional) enabled they appear as a single **HA Energy Forecast** device in the entity registry.

A value that is not known is shown as `unknown`, not as 0. One exception: past hours of today without a measurement still count as 0 in the total and the blocks of today. In the scenario sensors, past blocks of today are 0. An hour without a value is left out of the hourly forecast.

All sensors have `unit_of_measurement: kWh` and carry `attribution`, `model_engine`, and `last_trained` attributes.

> **Note — MQTT Discovery entity IDs:** When `mqtt_discovery: true` is set, Home Assistant
> creates entities under the device "HA Energy Forecast". The tables below show the ids without MQTT
> Discovery. With it, new entities get these ids; entities that already exist keep theirs:
>
> | Without MQTT Discovery | With MQTT Discovery |
> |---|---|
> | `sensor.energy_forecast_<name>` | `sensor.ha_energy_forecast_energy_forecast_<name>`, e.g. `sensor.ha_energy_forecast_energy_forecast_today` |
> | `…_today_low`, `…_today_high` (also `next_3h`, `tomorrow`) | `…_today_low_10th_pct`, `…_today_high_90th_pct` |
> | `…_today_06_09` (block) | `…_today_06_00_09_00` |
> | `…_today_06_09_10th_pct`, `…_90th_pct` | `…_today_06_00_09_00_p10`, `…_p90` |
> | `sensor.energy_forecast_hourly` | `sensor.ha_energy_forecast_hourly` |
> | `sensor.energy_forecast_thermal_pressure_net` | `sensor.ha_energy_forecast_thermal_pressure_net` |
> | `binary_sensor.energy_forecast_unusual_consumption` | `binary_sensor.ha_energy_forecast_unusual_consumption` |

### Forecast totals

| Entity ID | Description |
|-----------|-------------|
| `sensor.energy_forecast_next_1h` | Predicted consumption for the next hour |
| `sensor.energy_forecast_next_3h` | Predicted consumption for the next 3 hours |
| `sensor.energy_forecast_today` | Total for today (midnight to midnight): actuals for elapsed hours + forecast for remaining hours. Attributes: `shap_top_features` (top driving features with their share of all influences, from 0 to 1), `shap_narrative` (human-readable explanation, e.g. "Mainly driven by: current outdoor temperature (34 %); yesterday's same-hour consumption (12 %)"; per-appliance sub-sensor features read like "last week's dishwasher consumption"). `shap_top_features` keeps the raw column names. |
| `sensor.energy_forecast_tomorrow` | Predicted total for tomorrow |
| `sensor.energy_forecast_hourly` | Hourly forecast for the next 48 hours (MQTT mode: `sensor.ha_energy_forecast_hourly`). State: the time the forecast was made. Attribute `forecast`: one record per hour. See [Hourly forecast](#hourly-forecast). |

### Hourly forecast

`sensor.energy_forecast_hourly` exposes the model's hourly forecast for energy-management systems and tariff
planning. Its state is the time the forecast was made (`device_class: timestamp`); it changes every hourly
update, so automations can trigger on it.

```yaml
forecast:              # chronological; normally 48 records
  - start: "2026-12-08T14:00:00+01:00"   # each record covers start .. start + 1 h
    kwh: 0.412
  - start: "2026-12-08T15:00:00+01:00"
    kwh: 0.398
history:               # chronological; the last 48 complete hours
  - start: "2026-12-08T13:00:00+01:00"
    forecast_day_ahead: 0.385            # first stored forecast for this hour, made at most 25 h ahead
    actual: 0.402                        # measured consumption
history_basis: target
```

- **Join by `start`, never by list position.** On the spring-forward day the non-existent 02:00 has no record
  (47 records), so a positional list shifts by one hour. On the fall-back day the model's single 02:00 value
  is the first 02:00 (`+02:00`); the second 02:00 has no record.
- The first record is a full-hour value for the hour that has already started (the same hour as `next_1h`).
- Values are the EV-free baseline (and exclude the sub-meters in `baseline_mode`), not total house load.
- Values are median-like: summed hourly values undercount energy by about 5–7 %.
- `history` compares the stored forecast with the measured consumption. A value that is missing is `null`, and an
  hour without both values has no record. `actual` is on the same basis as the forecast (without EV charging and,
  in `baseline_mode`, without the sub-meters). `history_basis: raw` means that the app still has to convert older
  measurements to this basis; until then, every `actual` is `null`.
- No hourly bands are published. Bands derived from the 3-hour block ratios understate the spread of a
  single hour.
- Recorder: about 7 KB of attributes per update (~160 KB/day, ~1.6 MB at the default 10-day purge).
  Consumers that read the live state (like `ha-energy-manager`) are unaffected if you exclude it:

```yaml
recorder:
  exclude:
    entities:
      - sensor.energy_forecast_hourly       # native mode
      - sensor.ha_energy_forecast_hourly    # MQTT mode
```

### Prediction intervals (calibrated 80% coverage)

Published once quantile models are trained (first retrain cycle after install).
Intervals are calibrated via split conformal prediction (CQR): q10/q90 quantile models are
trained on the first 85% of history; the remaining 15% serves as a held-out calibration set
that derives an additive log-space correction `q_hat` ensuring ≥80% marginal coverage.
Elapsed hours use actuals for both bounds; the interval applies only to the forecast portion.

| Entity ID | Description |
|-----------|-------------|
| `sensor.energy_forecast_next_3h_low` | 10th-percentile forecast for the next 3 hours |
| `sensor.energy_forecast_next_3h_high` | 90th-percentile forecast for the next 3 hours |
| `sensor.energy_forecast_today_low` | 10th-percentile total for today |
| `sensor.energy_forecast_today_high` | 90th-percentile total for today |
| `sensor.energy_forecast_tomorrow_low` | 10th-percentile total for tomorrow |
| `sensor.energy_forecast_tomorrow_high` | 90th-percentile total for tomorrow |

### 3-hour block forecasts

One sensor per 3-hour block, for both today and tomorrow:

| Entity ID pattern | Example | Description |
|-------------------|---------|-------------|
| `sensor.energy_forecast_today_HH_HH` | `sensor.energy_forecast_today_06_09` | Today 06:00–09:00 kWh |
| `sensor.energy_forecast_tomorrow_HH_HH` | `sensor.energy_forecast_tomorrow_18_21` | Tomorrow 18:00–21:00 kWh |

Slots: `00_03`, `03_06`, `06_09`, `09_12`, `12_15`, `15_18`, `18_21`, `21_24` (8 slots × 2 days = 16 sensors)

### EV charging actuals

| Entity ID | Description |
|-----------|-------------|
| `sensor.energy_forecast_ev_today` | EV kWh detected in grid import today; `unknown` if consumption could not be read |
| `sensor.energy_forecast_ev_yesterday` | EV kWh detected in grid import yesterday |

These sensors carry `ev_threshold_kwh` and `ev_charger_kw` as attributes.

### Model diagnostics

| Entity ID | Description |
|-----------|-------------|
| `sensor.energy_forecast_model_mae` | Model mean absolute error (kWh). Attributes include `cv_mae`, `model_engine`, `last_trained` |
| `sensor.energy_forecast_mae_7d` | Rolling mean absolute error over the last 7 days. Attribute `n_pairs` shows how many prediction–actual pairs were used. `unknown` until enough history accumulates. With `baseline_mode`, actuals exclude the energy of the `baseline_mode` sub-meters (the same definition the model trains on). |
| `sensor.energy_forecast_mae_30d` | Rolling MAE over the last 30 days (`n_pairs` attribute). Reaches full depth after ~30 days. Same actuals definition as `mae_7d`. |
| `sensor.energy_forecast_setup_status` | Setup health check. State is `ok` when all packages loaded correctly, `missing_packages` when one or more pip packages failed to import (without `pandas` or `numpy` there is no forecast until they are installed and AppDaemon is restarted), or `unsupported_unit` when a sensor has a unit that cannot be converted (see [Units](#units)). The `missing_packages` attribute lists the affected package names — use it to diagnose install issues directly from **Developer Tools → States** without reading AppDaemon logs. |
| `sensor.energy_forecast_relative_mae_7d` | Rolling relative MAE over the last 7 days (%). Normalized accuracy independent of consumption scale. Same actuals definition as `mae_7d`. |
| `sensor.energy_forecast_relative_mae_30d` | Rolling relative MAE over the last 30 days (%). Same actuals definition as `mae_7d`. |
| `sensor.energy_forecast_block_mae_7d` / `_30d` | Mean absolute error of the 3 h block totals (kWh per block; clock-aligned blocks, counted only when all 3 hours have actuals). With the daily bias below, this is the primary accuracy number; hourly MAE is secondary because it rewards under-forecasting. Attributes: `n_blocks`, `naive_block_mae` and `skill_vs_naive_pct` (against the naive same-hour mean of the 2–8 days before; above 0 means the forecast beats it), `hourly_mae`, `hourly_naive_mae`, `hourly_skill_vs_naive_pct`, `block_hours`. `hourly_mae` covers all scored hours while `hourly_naive_mae` covers only hours that have a naive value, so `1 − hourly_mae / hourly_naive_mae` need not equal `hourly_skill_vs_naive_pct`. In the 30-day window the naive baseline is thin for the first days, because actuals are kept for 30 days. `unknown` until enough history accumulates. |
| `sensor.energy_forecast_daily_bias_7d` / `_30d` | Mean daily bias, forecast minus actual (kWh/day; negative means under-forecast), over days with at least 22 hours of actuals. Attributes: `bias_pct` (% of actual consumption on those days), `daily_abs_error`, `n_days`. `unknown` when no day qualifies. |
| `sensor.energy_forecast_thermal_pressure_net` | How far the rooms are below their target temperature right now, averaged by floor area, minus the gain from the sun (°C). It uses the thermostat states in Home Assistant; a room without a temperature or target, or with its thermostat switched off, is left out. If all thermostats are off it is 0. Otherwise, without any usable room, it is `unknown` (`unavailable` without MQTT), and without `climate_entities` it is 0. Attributes: `gross` (without the sun), `solar_known` (`false`: no radiation data for this hour, so the sun is not subtracted), `rooms_used`, `rooms_total`, `tau_hours` (building thermal time constant in hours; `null` when uncalibrated). `ha-energy-manager` uses it only in its older on/off heating logic; there, an unknown value counts as 0. |

### Anomaly detection

| Entity ID | Description |
|-----------|-------------|
| `binary_sensor.energy_forecast_unusual_consumption` | `on` when the latest actual consumption deviates more than `anomaly_sigma_threshold` std-deviations from the stored day-ahead prediction. `off` during cold-start (< 10 matched hours) and when the newest actual is more than 3 hours old. Same actuals definition as `mae_7d`. Attributes: `residual_kwh`, `residual_std_kwh`, `sigma_threshold`, `n_pairs`. |

---

## How it works

### Data pipeline

```
HA get_history()  ──┐
                    ├── _merge_energy_frames() ──► energy_history.csv (cache)
energy_history.csv ─┘         (HA wins on conflict)
        │
        ▼
EV detection  ──► baseline_df (EV hours have charger load subtracted)
        │
        ├── solar/battery correction  [_apply_target_correction, if sensors configured]
        │
        ├── fetch_historical_weather()  [Open-Meteo archive]
        │
        ▼
feature engineering + exponential weighting
        │
        ▼
LightGBM / sklearn GBR  ──► model saved to models/energy_model.pkl
```

LightGBM is the primary engine. On platforms without a C compiler (e.g. armv7 Raspberry Pi), it falls back automatically to scikit-learn's GradientBoostingRegressor, which produces equivalent accuracy.

### Prediction pipeline (hourly)

```
fetch_forecast()  [SRG-SSR → Open-Meteo fallback]
        │
        ├── fetch_recent_energy()  [last 2 days, for lag features]
        │
        ├── live outdoor temp  [blended with forecast for h=0..6]
        │
        ▼
48-hour feature matrix  ──► model.predict()  ──► publish sensors
```

### Schedule

| Event | Timing |
|-------|--------|
| Initial training | ~10 seconds after startup |
| Sensor update | ~2 minutes after startup |
| Retrain | Every 7 days (168 hours) |
| Sensor update | Every hour |
| Adaptive retrain | Any hourly update where live day-ahead MAE exceeds `adaptive_retrain_threshold` × CV MAE (≥ 24 matched pairs of the current model required; 24h cooldown between triggers and after a rollback) |

### Features used

| Category | Features |
|----------|----------|
| Calendar | hour, day-of-week, month, season, hour-of-week |
| Cyclical encodings | sin/cos of hour, day-of-week, month, day-of-year (`doy_sin`/`doy_cos`) |
| Horizon | `hours_ahead` (0–47, how far into the future the row is) |
| Weather | temp, precipitation, sunshine, wind, cloud cover, direct solar radiation, heating/cooling degree hours, 3-day rolling temperature anchored in measured data |
| Heating system | `hp_heating_degree` (`max(0, 15 − temp_c)` — HP-calibrated heat demand threshold), `temp_in_neutral_zone` (binary: 1 when 15 ≤ temp_c ≤ 22 °C, i.e. HP dead-band), `heating_active` (daily heating-season flag: from `physics.heating_sub_meter_sensor` (a day with > 0.5 kWh space heating) when configured, else `heating_system_active_entity`; defaults to 1; projected with a daily-mean rule, see `heating_temp_on`) |
| Thermal modelling | `temp_ewma_24h/72h` (thermal mass), `heating_deg_sum_24h/168h` (accumulated heating debt), `temp_delta_1h/24h` (trends), `temp_lag_24h/168h` |
| Thermal & DHW intent | `thermal_pressure` (area-weighted HVAC setpoint − current temp; °C·h), `thermal_pressure_max` (largest per-room deficit), `thermal_pressure_std` (room temperature spread), `thermal_pressure_cop` (deficit scaled by inverse outdoor COP — electrical urgency), `thermal_pressure_net` (thermal pressure reduced by passive solar gain), `weighted_solar_gain` (direct radiation weighted by south-facing half-cosine window), `dhw_pressure` (buffer heat-loss urgency score); all zero when not configured |
| Physics | `humidity` (relative humidity %), `infiltration_pressure` (wind speed × thermal gradient — cold-air infiltration proxy), `defrost_risk` (humidity-scaled Gaussian at +2 °C — heat-pump defrost cycle proxy) |
| Physics-ML Hybrid | `heating_buffer_temp` (heating buffer temperature in °C); present only when `heating_buffer_temp_sensor` is configured and data is available |
| Autoregressive lags | `lag_1h`, `lag_2h`, `lag_6h`, `lag_12h` (short horizon); `lag_48h`, `lag_72h` (medium horizon); `lag_24h_tgated`, `lag_168h_tgated`, `lag_336h_tgated` (daily/weekly — temperature-delta gated to prevent over-anchoring to heating-season baselines during warm-season transition) |
| Rolling consumption | 24 h mean, 24 h std, 7-day mean |
| Holidays | Swiss public holiday flag; days to/since nearest holiday (capped at 3); configurable cantonal holidays |
| EV probability | `likely_ev_hour` — binary flag per hour-of-week slot where EV sessions were historically ≥ 15% frequent |
| Daily Regime | `regime_kwh` — expected hourly profile for the predicted daily regime (e.g. Workday, Weekend, High-Heating); provides a stable physics-informed prior |
| Away / vacation | `is_away` — binary flag; 1 during periods when `away_mode_entity` is "on"; teaches the model lower vacation-period consumption |
| Occupancy | `people_home` — integer count of people home (from `presence_sensors`) |

When `sub_energy_sensors` is configured, each sub-sensor adds four features: `lag_24h` (same hour yesterday), `lag_168h` (same hour last week, requires ≥ 268 rows of sub-sensor history), `{prefix}_active_24h` (was the appliance active in the past 24 h?), and `{prefix}_runs_7d` (how many on/off cycles in the past 7 days).

Lag features are dynamically enabled as history grows — short-horizon lags (`lag_1h` etc.) activate at ≥ 101 rows; the full autoregressive feature set is active at ≥ 436 rows (≈ 18 days).

Beyond the hours that are already measured, the short-horizon lags follow the model's own forecast hour by hour, and the 24 h std is held at its value at the time of the forecast.

### Input capture (diagnostics)

With `capture_inputs: true`, the app writes one gzip-pickle capture plus a JSON sidecar to `apps/energy_forecast/captures/`:

- **retrain/**: every argument passed to `train()`, a copy of the physics state taken before training, the clock, and the app args with keys containing `secret`, `token` or `password` removed. The retrain also gets a `.ref/` copy of the model files it produced.
- **predict/**: each hourly update's raw prediction inputs, including the weather frame actually served, its source (`srg` / `open_meteo`) and the physics state. It also holds the model output before the DHW override adjustment and the published vector after it.

Captures are kept for 45 days and capped at 1 GB in total, oldest first. Measured on one install: about 3 MB per retrain and 0.5 MB per hourly update, so roughly 650 MB at steady state. Writing never blocks or fails an update; failures are logged as warnings. With the flag on, the inputs are deep-copied on every hourly update. Replay them with `python -m backtest.capture_replay <captures_dir>` (see `backtest/README.md`).

### Model persistence

The trained model and metadata are saved as pickle files in `apps/energy_forecast/models/`. Each file has a SHA-256 sidecar (`.sha256`) for integrity verification. A corrupted or missing sidecar triggers a warning and cold-start retrain.

---

## Operational Characteristics

### Cold-start timeline

All forecast sensors show `unavailable` until at least **100 rows** of hourly energy history have been collected. The full feature set (lag features at 24 h / 48 h / 168 h / 336 h, rolling stats) activates progressively — expect roughly **3 weeks** (~500 rows) before lag features are fully active and predictions stabilise.

### Retraining cadence

The model retrains automatically **once a week** on a fixed timer. Retraining runs in a background thread; predictions continue to use the last-good model throughout. There is no sensor freeze or gap during retraining.

To trigger an immediate retrain without restarting AppDaemon, fire the HA event:

```
event: RELOAD_ENERGY_MODEL
```

### CSV cache

`energy_history.csv` grows at roughly **50 KB/month**. It is automatically compacted (sorted, deduplicated) on each weekly retrain. To force a full re-fetch from the HA database, delete the file — the next retrain will rebuild it from scratch.

### Units

The app calculates in kWh and °C and converts every reading by the unit that Home Assistant shows for the sensor. Nothing has to be set.

- **Energy:** mWh, Wh, kWh, MWh, GWh, J, kJ, MJ, GJ. Upper and lower case matter, because `mWh` and `MWh` differ by a factor of a billion.
- **Temperature:** °C, °F, K. Thermostats use the unit system of Home Assistant.
- **No unit:** kWh or °C is assumed, with one warning in the log.
- **Your own temperature settings**, for example the heating thresholds, are always in °C.

If a sensor has another unit, for example kW, `sensor.energy_forecast_setup_status` shows `unsupported_unit` and names the sensor in the attribute `unsupported_units`. If it is the energy meter, solar, grid export or battery, there is no training and no forecast until it is corrected, because consumption is calculated from these meters. Any other sensor is left out.

**After the update from a version without this conversion**, the app looks once at each stored history. If the sensor does not report in kWh or °C, the file is converted, or started again if the unit is smaller than MJ, because most of those values were dropped before. The old file is kept as `<name>.before-units`. While Home Assistant does not show a unit for a sensor, its file is used as it is but not written; after a day it is taken to be in kWh or °C. Home Assistant shows a notification, and the forecast comes back after a new model is trained. The app remembers in `units.json` that this is done; do not delete that file.

### Damaged files

The app keeps its history, model, and schedule in files that Home Assistant cannot restore. It protects them like this:

- A file is written completely under a temporary name first and then replaces the old one, so a restart or a full disk cannot leave half a file.
- If a file is damaged, the app keeps using what can still be read. It saves a copy of the damaged file next to it as `<name>.damaged-<date>-<time>` (at most three per file) and shows one Home Assistant notification with the names.
- If a file cannot be read at all, for example because of a storage error, the app does not write to it and tries again later. A retrain that needs the file is skipped, and the current model stays in use.
- The same applies if a history file has content but no usable row. The notification then says that training waits: restore the file from a backup, or delete it to start again with the last 30 days from Home Assistant.
- Model files that come from two different training runs are not used together. The app goes on with the newest archived model that loads and starts a new training.

Times in the history files must look like `2026-01-31 14:00:00`. If you edit a file with a spreadsheet program, check that it did not change them: rows with other formats are dropped.

After such a notification, check the free space and the health of the disk. If you can repair a copy, stop AppDaemon, put it back under the original name, and start AppDaemon again. You can delete the copies at any time.

### What happens during an outage

| Problem | What the app does |
|---------|-------------------|
| No successful update for 3 hours | The forecast sensors become `unavailable`, so nothing plans with an old forecast, and `get_scenario` gives no result. They return with the next successful update; the scenario sensors return with the next `get_scenario` that publishes. With `mqtt_discovery`, a scenario also expires about 3 hours after it was published. |
| Restart of AppDaemon | A forecast younger than 3 hours stays. An older one, or any forecast without a usable model, is `unavailable` until the first successful update. |
| Restart of Home Assistant or the MQTT broker | With `mqtt_discovery`, all entities are sent again. After a restart of the broker, their last values follow at once; after a restart of Home Assistant, with the next update about 2 minutes later. |
| Weather forecast not reachable | The last weather forecast is used while it is recent enough. After that, typical values replace the weather. |
| Weather archive not reachable during a retrain | No training, because a model trained without weather would be worse. The current model stays in use. |
| Retrain fails for any reason | The current model and everything learned with it stay unchanged. The app tries again after 6 hours, or every hour if there is no model yet. |
| No successful retrain for 24 hours, or no model at all | One Home Assistant notification with the reason. It disappears after the next successful retrain. |
| You go back to an older version of the app | Delete `forecast_state.json` next to `energy_history.csv` before you update again; otherwise Home Assistant can show old forecasts once. |
| You roll back the model | For 24 hours, neither an early retrain nor a restart brings a new model. The weekly retrain and `RELOAD_ENERGY_MODEL` still do, and so does a restart if a model file cannot be used, the ML libraries have a different version than at the training of the restored model, or a retrain has failed since the rollback. |

An early retrain looks only at forecasts made by the current model and needs at least 24 of them with actual consumption, so a new model is not judged by the mistakes of the previous one.

### Fallback chain

- **Corrupt model pickle**: if the SHA-256 sidecar check fails at startup, a warning is logged, the newest archived model that loads is used, and a retrain is started automatically.

---

## Backfilling history

If you have existing Home Assistant data you want to import before the first training run, use the included backfill tool. It reads directly from the HA SQLite database (no REST API, no token required) and can import up to one year of hourly data.

**1. Add to `apps.yaml` temporarily:**
```yaml
energy_history_backfill:
  module: energy_forecast.energy_history_backfill
  class: EnergyHistoryBackfill
  energy_sensor: sensor.your_grid_import_sensor
  ha_db_path: /homeassistant/home-assistant_v2.db  # adjust path for your setup
  # energy_unit: MWh  # only if the unit of the statistics is wrong or missing
  # timezone: Europe/Zurich  # only needed if AppDaemon's timezone differs from HA's; warns on mismatch
  # cache_path: /path/to/energy_history.csv  # only if the main app has cache_path: the same value
```

Common database paths:

| Setup | Path |
|-------|------|
| HAOS add-on | `/homeassistant/home-assistant_v2.db` |
| HAOS (older) | `/config/home-assistant_v2.db` |
| Docker | `/config/home-assistant_v2.db` |

**2. Restart AppDaemon.** Watch the log for:
```
Retrieved N raw statistic rows from DB.
After diff & filtering: N clean hourly rows.
Saved N rows to <path>/energy_history.csv (+N rows added). Range: YYYY-MM-DD → YYYY-MM-DD.
Backfill complete — remove 'energy_history_backfill' from apps.yaml and delete energy_history_backfill.py.
```

**3. Remove the backfill entry** from `apps.yaml` and delete `apps/energy_forecast/energy_history_backfill.py` from your AppDaemon apps directory. The main app will now have a full training set.

> **Note:** The backfill tool requires the energy sensor to have `state_class: total_increasing` and to have been tracked by the HA recorder. The `statistics` table (never purged by HA) is used — not the short-lived `states` table. It resolves its timezone the same way the main app does (`timezone:` config key, else HA's own timezone, else `Europe/Zurich`) and logs a WARNING if the two disagree.

---

## Weather sources

| Source | Used for | Requires |
|--------|----------|----------|
| [Open-Meteo Archive](https://open-meteo.com/) | Historical weather for training | Nothing (free, no key) |
| [SRG-SSR Forecast API](https://developer.srgssr.ch) | 7-day hourly forecast | Free API key |
| [Open-Meteo Forecast](https://open-meteo.com/) | Forecast fallback | Nothing (free, no key) |

Both SRG-SSR and Open-Meteo provide temperature, precipitation, sunshine, and wind data. SRG-SSR offers higher spatial resolution for Swiss locations. When SRG-SSR credentials are configured, the app resolves the nearest weather station from your `latitude`/`longitude` (via the v2 `/geolocations` endpoint), then fetches a 7-day hourly forecast from `/forecastpoint/{id}`. Open-Meteo is supplemented for cloud cover and direct radiation, and to anchor the 3-day rolling temperature feature with measured history. If credentials are not configured, or if any SRG-SSR request fails, Open-Meteo is used automatically. If Open-Meteo is down as well, see [What happens during an outage](#what-happens-during-an-outage).

---

## EV charging detection

Any hour where gross grid import exceeds `ev_charging_threshold_kwh` (default 7 kWh/h) is classified as an EV charging session. The fixed charger load (`ev_charger_kw`, default 9 kW) is subtracted from those hours before training, leaving the concurrent household baseline (lighting, cooking, etc.) intact.

This means the model trains on the true household signal even on days with EV sessions. The raw detected EV kWh are published separately as `sensor.energy_forecast_ev_today` and `sensor.energy_forecast_ev_yesterday`.

Tune the threshold in `apps.yaml` to match your charger and household ceiling. The default 7 kWh/h suits a 9–11 kW charger with a household ceiling below 6.5 kWh/h.

**Solar-surplus wallboxes** charge at variable power tracking the PV surplus, so grid import never rises enough to trigger the threshold. For these setups, configure `ev_charging_sensor` with a cumulative kWh meter from the wallbox (e.g. `sensor.wallbox_total_energy`). Actual sensor readings replace threshold inference within the sensor's recorded coverage window; the threshold fallback is used automatically for any training history outside that window — both before the sensor was installed and after its most recent cached reading — so switching to a wallbox meter mid-history doesn't un-exclude EV sessions recorded before it existed or misclassify any gap after its last update.

---

## Solar PV + battery

If your home has solar panels and/or a home battery, the raw grid-import sensor understates true household consumption — solar self-consumption and battery cycling are invisible to the meter. The four optional sensors below correct the training target so the model learns actual household energy use, not just grid draw:

```
total_consumption = grid_import − grid_export
                    + solar_production
                    − battery_charge + battery_discharge
```

Any subset can be configured — e.g. solar-only without a battery, or just `grid_export_sensor` to cancel self-consumption. Sensors not configured are treated as zero.

**Sensor requirements:** all sensors must be *cumulative* energy entities (`device_class: energy`, `state_class: total_increasing`). If your inverter only exposes instantaneous power (W or kW), create a **Riemann sum integration helper** in HA first (**Settings → Helpers → Add helper → Riemann sum integral**).

### Hardware examples

**SolarEdge Modbus Multi** (entity names are user-defined in the integration):
```yaml
solar_production_sensor:  sensor.solaredge_ac_energy_kwh
grid_export_sensor:       sensor.solaredge_exported_energy_kwh
battery_charge_sensor:    sensor.solaredge_battery_charge_kwh    # may need Riemann sum
battery_discharge_sensor: sensor.solaredge_battery_discharge_kwh
```

**Enphase Envoy** (replace `SERIAL` with your gateway serial number):
```yaml
solar_production_sensor:  sensor.envoy_SERIAL_lifetime_energy_production
grid_export_sensor:       sensor.envoy_SERIAL_lifetime_net_energy_production
battery_charge_sensor:    sensor.envoy_SERIAL_lifetime_battery_energy_charged
battery_discharge_sensor: sensor.envoy_SERIAL_lifetime_battery_energy_discharged
```

**Backward compatibility:** Omitting all four keys produces no behaviour change. The feature activates only for sensors that are explicitly configured.

---

## Sub-energy sensors

The optional `sub_energy_sensors` list lets you give the model appliance-level context — instead of seeing only the aggregate grid import, it can also see how much the heat pump or dishwasher consumed at the same hour yesterday and last week.

```yaml
sub_energy_sensors:
  - sensor.heat_pump_energy_kwh
  - sensor.dishwasher_energy_kwh
```

For each sensor the model gains four features:

| Feature | Value | Activation |
|---------|-------|------------|
| `sub_<name>_lag_24h` | kWh consumed at the same hour yesterday | always |
| `sub_<name>_lag_168h` | kWh consumed at the same hour last week | ≥ 268 h of sub-sensor history |
| `sub_<name>_active_24h` | 1 if the appliance had any non-zero reading in the past 24 h, else 0 | always |
| `sub_<name>_runs_7d` | Number of on/off cycles (0 → >0 transitions) in the past 7 days | always |

**Requirements:**
- The sensor must be a `total_increasing` cumulative kWh meter (same type as `energy_sensor`). Power sensors (W or kW) must first be integrated into a kWh template helper in HA.
- Hours when the appliance is off appear as 0 kWh (not excluded), so the model correctly learns that a zero-lag means the appliance was idle.
- Each sub-sensor gets its own CSV cache file (`sub_<name>.csv`) in the same directory as the main energy cache.

**How many sensors?** 3–5 is a practical limit — each sensor adds 4 feature columns and a separate HA history fetch on every retrain and hourly update.

**Backward compatibility:** Omitting `sub_energy_sensors` (or leaving it commented out) produces no behaviour change. Old model files without sub-sensor features load cleanly and continue to work.

---

## Daily Regime Clustering (optional)

Daily Regime Clustering explicitly extracts 24-hour energy consumption patterns (regimes) and uses them as a stable baseline for the hourly model. This is especially useful for homes with distinct routines (e.g., Workday vs. Home Office vs. Weekend).

### Configuration

Add the following to `apps.yaml` (requires `scikit-learn`):

```yaml
  enable_regimes: true   # default: false
  regime_count: 5        # default: 5
```

### How it works

1.  **Clustering**: The system takes your historical 24-hour consumption profiles — with EV charging hours removed — and groups them into $K$ regimes using K-Means. Using EV-subtracted data ensures regimes capture genuine household shape patterns (workday rhythm, weekend rhythm, high-heating days) rather than EV session timing.
2.  **Regime Predictor**: A secondary classifier is trained to predict which regime a given day belongs to, based on the **weather forecast** and the **calendar**.
3.  **Feature Integration**: For the 48-hour forecast, the system predicts the regime for "Today" and "Tomorrow" and passes the expected 24-hour profile as a strong hint (`regime_kwh`) to the main forecast model.

**Dependency Note:** This feature requires `scikit-learn`. If the package is missing or the feature is disabled, the system falls back gracefully to standard hourly forecasting without any characteristically different behaviour.

### Auto-K (automatic cluster count)

Set `regime_count: 0` to let the system pick the number of regimes automatically:

```yaml
  enable_regimes: true
  regime_count: 0   # auto-select K ∈ [2, 8] via inertia elbow (experimental)
```

**How it works:** The system fits K-Means at each K from 2 to 8 and picks the K where the marginal inertia drop is steepest (the "elbow"). The RegimePredictor OOB accuracy is logged as an informational metric but does not influence the selection. Falls back to K=2 when fewer than 14 days of history are available.

**When to use it:** Homes with an irregular or evolving routine benefit from Auto-K — the system discovers the right number of patterns rather than over- or under-clustering. For stable, well-understood routines, a fixed `regime_count` is still preferable as it gives you direct control.

---

## Vacation / Away mode

When you go on holiday your household consumption drops significantly — the model would otherwise see those low-consumption days as noise and regress toward them over time. The vacation/away feature teaches the model that these are distinct conditions by adding an `is_away` binary flag to every training row and every prediction row.

### Configuration

Add the optional keys to `apps.yaml`:

```yaml
  # Vacation / away mode (optional).
  away_mode_entity: input_boolean.vacation_mode
  away_return_entity: input_datetime.vacation_return   # optional; requires away_mode_entity
```

| Key | Required | Description |
|-----|----------|-------------|
| `away_mode_entity` | No | Entity ID of a `input_boolean` (or any boolean-like entity). When its state is `"on"`, `is_away` is set to 1 for training rows and prediction rows alike. |
| `away_return_entity` | No | Entity ID of an `input_datetime`. When set, `is_away` flips back to 0 at the configured return hour within the 48-hour forecast window. Requires `away_mode_entity`. |

### How it works

- During training, every historical hour when `away_mode_entity` was `"on"` is labelled `is_away = 1`. The model learns that those hours have characteristically lower consumption.
- During prediction, if `away_mode_entity` is currently `"on"`, all 48 forecast hours are initially marked `is_away = 1`.
- If `away_return_entity` is also set and contains a valid future datetime within the 48-hour window, the hours from the return time onward are flipped back to `is_away = 0` — so the forecast transitions from vacation-level to normal consumption at the expected return hour.

**Backward compatibility:** Omitting both keys (or leaving them commented out) produces no behaviour change — `is_away` defaults to 0 for all rows and the model behaves identically to prior versions.

---

## Occupancy / Presence

The occupancy feature improves forecast accuracy by counting how many people are currently at home. This allows the model to learn consumption patterns correlated with household presence (e.g. lighting, cooking, or manual HVAC overrides).

### Configuration

Add the optional `presence_sensors` key to `apps.yaml`. It accepts a list of Home Assistant `person` or `device_tracker` entities:

```yaml
  # Occupancy / Presence (optional).
  presence_sensors:
    - person.alice
    - person.bob
    - device_tracker.guest_phone
```

### How it works

- **State counting**: At each hour, the app checks the state of every entity in `presence_sensors`. Any entity in the `"home"` state adds 1 to the `people_home` feature. All other states (including `unavailable` or `unknown`) add 0.
- **Training**: The app fetches up to 30 days of historical state for these entities to build the `people_home` training column.
- **Prediction**: For the 48-hour forecast window, the current occupancy count is held constant (broadcast) across all future hours. The model uses this to adjust its baseline prediction.

---

## Baseline / Passive mode

When `baseline_mode: true` is set, the model trains on and predicts only the *household baseline* — total consumption minus all `sub_energy_sensors`. This removes the stochastic noise of controllable appliances (dishwasher, washing machine, etc.) from the training signal, which typically lowers baseline MAE and makes `predict_scenario()` deltas more interpretable (the delta is the *net addition* of a scheduled run, not a difference against a noisy aggregate).

### Configuration

```yaml
  baseline_mode: true      # subtract sub_energy_sensors from target
  sub_energy_sensors:
    - sensor.dishwasher_energy_kwh
    - sensor.washing_machine_energy_kwh
    - sensor.heat_pump_energy_kwh
    - sensor.dhw_energy_kwh
  # Keep heating/DHW in the baseline model; only subtract schedulable appliances:
  baseline_included_sensors:
    - sensor.heat_pump_energy_kwh
    - sensor.dhw_energy_kwh
```

`sub_energy_sensors` must be configured for `baseline_mode` to have any effect. Without sub-sensors the flag is a no-op.

`baseline_included_sensors` (optional) lets you selectively keep certain sub-sensors in the training target. Sensors in this list are **not** subtracted from `gross_kwh`, even when `baseline_mode: true`. This is useful when you want the model to learn heating and DHW patterns (which are well-correlated with weather features) while still removing the stochastic noise of schedulable appliances.

### How it works

- **Training**: each training row's target (`gross_kwh`) has the same-hour sum of all `sub_energy_sensors` subtracted before fitting.
- **Prediction**: the baseline forecast is returned as-is; `predict_scenario()` then *adds* the learned appliance run profile for each scheduled appliance on top.
- **MAE reporting**: `sensor.energy_forecast_model_mae` reflects baseline MAE (lower than gross MAE). Scenario sensors reflect the composite (baseline + appliances) forecast.

**Backward compatibility:** Omitting `baseline_mode` (or setting it to `false`) produces no behaviour change.

---

## Thermal & DHW modeling

Stage 2 adds two intent-driven features that allow the model to anticipate HVAC and domestic hot water heating cycles *before* they start, rather than relying on lagged consumption alone.

| Feature | Source | Description |
|---------|--------|-------------|
| `thermal_pressure` | `climate_entities` | Mean of (setpoint − current temperature) across all configured climate entities. High values indicate the heating system will run soon. 0 when no entities configured. |
| `dhw_pressure` | `dhw_buffer_sensor` | Heat-loss urgency: `1 / (max(0.5, buffer_temp − 40) + 1)²`. Rises steeply as the DHW buffer cools toward the reheat threshold (~40 °C). 0 when not configured. |

Both features are zero-safe — omitting the config keys leaves them at 0 for all rows, producing no behaviour change.

### Configuration

```yaml
  # Stage 2: Thermal & DHW intent (all optional)
  climate_entities:
    - climate.living_room
    - climate.bedroom
  dhw_buffer_sensor: sensor.dhw_buffer_temperature
  heating_system_active_entity: binary_sensor.heating_season  # optional
```

| Key | Required | Description |
|-----|----------|-------------|
| `climate_entities` | No | List of HA `climate` entity IDs. Each entity contributes its `(setpoint − current_temp)` delta to `thermal_pressure`, weighted by `climate_room_areas`. |
| `climate_room_areas` | No | Dict of `entity_id: area_m2`. Rooms not listed default to 15 m². |
| `dhw_buffer_sensor` | No | Entity ID of a temperature sensor measuring the DHW buffer (°C). |
| `heating_system_active_entity` | No | Binary sensor or `input_boolean` that is `"on"` only when the heating system is permitted to run. Used for τ calibration and `thermal_pressure_cop`. |

### How it works

- `ha_data.py` fetches climate and DHW history via `fetch_climate_history()` / `fetch_generic_sensor_history()` at each retrain and caches it alongside the main energy CSV.
- `model.py` merges these time series into the training dataframe and computes `thermal_pressure` and `dhw_pressure` per row before fitting.
- At prediction time the same logic applies to the 48-hour forecast window, using current sensor states.

**Backward compatibility:** All config keys are optional. Omitting them leaves all thermal features at 0 and the model behaves identically to prior versions.

### Advanced thermal features

The following features activate when the corresponding sensors are configured and enough history has accumulated:

| Feature | Requires | Description |
|---------|----------|-------------|
| `thermal_pressure` | `climate_entities` | Area-weighted mean (setpoint − current temp) across all rooms (°C·h). Projects forward using RC-ODE for hours >2h ahead — eliminates the zero-fill problem for distant forecast hours. |
| `thermal_pressure_max` | `climate_entities` | Largest per-room deficit at each hour. Captures the room requiring the most heating even when the average is mild. |
| `thermal_pressure_std` | `climate_entities` (≥2) | Standard deviation of per-room deficits. Non-zero when rooms are at very different temperatures (e.g. one room cold, others warm). |
| `thermal_pressure_cop` | `climate_entities` + `heating_system_active_entity` | `thermal_pressure / COP(T_outdoor)` — expresses the same heating deficit in *electrical urgency*: a 1°C deficit costs ~2× more electricity at −10°C than at +10°C outdoors. Denominator clamped at 0.5. |
| `weighted_solar_gain` | weather (`direct_radiation_wm2`) | Direct radiation weighted by a half-cosine window peaking at 13:00, zero outside 09:00–17:00. Captures south-facing passive solar gain that reduces actual heating demand even when `thermal_pressure` is high. |
| `dhw_pressure` | `dhw_buffer_sensor` | Heat-loss urgency: `1 / (max(0.5, buffer_temp − 40) + 1)²`. Rises steeply as the DHW buffer cools toward its reheat threshold. |

**τ calibration** (building thermal time constant): when `heating_system_active_entity` is configured, the model periodically fits a log-linear OLS on passive-cooling windows (periods where the heating system is confirmed off and indoor temperature decays freely). The resulting τ (hours) scales `thermal_pressure` to express heating urgency in °C/h rather than a static °C delta. τ is persisted in `meta.pkl` and survives AppDaemon restarts; falls back to 24h if calibration fails or `heating_system_active_entity` is absent.

---

## Physics model — DHW and override modelling (optional)

The thermal physics model (`apps/energy_forecast/physics.py`) models the DHW tank (schedule
inference, legionella cycles, standing losses, committed overrides), detects open-window
anomalies. Its one numeric output into the forecast is the
deterministic DHW **override delta**, added to the published forecast after the model has run
(and subtracted from the training target for hours with a committed override). It no longer
models space heating, and no longer feeds a `physics_kwh` feature to LightGBM.

**Enabling vs disabling:** Omitting the `physics:` block leaves behaviour unchanged. Adding even
an empty `physics: {}` activates the feature.

### Removed with the physics heating removal

The physics space-heating model, the `physics_kwh` feature, Phase 2 residual training and the
`UA_eff` heating calibration were removed. Delete these from `apps.yaml` (they are ignored if
left, with no error):

- `physics.use_physics_residual`, `physics.internal_gains_fraction`, `physics.cop_sensor`, `physics.heating_curve_sensor`
- Sensors `sensor.energy_forecast_physics_base_today` and `sensor.energy_forecast_ml_adjustment_today` (retired automatically at startup)
- The `model_phase` attribute on `sensor.energy_forecast_today`

Unchanged: the `physics:` block itself, `energy_forecast/get_scenario`, `energy_forecast/set_dhw_schedule`
and `energy_forecast/recalibrate_physics`, and all other sensor names.

### Configuration

```yaml
  physics:
    dhw_tank_temp_sensor: sensor.dhw_tank_temperature        # optional: DHW tank °C
    heating_buffer_temp_sensor: sensor.heating_buffer_temp  # optional: buffer °C
    room_thermostats:                                        # optional: accepted for config compatibility; only unit-validated, no forecast consumer
      - climate_entity: climate.living_room
        temp_sensor: sensor.netatmo_living_room_temp
        area_m2: 35
    heating_sub_meter_sensor: sensor.hp_space_heating_kwh   # optional: space-heating-only kWh meter (heating label for learned thresholds)
    dhw_tank_volume_l: 200         # optional (default shown)
    dhw_power_w: 4000              # optional (default shown)
```

All sub-keys are optional. See the [Parameter reference](#parameter-reference) for the full list.

### What it does

| Feature | Description | Requires |
|---------|-------------|----------|
| `heating_buffer_temp` | Heating buffer temperature (°C) as a direct feature — captures buffer thermal state without requiring the model to infer it from lags | `heating_buffer_temp_sensor` |

The feature is added only when the sensor data is available for that training row — never a constant-zero placeholder.

### Automatic calibration

`train()` checks whether the DHW calibration is current. If stale (calibrated more
than one training cycle ago), it runs a fresh calibration pass before feature engineering, using
a holdout cutoff consistent with the existing MAE holdout. You can also trigger recalibration on
demand via the AppDaemon service:

```
service: appdaemon/energy_forecast_recalibrate_physics
```

Call it from **Developer Tools → Services** or from an automation. Logs a WARNING if `physics:`
is not configured.

### Committing a DHW schedule override

`energy_forecast/set_dhw_schedule` persists a DHW/legionella schedule override to the physics
model, bypassing the automatic-calibration instability guard (the same guard that would otherwise
reject a newly inferred legionella time slot that swings too far from the previous one):

```yaml
service: appdaemon/energy_forecast_set_dhw_schedule
data:
  dhw_schedule:
    legionella: ["2026-06-25", 10]   # [date string, hour]
```

`get_scenario` ignores its `dhw_schedule` kwarg (see [Scenario / What-If API](#scenario--what-if-api)).
This override is **committed** — it is written to `physics_schedule.json` as `committed_override`
and persists across restarts until overwritten. `get_scenario` keeps answering after a commit and
reads the override at prediction time; the next hourly cycle publishes the new schedule.
It does **not** invalidate any scenario cache kept by a consuming app (see the caller cache
contract above) — flush that separately after a successful call. Logs a WARNING and no-ops if
`physics:` is not configured or `dhw_schedule` is not a dict.

### Open-window down-weighting

When `climate_entities` are configured, the physics model's open-window detector flags training
hours that show a single-hour temperature shock (a sharp drop followed by recovery in a single
hour). These hours are down-weighted to **0.5×** their normal exponential sample weight — they are
not excluded, but their influence on the model is halved so genuine open-window events do not
distort lag-feature learning.

> **Known limitation:** the detector only catches *single-hour* shocks — each hour's expected
> temperature is re-anchored to the previous hour's actual reading, so it "forgives" itself every
> step. A window left slightly ajar for several hours (gradual, multi-hour drift) will NOT be
> reliably flagged, since no single hour's residual stands out from the rest. Only sharp,
> one-hour anomalies are detected.

### Model-artifact portability

If a model was trained with `heating_buffer_temp` in its feature set but the sensor goes
offline, prediction does not crash. The missing column is filled with `0.0` and a WARNING is
logged. A model trained before the physics heating removal that still lists `physics_kwh` gets it filled with `0.0`
silently until the next retrain. This applies to `predict()`,
`predict_intervals()`, and `shap_summary()`.

### Known limitations

- `energy_forecast/get_scenario` accepts `dhw_schedule` for call-shape compatibility but
  **ignores** it (DEBUG log); the returned forecast carries no DHW energy delta. A consuming
  app (e.g. `ha-energy-manager`) must add its own cycle energy.

---

## MQTT Discovery (optional)

> **Breaking change — entity ID format:** Enabling MQTT Discovery changes all sensor entity IDs:
> ```
> OLD (set_state mode):  sensor.energy_forecast_today
> NEW (MQTT mode):       sensor.ha_energy_forecast_energy_forecast_today
> ```
> Update all automations, dashboards, and template sensors before enabling. Switching back to `set_state` mode restores the old IDs but leaves the MQTT entities in the entity registry until you delete them manually.

By default the app publishes all sensors via AppDaemon's `set_state()` API, which writes values to the HA **state machine** only. This means sensors appear in **Developer Tools → States** and can be used in dashboards and automations, but they are **not** registered in the **entity registry** — so you cannot assign them to an area, add labels, or rename them from the HA UI.

Enabling MQTT Discovery registers every sensor as a proper HA entity under a single **HA Energy Forecast** device, unlocking:
- Area assignment (persists across restarts)
- Labels and aliases
- UI renaming without breaking automations

### Prerequisites

1. **MQTT broker** — Mosquitto is the standard choice. Install it as an HA add-on via **Settings → Add-ons → Mosquitto broker**.
2. **AppDaemon MQTT plugin** — add the following block to `appdaemon/appdaemon.yaml`:

```yaml
plugins:
  MQTT:
    type: mqtt
    namespace: mqtt
    client_host: 192.168.1.x   # ← your broker IP or hostname
    client_port: 1883
```

> **Note:** If your broker requires authentication add `client_user` and `client_password` to the plugin block. See the [AppDaemon MQTT plugin docs](https://appdaemon.readthedocs.io/en/latest/AD_API_REFERENCE.html#mqtt) for all options.

### Enabling MQTT Discovery

Add these keys to `apps.yaml`:

```yaml
energy_forecast:
  # … existing keys …

  # ── MQTT Discovery ──────────────────────────────────────────────────────
  mqtt_discovery: true
  # mqtt_namespace: mqtt            # must match the namespace in appdaemon.yaml
  # mqtt_discovery_prefix: homeassistant   # change only if HA uses a custom prefix
```

Restart AppDaemon. After a few seconds, the device **HA Energy Forecast** appears in **Settings → Devices & Services → MQTT → Devices**.

### What gets registered

All sensors are registered at startup. The 6 prediction-interval sensors (`*_low` / `*_high`) are registered on the **first hourly update after the quantile models finish training** — typically within an hour of the initial retrain. It is normal for these sensors to be absent for the first ~1 hour after startup.

| Sensor group | Count |
|---|---|
| Forecast totals (`next_1h`, `next_3h`, `today`, `tomorrow`) | 4 |
| Hourly forecast (`hourly`) | 1 |
| 3-hour blocks (today + tomorrow) | 16 |
| EV actuals (`ev_today`, `ev_yesterday`) | 2 |
| Model diagnostics (`model_mae`, `mae_7d/30d`, `relative_mae_7d/30d`, `block_mae_7d/30d`, `daily_bias_7d/30d`) | 9 |
| Setup status | 1 |
| Anomaly detection (`unusual_consumption`) | 1 |
| Thermal pressure (`thermal_pressure_net`) | 1 |
| Prediction intervals (`*_low`/`*_high`) | 6 (lazy) |
| **Total** | **41** |

### Availability

When AppDaemon starts it publishes `online` to the availability topic. When AppDaemon stops cleanly, it publishes `offline` and all sensors show **Unavailable** in the HA UI automatically.

### Reverting to set_state() mode

Set `mqtt_discovery: false` (or remove the key). The app reverts to writing directly to the HA state machine. Previously registered MQTT entities remain in the entity registry until you delete them manually from **Settings → Devices & Services → MQTT**.

---

## Dashboard Setup

Dashboard YAML files are in the `dashboard/` directory. To import them into Home Assistant:

1. In HA, go to your dashboard → edit mode → **Add card → Manual**.
2. Paste the contents of the desired YAML file.
3. Edit any entity IDs marked with `# ← EDIT` to match your installation.

**Required custom cards** (install via HACS → Frontend):
- [`custom:mushroom-entity-card`](https://github.com/piitaya/lovelace-mushroom) — compact entity tiles
- [`custom:mini-graph-card`](https://github.com/kalkih/mini-graph-card) — sparkline graphs for MAE and forecast history

> **Note:** `dashboard/dashboard.yaml` contains placeholder entity IDs (EV battery, heat pump sensors) marked `# ← EDIT`. Replace them with your own before importing.

---

## Troubleshooting

**Quick sanity check:**

| Check | Expected |
|-------|----------|
| `sensor.energy_forecast_setup_status` | `ok` |
| `sensor.energy_forecast_model_mae` | a numeric value (kWh) |
| AppDaemon log | `HA Energy Forecast ready.` |

---

**App starts but sensors are `unavailable` for more than 5 minutes**
- Check the AppDaemon log for `Retraining failed` or `Sensor update failed` errors.
- Verify `energy_sensor` is correct and returns a numeric state.

**`No history found in HA or Cache` error**
- The sensor has no state history in HA and the CSV cache is empty or missing.
- Use the [backfill tool](#backfilling-history) to import history from the HA SQLite DB.

**`Insufficient history (N h). Skipping.`**
- Fewer than 48 hours of data are available (training additionally needs ≥ 100 clean rows). The app tries again every hour. Normal on a new install — history accumulates automatically.
- **New installs:** run the [backfill tool](#backfilling-history) to import existing HA history before the first training run. Without it, you will not receive a forecast until at least 48 hours of history and 100 clean hourly rows have been collected.

**`ML engine: sklearn GBR` instead of LightGBM**
- LightGBM failed to install — typically armv7, which has no prebuilt LightGBM wheel on PyPI.
- The sklearn fallback is fully functional. If you want LightGBM, confirm your architecture has a wheel available (amd64/aarch64 do; armv7 doesn't).
- On armv7: remove `lightgbm` from `python_packages` in the add-on configuration to avoid a failed install attempt.

**Forecast accuracy is poor in the first few weeks**
- The model needs at least a few weeks of data to learn daily and weekly patterns. Use the backfill tool to give it a head start.
- Check `sensor.energy_forecast_model_mae` — as a rough guide, MAE below ~15% of your average hourly consumption suggests a well-fitted model. Example: a household averaging 2 kWh/h has a 15% target of 0.3 kWh/h. To compute your baseline: find your daily kWh total (e.g. from `sensor.energy_forecast_today` after a normal day) and divide by 24.
- If `sensor.energy_forecast_setup_status` is `ok` but MAE is stuck high: check the AppDaemon log for `Retraining failed`, verify your `energy_sensor` returns a numeric state, and check that `energy_history.csv` is growing in size.

**DST fall-back warning in the log**
- `DST fall-back: N rows share M duplicate naive timestamp(s) after merge` appears on the last Sunday of October. This is informational — the merge still completes correctly; no action required.

**CSV health check warnings**
- After the weekly retrain or during history merge, you may see `WARNING` logs mentioning:
  - `non-monotonic timestamps` — energy meter readings out of order; usually a sensor reset or time jump.
  - `gap detected` — more than 2 hours between consecutive readings; DST transitions are excluded.
  - `out-of-range gross_kwh` — readings above 50 kWh/h (spike filter should have caught it).
- These are diagnostic only and do not stop training. Common causes: sensor reset, power failure during DST, manual meter restart. Check the timestamps and decide if correcting the CSV cache is necessary.

**`Could not fetch recent actuals for lag features`**
- HA history fetch failed. The sensor update proceeds without lag features; the model fills them with training-set medians.
- Sporadic occurrences (once every few days) are normal — HA sometimes times out on large history fetches. No action required.
- If this appears every hour: check HA recorder configuration and database size. A very large `home-assistant_v2.db` can cause persistent history fetch timeouts.

---

## Security notes

- `apps.yaml` is **gitignored**. Copy from `apps.yaml.example` and fill in credentials locally. Never commit the live file.
- SRG-SSR credentials are optional. If you don't use them, no credentials are needed anywhere.
- The backfill tool accesses the HA SQLite database directly (read-only) — ensure AppDaemon has file read access to the DB path.

---

## Licence

[MIT](LICENSE) © 2026 Martin Zenker
