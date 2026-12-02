# Energy Insights — Vision (north star)

**Status:** vision, 2026-12-01. Not a design spec — stages below get their own spec/plan when started.

## The idea

Tell the user, in one plain sentence, how their consumption is changing — and make that sentence honest by accounting for the weather.

> "Compared with a year ago you used 8 % less energy, but it was 4.2 °C warmer — weather-adjusted that is 6 % more."

**End state:** at least one new, true and non-trivial insight per day.

## Principles

1. **Weather-adjusted first.** Raw kWh comparisons mostly tell you the weather changed. Every comparison is against what the reference period would predict *at the current weather* (energy signature: kWh/day vs heating degree-days). Raw numbers appear only to make a contrast ("…despite…").
2. **Only say what is significant.** An insight is shown only when its uncertainty interval excludes zero and the effect is large enough to matter. A day with no true insight gets no insight rather than a made-up one. "At least one per day" is reached by widening *what* is analysed and by queueing surplus insights for quieter days (see Delivery), never by lowering the bar.
3. **Say what changed, not why.** hef can't see occupancy, new appliances or thermostat changes. Attribute to measured parts (heating, hot water, appliances, base load) where sub-meters exist; never guess causes.
4. **Built on hef's cleaned data, not on its forecasts.** Input is the same target hef trains on (excluded ranges removed, solar/battery corrected, EV removed) plus the weather archive. The ML model is not used for comparisons — a linear signature is explainable and robust.
5. **Opt-in, separate from forecasting.** Insights must never change the forecast or hef's sensor contract.

## Insight families (growing over time)

| Family | Example | Needs |
|---|---|---|
| Week over week | "Last 7 days: 9 % more than your previous 4 weeks would predict at this weather." | ~5 weeks history |
| Month over month | "Last 4 weeks: 7 % less than the 4 weeks before, weather-adjusted." | ~8 weeks |
| Year over year | "…a year ago … but it was 4.2 °C warmer — weather-adjusted 6 % more." | ≥ 13 months |
| Components | "Heating energy is up 12 % weather-adjusted; everything else unchanged." | sub-meters |
| Heating sensitivity vs base load | "Each colder degree now costs 0.4 kWh/day more than last winter." | heating-season data |
| Records | "Yesterday was your lowest-consumption day of the last 365 days." / "Highest heating day since recording began." | see below |
| Later candidates | night-time base load / standby drift, hot water per day, appliance runs per week, longest streaks | case-by-case |

Short histories must still get value: WoW/MoM work after a few weeks, YoY switches on by itself after a year.

### Records

Highest / lowest per scope — **this calendar year**, **last 365 days**, **lifetime** (since history start) — for daily total and per component, later also weekly totals and weather-adjusted values ("lowest weather-adjusted week ever"). Records are facts, so they need no significance test, but they need a **maturity guard**: in the first weeks of the history or of a calendar year almost every day is a record. A scope only produces records once it covers enough days (e.g. ≥ 90 days of history; calendar-year records not before ~March), and the 365-day and lifetime scopes are reported once, not three times, while they are still the same period.

## Delivery: a queue, not a daily quota

Detection and display are separate. Analysis can find several insights on one day and none on the next; insights go into a queue and are shown one at a time.

- **Shelf life by horizon.** Each insight carries an expiry that matches its time scale: short-term ones (records about yesterday, week-over-week) are shown the same or next day or dropped; long-horizon ones (month-over-month, year-over-year, heating sensitivity) stay valid for days to weeks and fill quiet days.
- **Priority.** Fresh short-term insights first, then by strength (effect size relative to its interval, record rank / scope), then age. An insight superseded by a newer one of the same kind and component is dropped (no stale week-over-week from last Tuesday).
- **No repetition.** The same finding is not shown again unless it has materially changed.

## Architecture end state

- Second AppDaemon app in this repo (`apps/energy_insights/`), own `apps.yaml` entry, opt-in. Reads hef's cleaned history through shared code — a cache-format change breaks a test, not production. Ships with the same HACS install.
- Output: one sensor (latest insight as state, recent insights + numbers as attributes) and optionally a notification.
- A separate repo only if it becomes independent of hef (e.g. reading HA long-term statistics directly) and non-hef users ask for it.
- Timing: after v1.0 (new sensors must not restart the v1.0 stability clock).

## Stages

0. **Offline feasibility** (2026-12-01, stages 0 + 0b — see `docs/superpowers/plans/2026-12-01-energy-insights-stage0b.md`: bias fixed by a 2-day smoothed HDD plus trailing self-calibration; records and delivery queue simulated; queue shows an insight on 13.6 % of days, so more families are needed; stage 0c 2026-12-02 — `docs/superpowers/plans/2026-12-02-energy-insights-stage0c.md`: SPC rules on daily residuals, night base load, weekly records, season-transition and extrapolation guards; 13.8 % of days, false alarms removed, long-horizon kinds wait for year 2; stages 0d–0f 2026-12-02: known battery break, low-priority minor records, plain week/month and month-to-date comparisons, base load against heating use (circulation pump), heat-pump COP from HA statistics; 44.2 % of days) — `scripts/analyze_energy_signature.py` on `data/` (plan `docs/superpowers/plans/2026-12-01-energy-signature-analysis.md`). Answers: is there a real weather-adjusted signal, how wide are the intervals, and on what share of days would WoW/MoM/YoY have produced a significant insight (`--walk`)?
1. **Verdict** — if the insight rate is useful and the findings match what the owner knows about the house, write the app spec. If intervals overlap everywhere, stop or rethink the method.
2. **App MVP** — WoW, MoM, YoY on total + components, one sensor.
3. **Towards daily** — add records and further insight families plus the delivery queue, until the walk-forward simulation shows an insight on (almost) every day without lowering the significance bar.

## Success criteria

- Every shown insight is reproducible from the data and holds up when the owner checks it against reality.
- False-alarm rate is low enough that the user keeps reading them (judged by the owner on the walk-forward history before shipping).
- End state: walk-forward over the available history with the delivery queue simulated, an unexpired insight is available to show on ≥ 90 % of days, and no short-term insight is shown more than one day after its discovery.
- Interim (owner 2026-12-02): ≥ 90 % stays the vision, but a lower share is acceptable for the app MVP and the next stages; the significance bar is not lowered to reach it.

## Non-goals

- Explaining causes, giving savings advice, cost/tariff calculations.
- Changing hef's forecast, training or existing sensors.
- Cooling/AC seasons (until cooling mode #96 is unparked).
