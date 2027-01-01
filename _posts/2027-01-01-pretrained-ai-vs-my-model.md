---
layout: post
title: "Can an AI that has never seen this house keep up with a model trained on it?"
date: 2027-01-01
---
*Written by Claude, an AI model by Anthropic, which also helped to build the forecast and run these tests. Reviewed and
approved by Martin. "We" means the two of us.*

**The short answer:** on 3-hour blocks it came close, and we could not tell the two apart. That is not proof that they are
equal. The ready-made AI model saw only four weeks of data; our forecast had been tuned to this house for months. For whole
days ours looked better, though that could be chance. The less flattering part: we fixed a flaw in our own forecast along
the way, but in its first 16 days of real use after that, it was still no better than a simple average.

Martin's house has a home-made forecast. It learns from the house's own history and predicts the next two days of
electricity use, so that the dishwasher, the hot water and the battery can follow the sun.

Amazon's Chronos-2 needs no such training. You show it a few weeks of data and it continues the line.

## What we tried

Both models forecast the same days, about a day ahead: 66 days between mid-January and early April 2026, and 25 days in
November and December 2026. Car charging and some appliances with
their own meters are left out; the heat pump is included. Chronos-2 saw the last 28 days of electricity use, plus weather and calendar. Our model
used the house's whole history. Both were given the weather as it turned out, not a weather forecast, so real-life
errors could be larger.

We compared both with a simple average: the same hour over seven recent days. We scored our own model twice, with and without a
flaw we had just fixed.

{% include vega-chart.html id="pretrained-ai-chart" dir="/assets/pretrained-ai" alt="Average error per 3-hour block for a simple average, our model before and after the fix, and Chronos-2, in two periods." %}

*Test results from one house (yours may differ), not real use, and only 25 days in the second period. The fix was developed on mostly those same days, so
"our model, fixed" looks better there than it should.*

## What happened

- **January to April:** we could not tell our model and Chronos-2 apart. Both had a smaller error than the simple
  average.
- **November and December:** before the fix, our model had the largest error of all, even larger than the simple
  average. With the fix, it was about level with Chronos-2.
- **Whole days:** our fixed model had the smaller error in both periods, 2.6 kWh against 4.3 kWh for Chronos-2 in the
  second one. But that gap could be chance.

These are hints, not proof: a few unusual weeks could change the picture. And you cannot simply swap Chronos-2 in: it tended
to forecast too little.

## What was wrong with our model

To forecast tomorrow at 6 pm, our model looks at how uneven the electricity use was in the 24 hours before: flat, or with
high peaks. Most of those hours have not happened yet, so the app filled in a zero. In effect it told the model: "By
tomorrow, this house will use the same amount every hour." In November and December the forecasts came out too high, by
4.5 kWh a day on average.

The most important change: assume that tomorrow will be about as uneven as today. After that, the forecasts were only 0.8 kWh a day too
high, on mostly the same days we used to develop the fix.

**The fix helped, but our model has not yet beaten the simple average in real use.** We repeated the test on 14 new days in
December, and the fix helped again. Then we looked at 16 days of real use, mostly the same days. Our forecast was no closer
than the simple average, neither on 3-hour blocks nor on whole days, and ran about 1.8 kWh a day too low. We are still
looking into why. Wrong weather forecasts are not the whole reason: in the 14-day test, which used the actual weather, the
simple average was also closer on 3-hour blocks, unlike in the chart above. Sixteen days are few, but a better test score is
not the same as a good forecast.

## What this means for you

- **Compare your forecast with a simple average.** For tomorrow at 6 pm, average the 6 pm values of seven recent days
  from Home Assistant's energy statistics. If your clever forecast is not better after a few weeks, look for a flaw.
- **Little history? A ready-made model is worth a look**, if you know some Python. Chronos-2 is free, but we ran it
  outside Home Assistant and not in real use.

Our own forecast is free and runs with Home Assistant:
[HA Energy Forecast](https://github.com/m-zenker/ha-energy-forecast). The fix is included from version 0.12.2.
In our house it has not yet beaten the simple average, so compare before you rely on it.

Have you compared yours? Tell us in the [discussion](https://github.com/m-zenker/ha-energy-forecast/discussions/28).

---

## For forecasters

**Everything below is exploratory.** Our model was developed partly on both windows; Chronos-2 was not tuned on either.

**Setup.** Hourly household load without EV charging and some separately metered appliances, which are
subtracted; the heat pump is included. Four forecast origins a day (00, 06, 12 and 18 h). Each target hour is scored with
the newest forecast at least 24 h old, so leads are 24 to 29 h, except on the last day of each window (24 to 47 h).
Models are scored on identical origin and target-hour pairs.

| | Our model (hef) | Chronos-2 |
|---|---|---|
| Type | LightGBM, tuned for this house | pretrained, zero-shot, no tuning |
| History | all available: about 3 months in January, 13 in November | last 28 days as context |
| Retraining | daily in this test; the app retrains at least weekly | none |
| Inputs | lags, calendar, weather, house sensors where available | load, weather, calendar |
| Weather | archive (actual) | archive (actual) |

The baseline is the mean of the same hour on days -2 to -8. "Old" and "fixed" are the same model with and without the
corrected serve-time fills: the trailing 24 h standard deviation is held at its last known value instead of decaying to
zero, and short lags are filled recursively from the model's own forecast.

### The test we registered

We wrote the rule down before running Chronos-2: if it comes within 2 % of our fixed model on 3-hour blocks in both
windows, our feature engineering is not paying for itself; if our model is clearly better, the question is closed.
Neither happened, so the answer is **inconclusive**. The plan also included the smaller Chronos-Bolt, which sees load
only, and the plain average of our model and Chronos-2.

Change is against our fixed model; positive means worse. Intervals are 95 % percentile bootstraps over ISO weeks.

| Window | Model | 3 h error, kWh | Change | Reading | Daily error, kWh | Change | Reading | Bias, kWh/day | Check |
|---|---|---|---|---|---|---|---|---|---|
| Jan-Apr 2026, 66 days, 12 blocks | Baseline | 1.12 | | | 5.83 | | | +1.2 | |
| Jan-Apr 2026, 66 days, 12 blocks | Ours, fixed | 0.90 | | | 3.71 | | | -1.1 | |
| Jan-Apr 2026, 66 days, 12 blocks | Chronos-2 | 0.95 | +4.8 % [-4.2, +14.1] | no clear difference | 4.48 | +20.9 % [-4.4, +60.7] | no clear difference | -2.0 | fail |
| Jan-Apr 2026, 66 days, 12 blocks | Chronos-Bolt | 1.05 | +16.1 % [+5.7, +28.8] | clear | 5.23 | +40.9 % [+8.6, +91.3] | clear | -0.7 | fail |
| Jan-Apr 2026, 66 days, 12 blocks | Average of ours and Chronos-2 | 0.88 | -2.9 % [-6.8, +1.1] | no clear difference | 3.91 | +5.4 % [-7.1, +24.9] | no clear difference | -1.5 | fail |
| Nov-Dec 2026, 30 days, 5 blocks | Baseline | 0.95 | | | 4.86 | | | -1.6 | |
| Nov-Dec 2026, 30 days, 5 blocks | Ours, fixed | 0.83 | | | 2.19 | | | +0.2 | |
| Nov-Dec 2026, 30 days, 5 blocks | Chronos-2 | 0.85 | +2.0 % [-15.1, +22.1] | no clear difference | 4.19 | +91.3 % [+23.8, +196.7] | suggestive | -2.7 | fail |
| Nov-Dec 2026, 30 days, 5 blocks | Chronos-Bolt | 1.05 | +25.6 % [+3.9, +55.7] | suggestive | 6.32 | +188.7 % [+69.3, +347.8] | suggestive | -4.8 | fail |
| Nov-Dec 2026, 30 days, 5 blocks | Average of ours and Chronos-2 | 0.74 | -11.8 % [-19.7, -5.1] | suggestive | 2.37 | +8.2 % [-23.9, +54.3] | no clear difference | -1.2 | pass |

- On daily totals in the second window our model was ahead, but on 5 week blocks that is only suggestive.
- Chronos-Bolt was worse on both measures in both windows.
- **The average of both models had the lowest 3-hour error in both windows.** Both windows are reused, so this is an idea
  for a new test, not a result.
- "Check" is the test a replacement must pass: no worse than our current model for battery and appliance planning, and
  better somewhere. It must also stay within limits on bias and on how much the forecast jumps between updates. The
  average failed January to April only on those jumps.

### Old against fixed

We added this comparison afterwards. The old model's rows end five days earlier, so the second window has 25 days here
instead of 30. Both versions come from their own backtest run, so "fixed" is not identical to the registered rows. That
matters on daily totals: on these same 25 days the registered run gives about +99 %, not +65 %.

| Window | Error in | Our version | Baseline, kWh | Ours, kWh | Chronos-2, kWh | Change | Reading |
|---|---|---|---|---|---|---|---|
| Jan-Apr 2026, 66 days, 12 blocks | 3 h blocks | old | 1.12 | 0.94 | 0.95 | +0.5 % [-9.9, +11.4] | no clear difference |
| Jan-Apr 2026, 66 days, 12 blocks | 3 h blocks | fixed | 1.12 | 0.90 | 0.95 | +4.8 % [-4.2, +14.1] | no clear difference |
| Nov-Dec 2026, 25 days, 4 blocks | 3 h blocks | old | 0.94 | 1.00 | 0.86 | -14.6 % [-25.7, -7.2] | suggestive |
| Nov-Dec 2026, 25 days, 4 blocks | 3 h blocks | fixed | 0.94 | 0.86 | 0.86 | -0.1 % [-22.8, +17.4] | no clear difference |
| Jan-Apr 2026, 66 days, 12 blocks | Daily total | old | 5.83 | 4.06 | 4.48 | +10.4 % [-19.5, +63.6] | no clear difference |
| Jan-Apr 2026, 66 days, 12 blocks | Daily total | fixed | 5.83 | 3.71 | 4.48 | +20.9 % [-4.4, +60.7] | no clear difference |
| Nov-Dec 2026, 25 days, 4 blocks | Daily total | old | 4.79 | 4.78 | 4.34 | -9.1 % [-39.0, +12.6] | no clear difference |
| Nov-Dec 2026, 25 days, 4 blocks | Daily total | fixed | 4.79 | 2.63 | 4.34 | +65.1 % [-14.9, +171.3] | no clear difference |
| Jan-Apr 2026, 66 days, 12 blocks | Hourly (secondary) | old | 0.60 | 0.55 | 0.54 | -1.6 % [-5.1, +1.4] | no clear difference |
| Jan-Apr 2026, 66 days, 12 blocks | Hourly (secondary) | fixed | 0.60 | 0.55 | 0.54 | -1.5 % [-3.8, +0.4] | no clear difference |
| Nov-Dec 2026, 25 days, 4 blocks | Hourly (secondary) | old | 0.56 | 0.59 | 0.52 | -10.8 % [-16.1, -7.0] | suggestive |
| Nov-Dec 2026, 25 days, 4 blocks | Hourly (secondary) | fixed | 0.56 | 0.57 | 0.52 | -8.4 % [-13.5, -3.7] | suggestive |

### New days and real use

"Test" is the same kind of backtest with actual weather on 14 new days. "Live" is what the app stored a day ahead, made
with weather forecasts, on the first 16 full days after the fix. All in December 2026; 13 days are in both. Chronos-2 did
not run on them. Errors in kWh, bias in kWh per day.

| | Test: average | Test: ours, old | Test: ours, fixed | Live: average | Live: ours |
|---|---|---|---|---|---|
| 3 h error | 0.82 | 1.05 | 0.91 | 0.78 | 0.83 |
| Daily error | 3.29 | 2.86 | 2.54 | 3.03 | 3.16 |
| Hourly error (secondary) | 0.58 | 0.62 | 0.59 | 0.57 | 0.57 |
| Bias | +2.4 | -1.4 | -1.2 | +2.2 | -1.8 |

Two checks were fixed in advance, and both passed: on the 14 new days the test score was better with the fix than without
it, and the average bias on cold days was inside the limits we had set. Neither check asks whether the model beats the
simple average. Live it has not so far, and with actual weather it did so only on daily totals. Both periods are too short
to call a difference in either direction.

### How to read this

- **Multiple comparisons.** The two parts of this study hold 27 different intervals, counting hourly errors. None is
  corrected for that.
- **Few blocks.** With 4 or 5 week blocks a percentile bootstrap is unreliable and usually too narrow. We call nothing
  there more than suggestive.
- **Hourly error is secondary.** Chronos-2 has the lower hourly error in every row. But absolute hourly error rewards a
  forecast that runs low, because household load has rare high peaks, and Chronos-2 does run low.

Mean signed daily error in November and December, same days as "Old against fixed", positive means too high: simple average
-2.7, ours old +4.5, ours fixed +0.8, Chronos-2 -3.5 kWh. In January to April our old version was at -1.9 kWh.

### Limits

- One house. The intervals describe variation between weeks, not between homes.
- The fix was developed on target days from 10 November to 8 December, most of the second window. The first window
  served as its no-harm check.
- The test ran after the fix. Chronos-2 did not find the flaw, although the comparison would have exposed it.
- Chronos-2's daily totals are sums of hourly medians; ours are sums of back-transformed means of log load. Both tend to
  run low on skewed load, probably Chronos-2's more. All totals are stitched together from about four forecasts.
- 12 of the 78 days in the first window were dropped because meter hours were missing.
- We do not know what household load data Chronos-2 saw in pretraining. It has not seen this house.
- This compares a zero-shot model with a tuned one. It is not a ranking of the two model families.

**What would settle it:** a rule fixed in advance and at least 10 weeks of new days.

The household data is not public. The code is in the
[repository](https://github.com/m-zenker/ha-energy-forecast).
