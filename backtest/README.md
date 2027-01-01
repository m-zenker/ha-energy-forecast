# Backtest kit

Replays the real `EnergyForecastModel.train()` / `predict()` under declarative **arms** and compares each arm with a
`base` arm. Use it to test a feature, transform or train-kwarg change before shipping it. It only reads from HA,
except that the shadow runner reports its failures there. `scripts/deploy.py` doesn't upload it.

Data comes from `data/`, pulled from HA with `scripts/pull_ha_data.py`. The archive weather cache is
`data/regime_backtest_weather.pkl`.

## Writing an experiment

Copy `backtest/experiments/temp_ablation.py` to `backtest/experiments/<name>.py` and edit `ARMS`:

```python
from backtest.arms import Arm, climatology

ARMS = [
    Arm("base"),                                    # ARMS[0] is the reference and must be named "base"
    Arm("-temp_c", drop=("temp_c",)),               # drop static _FEATURES_BASE names
    Arm("clim", weather=climatology),               # transform the weather frame (train + predict)
    Arm("hl30", train_kwargs={"weight_halflife_days": 30.0}),  # override train() kwargs
    Arm("custom", patch=my_ctx),                    # my_ctx(fold, weather) -> context manager around train()
]
# optional: FOLDS = [...]  (default backtest.data.DEFAULT_FOLDS), ORIGINS = (6, 18)
```

`patch` is for changes `train_kwargs` cannot express; see `experiments/halflife.py` (`ts*` arms scale the LightGBM
`sample_weight`). `run_arm` trains once at `fold.start` and predicts the whole fold, so keep folds to about 10 days.

Train kwargs default to what live `_retrain()` passes, read from `data/apps.yaml`. Only static `_FEATURES_BASE`
names can be dropped. A drop that `train()` re-adds (`lag_*h`, sub-sensor lags) raises an error
rather than silently doing nothing.

## Running

```bash
/home/jovyan/my_envs/ha-energy-forecast/bin/python -m backtest <name> --repro --seeds 1 2
```

- `--seeds 1 2` adds `base@s1`, `base@s2`: base with other LightGBM seeds. Their spread is the noise floor.
- `--repro` replays base at 25 h lead over the last 28 days, in weekly retrains, and compares it with live
  `pred_history.json`. It only reports numbers, with no pass/fail.
- `--smoke` runs the last fold for 2 days. `--arms` and `--folds` narrow the run; `--no-fetch` uses the weather cache only.
- A run stops before training if a scored day, or the 15 days before a fold, has no weather.
- Rows are written to `data/backtest/<name>_<stamp>.pkl` after every arm.

## Replaying live captures

With `capture_inputs: true` on the live app (see the main README), pull `captures/` (`scripts/pull_ha_data.py --only captures` copies it to the main checkout's `data/captures/`, also from a worktree), then:

```bash
/home/jovyan/my_envs/ha-energy-forecast/bin/python -m backtest.capture_replay data/captures
```

- `predict` rows re-run feature building plus `predict()` on a captured update, against the model files saved with the retrain that served it. PASS means a max absolute difference of at most 1e-6 kWh/h from what live computed.
- `train` rows re-run `train()` on a retrain capture, seeded from the model dir as it was before that retrain (`<id>.pre/`, else the previous retrain's `.ref/`, else SKIP). They then predict on the update made right after that retrain. PASS means a next-day total within 0.1 %.
- Updates taken while a retrain was running are skipped. The command reports only and always exits 0. A FAIL is a finding: some difference beyond the inputs, such as library versions (sidecars record them, and loading warns on a mismatch) or hidden state.

## Walk-forward on a capture (live-equivalent frame)

The lean frame above has no climate, tank or sub-meter inputs and no intervals. For anything that touches those,
use the capture frame: one retrain capture holds the full live history, so truncating it at a cutoff gives the
inputs live had then.

```bash
PYTHONPATH=apps:. /home/jovyan/my_envs/ha-energy-forecast-live/bin/python -m backtest.walkforward \
    data/captures --start 2026-10-01 --end 2026-11-12 --arms base jit droptp droptp_nb --out data/backtest/wf
```

- It runs the real `train()` / `predict()` / `predict_intervals()`: daily retrain at 18:00 seeded from the previous
  model dir, four origins a day, 48 h each. Arms are listed in `backtest/walkforward.py` (`ARMS`); add a `WfArm`
  there for a feature drop, a `train()` kwarg, another cadence or live's 3-day weather tail.
- **Always run `jit` with `base`.** It is the same model retrained one hour earlier. Its distance from `base` is
  the noise floor: about ±1 % on hourly MAE, ±2 % on 3 h blocks, and up to ±13 % on daily |bias|.
- **Burn-in.** The first model of a run is unseeded and differs from a seeded one by about as much as the jitter
  arm. Start a week before the days you want to score, and compare arms only on runs with the same start.
- Needs the env that matches the HA host (`ha-energy-forecast-live`), like every capture replay. About 17 s per
  simulated day on one core. Run arms in parallel as separate processes; `--n-jobs 1` (default) keeps LightGBM
  from oversubscribing.
- Checked against live on 2026-11-13: serve inputs within 0.007 kWh/h of captured live forecasts; a retrain at the
  capture time is identical to the live model.

Score the rows with `backtest.wf_score`:

```python
from backtest import wf_score as ws
rows = ws.attach_actuals(rows, frame.actuals(), daily_temp)      # daily_temp: mean temp_c per day
table = ws.day_table(ws.add_naive(ws.day_ahead(rows)))            # newest forecast with >= 24 h lead
ws.summarize(table); ws.paired(table, "droptp", metric="mae3"); ws.next_day_swing(rows)
```

- **Judge on `mae3` (3 h-block totals), `daily_abs` and `bias`; `mae` (hourly) is secondary.** Hourly MAE rewards
  under-forecasting, and `ha-energy-manager` consumes 3 h blocks.
- `cold_gate()` applies the ROADMAP #118 rule: pooled cold-day bias within −12 % to +6 % of consumption over at
  least 14 cold days, else INCONCLUSIVE.


## Shadow check for #120

Needs captures covering at least 14 target days after 2026-11-25 (earlier days are spent: `droptp` was scored on
2026-11-08..24). Start the run one
week before the first scored day (burn-in).

```bash
PYTHONPATH=apps:. /home/jovyan/my_envs/ha-energy-forecast-live/bin/python -m backtest.walkforward \
    data/captures --start <first scored day - 7 d> --end <last day> \
    --arms base jit droptp droptp_nb --out data/backtest/wf_shadow
```

```python
from backtest import wf_score as ws
rows = ws.attach_actuals(rows, frame.actuals(), daily_temp)
rows = rows[rows["day"] >= "<first scored day>"]
table = ws.day_table(ws.add_naive(ws.day_ahead(rows)))
swing = ws.next_day_swing(rows)
for arm in ("droptp", "droptp_nb", "jit"):
    print(arm, ws.shadow_verdict(table, swing, arm))
```

`shadow_verdict` applies the #120 criteria: hourly and 3 h MAE non-inferior at 2 %, next-day swing at least 25 %
lower, cold-day bias not larger in magnitude; no cold day in the window gives INCONCLUSIVE. `jit` is the noise
floor: an arm no further from `base` than `jit` is shows no effect. PASS on `droptp` is the trigger for the owner to
set `drop_feature_groups: [thermal_pressure]`; the flip is a forecast-changing deploy and gets its own window.
- `naive` is the same-hour mean of days −2..−8, the baseline a change has to beat.
- `backtest.audit_intervals.report(rows)` gives interval coverage as shipped, recalibrated on served errors, and
  for the summed block and daily bands.
- `python -m backtest.audit_features data/captures` pairs every feature as served with the value later trained on,
  by lead. Run it after any change to feature building.

Limits: perfect weather (measured cost of real forecast weather: 1–2 %); history is today's view of the past; the
physics state is the capture's at every cutoff; days before a sensor existed have no such inputs, as live had none.

## #121 interval shadow

Offline scorer for the calibrated P10/P90 block bands (`INTERVAL_CALIBRATION_LIVE` off): compares the `shipped` and
`calibrated` bands stored in each live predict capture (`payload["bands"]`) against `pred_history.json` actuals.
Runs are the first predict capture at/after 06 h and at/after 18 h per local day; captures with status other than
`shadow`/`live` are skipped. Tomorrow's blocks are scored from both runs (correlated samples, accepted). Blocks need
all 3 actual hours. Interval score: `width + 10·max(lo−y,0) + 10·max(y−hi,0)`.

Verdict rule (pre-registered, do not change after seeing data):

- `INCONCLUSIVE` if scored days < 14.
- `PASS` if `IS_c ≤ 0.9·IS_s`, `above_c ≤ 0.15`, `below_c ≤ 0.20` and `max_week_above_c ≤ 0.25` (worst ISO-week P90 exceedance of the calibrated side, over ISO weeks with ≥ 4 distinct scored run days only, `MIN_WEEK_DAYS`; 0.0 if no week qualifies; amended 2026-12-02 before any shadow data).
- Otherwise `FAIL`.

```bash
PYTHONPATH=apps:. python -m backtest.interval_shadow data/captures --pred-history data/pred_history.json --since 2026-12-03
```

Read-only, no HA contact, no credentials; needs the live env (it unpickles captures). Daily `tomorrow_*` coverage is
printed as a report only and does not enter the verdict.

## Hourly shape gate (em load shaping)

Pre-registered gate for em splitting 3 h load blocks by hef's hourly forecast shape instead of thirds (spec
`2026-12-08-hourly-forecast-sensor-design.md` §5.4). Per block, the capture nearest 24 h before it supplies the
shape. The block's actual total is split by that shape and by thirds, and the pooled hourly MAE is compared.

```bash
PYTHONPATH=apps:. python -m backtest.hourly_shape data/captures --pred-history data/pred_history_archive_target.json
```

INCONCLUSIVE under 14 days. PASS if the shape's MAE is at least 3 % below even. The 50/50 blend and a 6 h lead are
info only. Result 2026-12-09: FAIL (−2.1 % over 31 days), so em keeps the even split.

## Cold-bias candidates

Three arms for the cold-day over-forecast of November 2026 (history from before the facade was insulated):
`shapecl` (regimes cluster on shape only), `clrecent` (regime centroids from 2026-03-01 on) and `rescale` (training
target before 2026-10-01 scaled to the newer heating load). Score only target days from 2026-11-26 on; the earlier
days were used to find the cause. Run together with the #120 arms, on the same window:

```bash
PYTHONPATH=apps:. /home/jovyan/my_envs/ha-energy-forecast-live/bin/python -m backtest.walkforward \
    data/captures --start 2026-11-19 --end <last day> \
    --arms base jit droptp droptp_nb shapecl clrecent rescale --out data/backtest/wf_cold_bias
```

```python
from backtest import wf_score as ws
rows = ws.attach_actuals(rows, frame.actuals(), daily_temp)   # daily_temp: mean temp_c per day
rows = rows[rows["day"] >= "2026-11-26"]                      # before table AND swing: burn-in days must not count
table, swing = ws.day_table(ws.add_naive(ws.day_ahead(rows))), ws.next_day_swing(rows)
for arm in ("shapecl", "clrecent", "rescale", "jit"):
    print(arm, ws.candidate_verdict(table, swing, daily_temp, arm))
```

`candidate_verdict` applies the fixed criteria (its docstring lists them). `rescale` changes only the training target:
sub-meter lags of the same rows keep their unscaled values. PASS makes an arm a candidate for its own plan, not a change: three arms share
one window, so a winner needs a second, later window. Days <= 0 degC are not covered.

## Origin-known fills (#123 item 3)

`ORIGIN_KNOWN_FILLS` (on by default) fills consumption inputs that are unknown at the forecast origin only from values
known there: `rolling_std_24h` is held, and `lag_1h/2h/6h/12h` follow the model's own point forecast. Every arm served
with the app code has it on, so numbers from before the change are not comparable with later ones.

```bash
X="-m backtest.experiments.origin_known_fills"   # env as above
... $X replay data/captures --predict-id <id> --expect on   # does live run with the fills? exit 1 = no
... $X run data/captures --fills off --start <S-6> --end <S+14> --out <new folder>   # arms base s1
... $X run data/captures --fills on  --start <S-6> --end <S+14> --out <same folder>
... $X score data/captures --out <folder> --since <S+1>
```

Pass the same `--capture-id` to both `run` calls and to `score`: the default is the newest retrain capture, which can
change between them.

`score` prints the EM verdict of the fills against the old behaviour and then the holdout outcome frozen in
`docs/superpowers/plans/2026-12-10-123-origin-known-fills.md` (S = ship date): `ROLLBACK?` when a night-window or 3 h
check or a guardrail fails or the score is not lower, `EXTEND` below 14 days, else `KEEP`. A miss in the day window
alone is only reported, because it sits at the edge of its margin.

## Shadow runner

`python -m backtest.shadow run` trains the frozen arms on every live retrain capture and serves them on the live
predict captures of 00, 06, 12 and 18 h, so they see the real weather forecast. It skips what is already logged, so a
missed night is caught up by the next run. Forecasts go to `<out>/rows/`, models to `<out>/models/`.

```bash
PYTHONPATH=apps:. /home/jovyan/my_envs/ha-energy-forecast-live/bin/python -m backtest.shadow \
    run data/captures --out data/backtest/shadow                 # log new forecasts
... -m backtest.shadow status --out data/backtest/shadow         # last run, errors, gaps
... -m backtest.shadow score data/captures --out data/backtest/shadow   # verdicts, target days from 2026-11-26
```

- `base` must reproduce what live computed (exit code 2 if not); `s1` is base with another seed, the noise floor.
- `blind` marks rows written before their target hour. Frozen arms can be replayed later from the captures, so
  blindness is a record of when, not extra data. Do not let captures age out on HA (45 days).
- `score` refuses rows from different arm code (`code`); a changed `app_code` is only listed.
- `score` leaves out origins where `base` did not reproduce live or an arm is missing, and needs 14 days. `status` keeps
  listing parity failures. Arm code is hashed (`walkforward.py`, `regime_arms.py`, `shadow.py`, `capture_replay.py`,
  `env.py`): any edit there makes the window mixed, so delete `rows/` and let it replay.
- `backtest/shadow_nightly.sh` pulls new captures and runs this. It takes a lock and keeps 30 logs.
- `backtest/shadow_guard.py` runs around it. Before the run it compares this env with the versions of the newest predict
  capture and skips the run if scikit-learn or LightGBM differ (exit 3, see "Library versions"). After the run it
  reports the exit code to HA if `EM_HA_TOKEN` is set:

  | Exit code | Notification |
  |---|---|
  | 0 | dismisses `hef_shadow` |
  | 1 (capture or pull failed), 3 (versions), 137 (out of memory), other | creates `hef_shadow` |
  | 2 (base did not reproduce live) | creates `hef_shadow_parity`, which only you dismiss; none for a rounding difference |

  Rounding difference: live trains on ARM (Raspberry Pi 5), the runner on x86, so features differ around the 15th digit.
  Rarely (1 of 20 retrains from 9 to 24 December 2026) that moves a row across a tree split, and every origin of that model fails
  parity until the next retrain. The guard sends no parity alert if live's own model still reproduces the forecast here,
  nothing shows that `base` was trained differently (settings, feature ranges and the whole first tree of each model, the
  saved training values, all to 1e-9, and the regime, cluster and physics files) and `base` differs by at most
  1.0 kWh/h. The size is only a sanity cap: noise in the last digits moved forecasts by up to 0.65 kWh/h, and so did a
  planted input error. The guard logs the reason. If only the number of trees differs, and in all three models alike, it
  alerts with "possibly rounding": rounding can change where early stopping ends, but a small input error can too. In 8 of
  8 planted errors that number was the sign, so an error that changes neither it nor the first tree goes unnoticed up to
  1.0 kWh/h. Rounding could also flip `num_leaves` (not seen so far), which alerts as "settings". More than 10 failures in one run always alert. The script still exits 2, and the
  origins keep parity FAIL and stay out of the scoring.

  To prove rounding by hand, retrain the capture (`capture_replay.replay_train`) with noise of up to 2 units in the last
  digit on `rolling_std_24h` and `temp_ewma_*` until a run gives the same trees as live's `.ref` model. On 2026-12-25 that
  took about 12 s per run and 4 of 16 runs matched. The guard compares `clusterer.pkl` byte for byte, which needs the
  same thread count on both machines (4 today); another count causes a false alert.

## Live outdoor temperature (#134)

`backtest/livetemp.py` serves every hourly predict capture twice with the model that served it live: as captured, and
with the first hours of `temp_c` moved towards a weather station (full offset for leads 0-2, faded out by lead 6). No
training, so it is separate from the shadow runner and leaves its arm-code hash alone.

```bash
D=/home/jovyan/work/ha-energy-forecast/data
PYTHONPATH=apps:. /home/jovyan/my_envs/ha-energy-forecast/bin/python -m backtest.livetemp \
    fetch $D/backtest/livetemp/station.csv --entity <station temperature sensor>      # EM_HA_TOKEN, read-only
PYTHONPATH=apps:. /home/jovyan/my_envs/ha-energy-forecast-live/bin/python -m backtest.livetemp \
    run $D/captures --station $D/backtest/livetemp/station.csv --out $D/backtest/livetemp
PYTHONPATH=apps:. /home/jovyan/my_envs/ha-energy-forecast-live/bin/python -m backtest.livetemp \
    report $D/captures --out $D/backtest/livetemp --shadow $D/backtest/shadow
```

- `run` only does captures without a rows file, about 2 s each. `--part 0 3`, `1 3`, `2 3` split it over three processes.
  Run it before an app change ships: later code may no longer reproduce older captures. `other_libraries` counts
  captures that need another env (see "Library versions").
- The app changed on 2026-12-10 (#123), so earlier captures do not reproduce live. The report shows that window for
  information only.
- `report` judges origins from 2026-12-13 on by the rule fixed in
  `docs/superpowers/plans/2026-12-26-134-livetemp-replay.md`. It withholds their error figures until 28 days are in.

## Library versions

The live add-on, the replay env (`ha-energy-forecast-live`), the test env and CI use the same scikit-learn and LightGBM
versions, currently scikit-learn 1.10.0 and LightGBM 4.7.0. A model pickled by one scikit-learn version may not load, or
may predict differently, under another. A replay then no longer shows what live served, so `capture_frame.load_model`
raises `IncompleteModelError` and the shadow run is skipped.

To upgrade, in one session:
1. Let the shadow run catch up.
2. Change the pins in the add-on's `python_packages` and restart it.
3. Confirm the startup retrain in the log (`Startup retrain forced`).
4. Clone the replay env for the older captures, then update the replay env, the test env and the CI pins.
   `mamba create --clone` leaves out pip packages: install those from the old env's `pip list --format=freeze`.
5. Check that the next shadow run exits 0.

After an upgrade that was not planned like this, the origins between the last shadow run and the restart (normally one
or two) fail parity once and stay out of the scoring.

- Captures up to 2026-12-09 18:01Z were served with scikit-learn 1.9.1 and need `ha-energy-forecast-live-sk191`. They
  also predate the origin-known fills: reproducing them needs `ORIGIN_KNOWN_FILLS = False`.
- Never add an arm to rows logged under other versions: `shadow.run` reuses the old parity value for them.

## EM decision rule

The rule that decides between shadow arms (owner-approved 2026-12-01). It replaces `shadow_verdict` (#120) and
`candidate_verdict` as the deciding verdict. `shadow score` still prints both, for reference only.

```bash
PYTHONPATH=apps:. /home/jovyan/my_envs/ha-energy-forecast-live/bin/python -m backtest.em_score \
    data/captures --out data/backtest/shadow [--out data/backtest/shadow_combo] [--since 2026-11-26] \
    [--origin-since "2026-12-10 20:06"]
```

`--since` is the first target day. `--origin-since` (local time, inclusive) also drops runs issued before it. Use it
after a ship: the 48 h horizon lets runs from before the ship forecast days after it. All rows left after both filters
must carry one arm code. Rows outside the window do not count.

Why: ha-energy-manager reads hef only as 3 h blocks. Price timing splits a block evenly into hours, and `next_1h`
is only logged. Its decisions add errors up over two windows:
- **Daytime 09–18 h (solar surplus):** price-timing dawn plan, EV planner (load P90), appliance scheduler (P50 + risk
  × (P90 − P50)), balancing window, peak-shave guard.
- **Night 18–09 h (drain to sunrise):** balancing-deferral headroom, backup reserve.

The SOC trajectory and DHW-boost ranking use both windows. A daily total that comes out right because the day is
under-forecast and the night over-forecast misleads both windows. So hourly MAE is not a criterion, and daily bias is
only a guardrail.

`wf_score.em_windows` scores the two runs EM decides on:
- The **06 h** run (`today@06`) covers today 09–18 h and the night after it.
- The **18 h** run (`tomorrow@18`) covers tonight 18–09 h and tomorrow 09–18 h.

`wf_score.em_verdict` judges each run on three metrics: day-window |error|, night-window |error| and 3 h MAE.

**PASS needs all of these:**
- **Non-inferior on every metric:** the arm's mean minus base's mean is at most max(3 % of base, 0.2 kWh, `s1`'s
  distance from base). The seed noise counts in both directions; this was amended on 2026-12-01, before the 14-day
  reading.
- **Better on at least one metric:** the arm is lower than base by more than `s1`'s distance from base, and the
  day-bootstrap 95 % CI is below 0.
- **Guardrails:** block P90 exceedance ≤ 15 % in each run; the #118 bias is inside −12 … +6 %, or at most half of
  base's distance from that band (pooled over cold days when there are at least 5, else over all days); next-day swing
  is no higher than base's.

Fewer than 14 origin days in a run, or no `s1` rows, gives INCONCLUSIVE. Arms are ranked by `score`: mean day + night
|error| summed over both runs, about the kWh the battery plan gets wrong. The block P90 is the sum of the hourly upper
bounds, which approximates the block band hef publishes.

The rule was written after the first four scored days (2026-11-26..29) had been seen. A PASS that depends on those
days needs the later days to agree.

`backtest/experiments/combo_arms.py` replays stacked arms (`droptp_nb` with `shapecl` and/or `clrecent`) into a separate
folder. It registers them at runtime, so the hashed arm code and the live window stay unchanged. Score both folders
together.

The same file holds `dnb_nogate` (`droptp_nb` without the temperature gate on `regime_kwh`) and `prev` / `prev_s1` (the
live settings before that change). Once `dnb_nogate` is live, `base` and `droptp_nb` both mean the new settings: use
`--ref prev --noise prev_s1 --arms base`. Always name the arms you need with `--arms`: without it all of them run, and
arms that do not set the gate or the dropped features take both from the captured training. `python -m backtest <name>
--repro` replays with today's settings, so in the four weeks after such a change it does not match the older live forecasts.

## Gate on live data

```
PYTHONPATH=apps:. /home/jovyan/my_envs/ha-energy-forecast/bin/python -m backtest.live_gate data --since "2026-11-05 17:28"
```

Scores the live `pred_history.json` (pulled into `data/`) with the cold-day gate of ROADMAP #118 and ends with one
line `GATE: <verdict> — <reason>`:

- **PASS**: pooled cold-day bias within −12 % to +6 % of consumption, on at least 14 cold days.
- **FAIL**: at least 14 cold days and the bias is outside the band.
- **INCONCLUSIVE**: fewer than 14 cold days (`--min-days`), or the actuals are not on the training-target basis.

`--since` is the local time of the deploy or retrain under test: `pred_history` keeps the first forecast made within
25 h of a target hour, so only target hours from 24 h after the anchor (rounded up to the hour) count. A cold day has
a daily mean outdoor temperature ≤ 10 °C (`--cold-below`) and needs ≥ 22 scored hours. Actuals count only when the
file carries `"actuals_basis": "target"` (written by the app since #117); `--allow-mixed-actuals` scores anyway, for
a look, not for a gate reading. Days without a temperature are never cold: without `--no-fetch` the weather since the end
of the cache in `data/` is fetched from Open-Meteo (at most 92 days), and the command prints a WARNING naming the days it
could not classify; read it before you trust a verdict. Run it from the repo root or a worktree root; from another checkout's root
`-m` picks up that checkout's `backtest/`.

## Reading the summary

- `dMAE%` / `95% CI` is the paired difference against base. The CI resamples (fold, ISO-week) blocks, not days.
- `worse` is the number of days the arm was worse. `folds` is how many folds agree with the sign of the mean.
- `d|bias|%` is the same comparison on absolute daily bias. It caught arms that looked good on MAE before.
- `~` marks an arm inside the seed noise floor; treat it as "no effect". The floor is computed **per segment**:
  seed spread is larger in the thin WARM segment.
- The CI treats each fold's trained model as fixed, so it **excludes training randomness**. Seed-only arms can get
  CIs that exclude 0. Count an effect only when the CI excludes 0 **and** the arm is outside the floor.
- `bias` / `|bias|` are kWh/day; `mae` is kWh/h.
- `mae3` is the 3 h-block MAE (kWh per block; clock-aligned blocks with all 3 hours scored) and `dMAE3%` its paired difference against base. Same per-hour definition as the live `block_mae_*` sensors; aggregation differs on days with gaps. Result files from before this column existed show it empty.
- The `naive same-hour mean` line under each segment header is the guardrail: mean of the same hour on days −2..−8, scored on the reference arm's hours (`mae` in kWh/h, `mae3` in kWh per block). An arm that does not beat it is not adding value.
- The ALL / COLD / WARM segments split on a daily mean temperature of ≤ 10 °C.

## Accepted risks

- **Perfect (archive) weather.** Weather-feature gains are upper bounds, and noise-robustness transforms are scored
  unfairly. There is no day-ahead mode yet.
- **Lean frame.** There are no physics, climate, DHW or sub-meter inputs. Relative comparisons are invalid for
  features or kwargs that overlap them: the temperature group, heating degrees, heating/DHW buffer and `regime_kwh`.
  A live-equivalent frame is the next plan.
- **Constant features in the lean frame.** Dropping one of these gives "no effect" because it carries no signal
  here, not because the feature is useless live: `heating_active`, `dhw_buffer_temp`, `dhw_pressure`, `is_away`,
  `people_home`, `thermal_pressure*`, `infiltration_pressure`, and `regime_kwh` when regimes are off. Nothing
  warns about this.
- **Drops leave derived information.** Dropping a column doesn't remove information computed from it. For example,
  `lag_*_tgated` stays discounted by temperature deltas after `-T`. For a truly "without X" arm, use a `weather`
  transform.
- **One train per fold.** The replay model is older than live's weekly retrain. This is equal across arms, so it
  only affects the absolute numbers.
- **Fold reuse.** Repeated experiments on the same 4 folds slowly overfit them. See the holdout rule below.
- **The WARM segment is thin,** mostly Oct26. Check `days` before reading it.

## Holdout rule

After a ship/reject decision made on these folds, score the next ≥ 14 new days once, as a holdout, before treating
the result as settled.

## Zero-shot Chronos baseline

How far is the tuned LightGBM ahead of a generic pretrained forecaster (Chronos-2 with weather and calendar
covariates, Chronos-Bolt on load history only)? Reuses the origins and `base` rows of two finished walk-forward
windows (2026-01-07..04-01 with noise arm `s1`, 2026-11-08..12-15 with `jit`). torch lives in its own env
(`/home/jovyan/my_envs/hef-chronos`: CPU torch + `chronos-forecasting`), so the steps hop envs:

```bash
LIVE=/home/jovyan/my_envs/ha-energy-forecast-live/bin/python; X="-m backtest.experiments.chronos_baseline"
PYTHONPATH=apps:. $LIVE $X export data/captures --out data/backtest/chronos \
    --rows data/backtest/rescore_on_fills_0108_0331/base/wf_base_0108_0331.pkl \
           data/backtest/wf_two_tier_holdoutA/wf_base_1109_1213.pkl
PYTHONPATH=. /home/jovyan/my_envs/hef-chronos/bin/python $X run data/backtest/chronos
PYTHONPATH=apps:. $LIVE $X score data/backtest/chronos data/captures
```

`score` prints the `wf_score` summary, `paired` mae3 / daily_abs against `base` and the em_score report, plus an
`ens` arm (hourly mean of `base` and `chronos2`). The pre-registered reading is in the module docstring.

## Claims table for published findings

`backtest/claims.py` recomputes every number used in a blog post from saved walk-forward rows, with the wording rule
for intervals: `PYTHONPATH=apps:. $LIVE -m backtest.claims data/backtest data/blog/pretrained-ai`.
