# #131 Battery-Discharge Cache Repair Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A one-off script that restores the 101 hourly battery-discharge values (+37.1 kWh, 2026-07-27 .. 2026-10-16) that the live `battery_discharge.csv` cache is missing. It reads HA hourly long-term statistics, is dry-run by default, and changes the live cache only when the owner runs `--write`.

**Architecture:** `scripts/repair_correction_cache.py` = pure repair core (`repair_rows`, `parse_stats`) + thin I/O shell (WebSocket statistics read, Samba read/backup/upload). Live app code is untouched: the next ordinary retrain reads the repaired cache.

**Tech Stack:** Python 3.13, pandas, `websockets`, `pysmb` (same as `scripts/pull_ha_data.py` / `scripts/analyze_energy_signature.py`), pytest.

**Spec:** ROADMAP `#131` + `docs/analysis/2026-12-02-131-123-hygiene-sims.md` (simulation verdict: non-inferior, no metric better → **low priority**, data-correctness fix).

**Base branch:** `dev`. Branch `fix/131-battery-discharge-cache-repair`. Lands on `train/next` like any fix (tooling only, no deploy needed). The `--write` run is a **live data change** and a forecast-changing step through the retrain target → owner-triggered, in its own window, never in the same window as another forecast-changing step (#123 keep-lag, #120 flip, #106 hint).

## Global Constraints

- Repair **battery discharge only** (`sensor.solaredge_i1_b1_energy_export` → `battery_discharge.csv`). Grid export differences are statistics artifacts (NaN/0 stats on 07-16/07-24, +56.8 kWh spike 07-25 00 h) and battery charge differences are installation days only — both out of scope, stated in the script's help text.
- Replace a row only if `stat − cache > 0.2 kWh` **and** timestamp `< 2026-10-17 00:00` (reset-aware fix 3fc9265, alpha-25, deployed 2026-10-16). Positive differences only: the bug only ever lost discharge.
- Skip (and report) any statistic `< 0` or `≥ MAX_HOURLY_KWH` (`energy_forecast.const.MAX_HOURLY_KWH`, 50.0).
- Hours are naive local time, `Europe/Zurich`; HA's two UTC buckets of the repeated autumn hour are summed (`analyze_energy_signature._stats_frame(..., tz="Europe/Zurich")`).
- Default run never writes to HA. `--write` must: back up the remote file to `battery_discharge.csv.bak-<YYYYMMDDTHHMM>` on the same share first, re-download immediately before upload and recompute from that copy, and abort if the backup fails.
- Credentials only from env (`EM_HA_TOKEN`, `EM_SMB_USER`, `EM_SMB_PASSWORD`), never in files or output.
- Tests run with `/home/jovyan/my_envs/ha-energy-forecast/bin/python -m pytest`.

## Review Focus

1. **Live app overwrites the upload** — the app reads, merges and rewrites the cache on every hourly update; an upload landing mid-update is lost. Expected: the runbook uploads between :10 and :50 and the script's `--verify` mode, run after the next two hourly updates, reports all 101 repaired rows still present (exit 1 if not; re-running `--write` is safe because the repair is idempotent).
2. **Second run** — running `--write` twice must change nothing the second time (diff empty, no upload, "nothing to repair").
3. **Rows absent from the cache** — an hour present in statistics but missing from the cache must not be appended (the app's coverage rules decide which hours exist); report the count.
4. **Statistics gaps** — an hour with NaN/missing statistic leaves the cache row as is.
5. **Duplicate cache timestamps** (mixed-format strings for the same hour) — compare on the last value per hour, as `backtest.data._csv` does, and write the repaired value to every row of that hour.

---

### Task 1: Repair core

**Files:**
- Create: `scripts/repair_correction_cache.py`
- Test: `tests/test_repair_correction_cache.py`

**Interfaces:**
- Produces:
  - `REPAIR_BEFORE = pd.Timestamp("2026-10-17")`, `MIN_DIFF_KWH = 0.2`
  - `repair_rows(cache: pd.DataFrame, stats: pd.Series, before: pd.Timestamp = REPAIR_BEFORE, min_diff: float = MIN_DIFF_KWH) -> tuple[pd.DataFrame, pd.DataFrame]` — `cache` has columns `timestamp, kwh` (timestamp as read from CSV, string or datetime); `stats` is hourly kWh indexed by naive local timestamps. Returns `(repaired_cache, diff)`; `repaired_cache` keeps the input's row order, columns and timestamp strings (only `kwh` changes); `diff` has columns `timestamp, cache_kwh, stat_kwh, delta`, one row per repaired hour, sorted.
  - `skipped_stats(stats: pd.Series) -> pd.Series` — the statistics rejected as implausible (`< 0` or `≥ MAX_HOURLY_KWH`).

- [ ] **Step 1: Write the failing tests** (synthetic frames, no I/O)

```python
def test_repairs_only_positive_gaps_before_cutoff():
    cache = frame({"2026-08-01 21:00": 0.0, "2026-08-01 22:00": 0.30, "2026-10-17 21:00": 0.0})
    stats = series({"2026-08-01 21:00": 0.9, "2026-08-01 22:00": 0.45, "2026-10-17 21:00": 1.2})
    repaired, diff = repair_rows(cache, stats)
    assert list(repaired["kwh"]) == [0.9, 0.30, 0.0]      # 0.15 gap below 0.2; 10-17 after cutoff
    assert list(diff["delta"]) == [pytest.approx(0.9)]

def test_negative_difference_never_applied():
    repaired, diff = repair_rows(frame({"2026-08-01 21:00": 1.5}), series({"2026-08-01 21:00": 0.2}))
    assert diff.empty and repaired["kwh"].tolist() == [1.5]

def test_implausible_and_missing_stats_left_alone():
    cache = frame({"2026-08-01 20:00": 0.0, "2026-08-01 21:00": 0.0, "2026-08-01 22:00": 0.0})
    stats = series({"2026-08-01 20:00": -3.0, "2026-08-01 21:00": 56.8})   # 22:00 missing
    repaired, diff = repair_rows(cache, stats)
    assert diff.empty and len(skipped_stats(stats)) == 2

def test_hours_missing_from_cache_are_not_appended():
    repaired, _ = repair_rows(frame({"2026-08-01 21:00": 0.0}), series({"2026-08-01 21:00": 1.0, "2026-08-01 22:00": 1.0}))
    assert len(repaired) == 1

def test_idempotent():
    cache = frame({"2026-08-01 21:00": 0.0}); stats = series({"2026-08-01 21:00": 1.0})
    once, _ = repair_rows(cache, stats)
    _, diff2 = repair_rows(once, stats)
    assert diff2.empty

def test_duplicate_hour_rows_all_repaired_and_strings_kept():
    cache = pd.DataFrame({"timestamp": ["2026-08-01 21:00:00", "2026-08-01T21:00:00"], "kwh": [0.0, 0.0]})
    repaired, diff = repair_rows(cache, series({"2026-08-01 21:00": 1.0}))
    assert repaired["kwh"].tolist() == [1.0, 1.0] and len(diff) == 1
    assert repaired["timestamp"].tolist() == cache["timestamp"].tolist()
```

(`frame` / `series` are small local helpers in the test file building `timestamp, kwh` frames and a `DatetimeIndex` series.)

- [ ] **Step 2: Run to verify failure** — `/home/jovyan/my_envs/ha-energy-forecast/bin/python -m pytest tests/test_repair_correction_cache.py -v` → FAIL (module missing). The test file imports the script with `importlib` from `scripts/` the way `tests/test_check_ha_status.py` does.

- [ ] **Step 3: Implement `repair_rows` and `skipped_stats`.** Parse timestamps with `pd.to_datetime(..., format="mixed")` into a helper column, compare on `groupby(hour).last()`, write the stat value back to every row of a repaired hour, drop the helper column.

- [ ] **Step 4: Run to verify pass** — same command → PASS.

- [ ] **Step 5: Commit** — `git commit -m "feat(#131): battery-discharge cache repair core"`

### Task 2: CLI shell — dry run, write, verify

**Files:**
- Modify: `scripts/repair_correction_cache.py`
- Test: `tests/test_repair_correction_cache.py`

**Interfaces:**
- Consumes: Task 1's `repair_rows`, `skipped_stats`; `analyze_energy_signature._stats_frame`, `HA_URL`; `pull_ha_data`'s Samba constants (`HA_HOST`, `SMB_SHARE`, `FORECAST_REMOTE`).
- Produces: `main(argv: list[str] | None = None, *, fetch_stats=..., smb=...) -> int` with injectable `fetch_stats() -> pd.Series` and an `smb` object exposing `read(path) -> bytes`, `write(path, data: bytes) -> None` (tests pass fakes). Modes:
  - default (dry run): read remote cache, fetch stats from `2026-07-01`, print diff summary (hours, kWh, by hour of day, first/last), skipped-stat count, hours-not-in-cache count; save `data/repair_131/battery_discharge.csv.orig`, `…repaired`, `diff.csv` locally; exit 0. No `smb.write` call.
  - `--write`: as dry run, then `smb.write(<remote>.bak-<stamp>, original_bytes)`, re-read remote, recompute on the fresh copy, upload; print "nothing to repair" and skip both writes when the diff is empty; exit 0.
  - `--verify`: re-read remote, recompute; exit 0 if the diff is empty, else print the remaining hours and exit 1.

- [ ] **Step 1: Write the failing tests** with a fake `smb` (dict-backed) and fake `fetch_stats`:
  - `test_dry_run_never_writes` — `main([])` → `fake.writes == []`, return 0.
  - `test_write_backs_up_then_uploads` — `main(["--write"])` → writes in order `[*.bak-*, battery_discharge.csv]`; backup bytes equal the original; uploaded file repaired.
  - `test_write_aborts_when_backup_fails` — fake raises on the `.bak` write → no upload, non-zero return.
  - `test_write_twice_second_is_noop` — second `main(["--write"])` makes no writes, prints "nothing to repair".
  - `test_verify_exit_codes` — 1 before the write, 0 after.
- [ ] **Step 2: Run to verify failure.**
- [ ] **Step 3: Implement `main`** (argparse; real `fetch_stats` uses `websockets` + `recorder/statistics_during_period`, `period: hour`, `types: ["change"]`, statistic id `sensor.solaredge_i1_b1_energy_export`, `_stats_frame(..., tz="Europe/Zurich")`; real `smb` wraps `SMBConnection` like `pull_ha_data.py`). The help text states why grid export and battery charge are excluded.
- [ ] **Step 4: Run the full suite** — `/home/jovyan/my_envs/ha-energy-forecast/bin/python -m pytest tests/ -q` → all pass.
- [ ] **Step 5: Live dry run (read-only)** — `/home/jovyan/my_envs/ha-energy-forecast/bin/python scripts/repair_correction_cache.py` → expect ≈ 101 hours, ≈ +37.1 kWh, 0 after 2026-10-17, hours concentrated at 20–23 h and 06 h. A materially different count is a stop: report to the owner.
- [ ] **Step 6: Commit** — `git commit -m "feat(#131): dry-run/write/verify CLI for the battery-discharge cache repair"`

### Task 3: Docs and hand-off

**Files:**
- Modify: `CHANGELOG.md` (`[Unreleased]`, via `/changelog`), `ROADMAP.md` (#131 status + runbook pointer), `memory/project_battery_discharge_cache_gap.md`, `MEMORY.md`

- [ ] **Step 1:** ROADMAP #131 gets the owner runbook:
  1. Pick a window with no other forecast-changing step.
  2. Between :10 and :50 local: `python scripts/repair_correction_cache.py --write`.
  3. After the next two hourly updates: `python scripts/repair_correction_cache.py --verify` → exit 0 (else re-run step 2).
  4. The next ordinary retrain trains on the repaired target; no forced retrain, no deploy.
  5. Rollback: copy the `.bak-<stamp>` file back over `battery_discharge.csv` on the share.
- [ ] **Step 2:** `/changelog` entry; memory file updated (simulation verdict, script name, write still pending owner).
- [ ] **Step 3:** Commit; merge `--no-ff` into `train/next` from the train worktree, full suite there, `git push origin train/next` (per workflow).
