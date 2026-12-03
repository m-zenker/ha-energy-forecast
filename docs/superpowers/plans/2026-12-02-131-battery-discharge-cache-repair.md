# #131 Battery-Discharge Cache Repair Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A one-off script that restores the 101 hourly battery-discharge values (+37.06 kWh, 2026-07-25 12:00 .. 2026-10-16 20:00) missing from the live `battery_discharge.csv` cache. It uses HA hourly long-term statistics, is dry-run by default, and changes the live cache only when the owner runs `--write`.

**Architecture:** `scripts/repair_correction_cache.py` = pure core (`repair_rows`, `skipped_stats`) + thin I/O shell (WebSocket statistics read; Samba read / backup / atomic upload). Live app code is untouched: the next retrain reads the repaired cache through `_fetch_correction_dfs` → `_apply_target_correction` (`energy_forecast.py:1672-1689`). Repaired rows survive later app writes: `_merge_frames` (`ha_data.py:349-368`) lets fresh HA data win only inside the fetch window (30 d at retrain, 2 d hourly), and the newest repaired hour is 2026-10-16.

**Tech Stack:** Python 3.13, pandas, `websockets`, `pysmb` (patterns of `scripts/pull_ha_data.py`, `scripts/analyze_energy_signature.py`), pytest.

**Spec:** ROADMAP `#131` + `docs/analysis/2026-12-02-131-123-hygiene-sims.md` (simulation: non-inferior on all EM metrics, none better → **low priority**, data-correctness fix; energy-insights totals use the same cache).

**Base branch:** `dev`. Branch `fix/131-battery-discharge-cache-repair`. Tooling only → lands on `train/next`, no deploy. The `--write` run is a **live data change**; it becomes forecast-changing at the **next retrain after the write** (adaptive or weekly, `RETRAIN_INTERVAL_S` = 168 h) → owner-triggered, and no other forecast-changing step (#123 keep-lag flip, step-9 change, #120 flip, #106 hint) between the write and the end of the window after that retrain.

## Global Constraints

- Battery **discharge only** (`sensor.solaredge_i1_b1_energy_export` → `battery_discharge.csv`). Grid-export differences are statistics artifacts (NaN/0 stats 07-16/07-24, +56.8 kWh spike 07-25 00 h); battery-charge differences are installation days only. Both out of scope; the script's `--help` says so.
- Replace a row only if `stat − cache > 0.2 kWh` **and** timestamp `< 2026-10-17 00:00` (reset-aware fix 3fc9265, alpha-25). The 0.2 threshold is kept on purpose for parity with the simulated arm; it leaves ≈ 1.1 kWh (10 h with 0.01–0.2 kWh gaps) unrepaired. Positive differences only.
- Skip and report statistics `< 0` or `≥ MAX_HOURLY_KWH` (`energy_forecast.const.MAX_HOURLY_KWH`, 50.0). `_stats_frame` turns a missing `change` into 0.0 (`groupby().sum()`); harmless under the positive-only rule — the script uses `sum(min_count=1)` in its own copy so a gap stays NaN.
- Hours are naive local, `Europe/Zurich` (same offsets as Europe/Berlin; no DST change before the cutoff). The statistic's `unit_of_measurement` must be `kWh` (`recorder/get_statistics_metadata`); abort otherwise.
- `--write`: back up the remote file to `battery_discharge.csv.bak-<YYYYMMDDTHHMM>`, upload the repaired file as `battery_discharge.csv.tmp`, then `conn.rename` it over the target (no half-written file is ever visible to the app). Abort without upload if the backup fails.
- Local outputs go to `--out-dir` (default `data/repair_131/`): `battery_discharge.csv.orig`, `diff.csv`. Tests always pass `tmp_path`.
- The script inserts `apps/` and `scripts/` into `sys.path` itself (as `analyze_energy_signature.py` does) so a direct run can import `energy_forecast.const` and the two sibling scripts.
- Credentials only from env (`EM_HA_TOKEN`, `EM_SMB_USER`, `EM_SMB_PASSWORD`).
- Every test run is the full suite: `/home/jovyan/my_envs/ha-energy-forecast/bin/python -m pytest tests/ -q`.

## Review Focus

1. **App rewrites the cache around the upload** — writers: hourly `_update_cb` at :01 (with adaptive retrain inside it), weekly retrain anchored to app start, `RELOAD_ENERGY_MODEL` at any time. The atomic rename removes the half-read case; `--verify` (strong form, Task 2) after the next hourly update **and** after the next retrain catches any loss; re-running `--write` is safe (idempotent).
2. **Lost rows** — a cache with fewer rows than the backup, or a repaired timestamp missing, must fail `--verify` (exit 1), not pass as "diff empty".
3. **Second run** — `--write` twice changes nothing the second time ("nothing to repair", no writes).
4. **Hours absent from the cache** are never appended; their count is reported.
5. **Statistics gaps / implausible values** leave the cache row untouched.

---

### Task 1: Repair core

**Files:**
- Create: `scripts/repair_correction_cache.py`
- Test: `tests/test_repair_correction_cache.py` (imports the script via `importlib` from `scripts/`, like `tests/test_check_ha_status.py`)

**Interfaces:**
- Produces:
  - `REPAIR_BEFORE = pd.Timestamp("2026-10-17")`, `MIN_DIFF_KWH = 0.2`
  - `repair_rows(cache: pd.DataFrame, stats: pd.Series, before: pd.Timestamp = REPAIR_BEFORE, min_diff: float = MIN_DIFF_KWH) -> tuple[pd.DataFrame, pd.DataFrame]` — `cache` columns `timestamp, kwh` as read from CSV; `stats` hourly kWh on a naive local `DatetimeIndex`. Returns `(repaired_cache, diff)`; `repaired_cache` keeps row order, columns and timestamp strings (only `kwh` changes); `diff` columns `timestamp, cache_kwh, stat_kwh, delta`, sorted.
  - `skipped_stats(stats: pd.Series) -> pd.Series` — values `< 0` or `≥ MAX_HOURLY_KWH`.

- [ ] **Step 1: Failing tests** (`frame` / `series` are local helpers building `timestamp, kwh` frames and a `DatetimeIndex` series)

```python
def test_repairs_only_positive_gaps_before_cutoff():
    cache = frame({"2026-08-01 21:00": 0.0, "2026-08-01 22:00": 0.30, "2026-10-17 21:00": 0.0})
    stats = series({"2026-08-01 21:00": 0.9, "2026-08-01 22:00": 0.45, "2026-10-17 21:00": 1.2})
    repaired, diff = repair_rows(cache, stats)
    assert list(repaired["kwh"]) == [0.9, 0.30, 0.0]
    assert list(diff["delta"]) == [pytest.approx(0.9)]

def test_negative_difference_never_applied():
    repaired, diff = repair_rows(frame({"2026-08-01 21:00": 1.5}), series({"2026-08-01 21:00": 0.2}))
    assert diff.empty and repaired["kwh"].tolist() == [1.5]

def test_implausible_and_missing_stats_left_alone():
    cache = frame({"2026-08-01 20:00": 0.0, "2026-08-01 21:00": 0.0, "2026-08-01 22:00": 0.0})
    stats = series({"2026-08-01 20:00": -3.0, "2026-08-01 21:00": 56.8, "2026-08-01 22:00": float("nan")})
    repaired, diff = repair_rows(cache, stats)
    assert diff.empty and len(skipped_stats(stats)) == 2

def test_hours_missing_from_cache_are_not_appended():
    repaired, _ = repair_rows(frame({"2026-08-01 21:00": 0.0}), series({"2026-08-01 21:00": 1.0, "2026-08-01 22:00": 1.0}))
    assert len(repaired) == 1

def test_idempotent():
    cache, stats = frame({"2026-08-01 21:00": 0.0}), series({"2026-08-01 21:00": 1.0})
    once, _ = repair_rows(cache, stats)
    assert repair_rows(once, stats)[1].empty
```

- [ ] **Step 2:** full suite → the new tests FAIL (module missing).
- [ ] **Step 3:** implement (parse timestamps with `format="mixed"` into a helper column, compare, write back, drop the helper).
- [ ] **Step 4:** full suite → PASS.
- [ ] **Step 5:** commit `feat(#131): battery-discharge cache repair core`.

### Task 2: CLI — dry run, write, verify

**Files:** Modify `scripts/repair_correction_cache.py`; Test `tests/test_repair_correction_cache.py`

**Interfaces:**
- Consumes: Task 1; `analyze_energy_signature.HA_URL`; `pull_ha_data`'s `HA_HOST`, `SMB_SHARE`, `FORECAST_REMOTE`.
- Produces: `main(argv: list[str] | None = None, *, fetch_stats=None, smb=None) -> int`. `fetch_stats() -> pd.Series`; `smb` exposes `read(path) -> bytes`, `write(path, data: bytes) -> None`, `rename(src, dst) -> None` (tests inject dict-backed fakes). Modes:
  - default (dry run): read remote, fetch stats from 2026-07-01, print hours / kWh / first–last / skipped-stat count / hours-not-in-cache count; write `--out-dir`/`battery_discharge.csv.orig` and `diff.csv`; no `smb.write`; exit 0.
  - `--write`: dry run, then `write(<target>.bak-<stamp>)`, `write(<target>.tmp)`, `rename(.tmp → target)`; empty diff → "nothing to repair", no writes; exit 0.
  - `--verify`: re-read remote; exit 1 unless (a) every timestamp in `--out-dir`/`diff.csv` is present with `kwh == stat_kwh` (±1e-6) and (b) the remote row count ≥ the `.orig` row count; print what is missing.

- [ ] **Step 1: Failing tests** — `test_dry_run_never_writes`; `test_write_backup_tmp_rename_order` (calls in order `.bak-*` write, `.tmp` write, rename; backup bytes == original); `test_write_aborts_when_backup_fails` (no `.tmp`, no rename, return ≠ 0); `test_write_twice_second_is_noop`; `test_verify_exit_codes` (1 before write, 0 after); `test_verify_fails_on_truncated_remote` (remote replaced by its last 48 rows → exit 1). All with `--out-dir tmp_path`.
- [ ] **Step 2:** full suite → new tests FAIL.
- [ ] **Step 3:** implement (argparse; real `fetch_stats` = WebSocket `recorder/get_statistics_metadata` unit check + `recorder/statistics_during_period`, `period: hour`, `types: ["change"]`, `sum(min_count=1)` per local hour; real `smb` wraps `SMBConnection` incl. `rename`).
- [ ] **Step 4:** full suite → PASS.
- [ ] **Step 5: Live dry run (read-only)** — `/home/jovyan/my_envs/ha-energy-forecast/bin/python scripts/repair_correction_cache.py` → expect **101 h, +37.06 kWh, first 2026-07-25 12:00, last 2026-10-16 20:00**, 0 after the cutoff, 0 hours missing from the cache. Any other count → stop and report to the owner.
- [ ] **Step 6:** commit `feat(#131): dry-run/write/verify CLI for the battery-discharge cache repair`.

### Task 3: Docs and hand-off

**Files:** `CHANGELOG.md` (`[Unreleased]`, via `/changelog`), `ROADMAP.md` (#131), `memory/project_battery_discharge_cache_gap.md`, `MEMORY.md`

- [ ] **Step 1:** ROADMAP #131: replace "then a forced retrain" with the runbook:
  1. Pick a window with no other forecast-changing step pending; not within ±5 min of :01 or of the last retrain's minute of day.
  2. `python scripts/repair_correction_cache.py` (dry run; check the Task 2 Step 5 numbers), then `--write`.
  3. `--verify` after the next hourly update → exit 0; again after the next retrain → exit 0 (else re-run `--write`).
  4. The next retrain trains on the repaired target (no forced retrain, no deploy); note its date — that retrain is the forecast-changing step.
  5. Rollback: rename the `.bak-<stamp>` file back over `battery_discharge.csv`.
- [ ] **Step 2:** `/changelog` entry; memory file updated (simulation verdict, script, write pending owner).
- [ ] **Step 3:** commit; merge `--no-ff` into `train/next` from the train worktree, full suite there, `git push origin train/next`.
