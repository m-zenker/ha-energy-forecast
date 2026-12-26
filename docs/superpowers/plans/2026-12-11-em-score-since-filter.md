# em_score: filter before the arm-code check, and score post-ship origins only — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `python -m backtest.em_score … --since 2026-12-11` scores the post-ship window. Today it refuses because of rows the window leaves out.

**Architecture:** `em_score_rows` checks that all rows share one arm code before it applies `--since`. The 37 origins of 11-24..12-03 carry `f32b90a27731` and the newer ones `9226c29eb629`, so every call refuses. Move the check after the window filters. Add an optional origin filter as well: `--since` is a *target-day* filter, and the 48 h horizon lets origins from before a ship (12-09 06:00 … 12-10 18:00, old app code) forecast days after it.

**Tech Stack:** Python 3.13, pandas, pytest. Backtest tooling only, nothing in `apps/`, nothing to deploy.

**Spec:** none. Found 2026-12-11 in the /pm session: the C-123-HEF-4 command (`~/.claude/pm/checks/ha-energy-forecast.md`) prints `EM rule: no verdict — rows come from different arm code: 9226c29eb629, f32b90a27731`.

OWNER-APPROVED docs/superpowers/plans/2026-12-11-em-score-since-filter.md 2026-12-11

**Base:** `dev` (74f94bd; `train/next` differs only by a ROADMAP commit). Branch `fix/em-score-since-filter`, worktree `.worktrees/em-score-since`. **Size:** XS. **Risk tags:** NONE (backtest/ only).

## Global Constraints

- Do not edit `backtest/walkforward.py`, `regime_arms.py`, `shadow.py`, `capture_replay.py` or `env.py`. They are the shadow arm-code hash; `em_score.py` is outside it on purpose (its docstring says so).
- Keep the CLI read-only: no writes, no network.
- Keep the current default behaviour of `--since` and existing callers unchanged. `step9_both_codes.py` and the earlier readings call `em_score_rows` positionally.
- Tests: `/home/jovyan/my_envs/ha-energy-forecast/bin/python -m pytest tests/ -q`, full suite, one at a time.

## Review Focus

1. `--origin-since` excludes every origin of a window → reason `no rows` (not a crash, not a verdict on zero origins).
2. Mixed arm code *inside* the filtered window still refuses: the check moves, it is not weakened.
3. An origin exactly at `--origin-since` is kept (inclusive, like `--since`).
4. The origin column is naive local wall-clock (`2026-12-11 00:00:00`). `--origin-since "2026-12-10 20:06"` compares naive to naive, with no tz conversion.
5. The parity filter and the every-arm-present filter still run before the code check, so a parity-failed origin from an old code does not trip it.

---

### Task 1: Window filters before the arm-code check, plus `--origin-since`

**Files:**
- Modify: `backtest/em_score.py` (`em_score_rows` ~32-63, `main` ~81-97, module docstring usage line)
- Test: `tests/test_backtest_em_score.py`
- Docs: `backtest/README.md` (em_score paragraph: one line on `--origin-since`), `CHANGELOG.md` `[Unreleased]` (via the `/changelog` skill)

**Interfaces — produces:**
- `em_score_rows(rows, actuals, daily_temp, since, ref="base", noise="s1", arms=None, origin_since: pd.Timestamp | None = None) -> dict`. The new keyword comes last, so positional callers are unchanged.
- CLI flag `--origin-since` (default `None`, help "first forecast origin, local time, e.g. the ship time").

- [ ] **Step 1: Write the failing tests** in `tests/test_backtest_em_score.py`, reusing `_shadow`, `_em_rows`, `_actual`, `TEMP`, `HOURS`:

```python
def test_em_score_rows_ignores_arm_code_outside_the_window():
    arms = lambda days: [_em_rows("base", 0.0, 0.2, days), _em_rows("s1", 0.0, 0.19, days), _em_rows("dnb", 0.0, 0.05, days)]
    old = _shadow(*arms(range(5, 12)), code="old")    # targets end on day 13
    new = _shadow(*arms(range(14, 28)), code="new")   # HOURS/_actual cover 30 days
    since = HOURS[0] + pd.Timedelta(days=14)
    res = es.em_score_rows(pd.concat([old, new], ignore_index=True), _actual(), TEMP, since)
    assert res["reason"] is None and res["codes"] == ["new"]

def test_em_score_rows_still_refuses_mixed_code_inside_the_window():
    # existing test_em_score_rows_refuses_mixed_arm_code keeps passing unchanged (since = HOURS[0])

def test_em_score_rows_origin_since_drops_earlier_origins():
    rows = _shadow(_em_rows("base", 0.0, 0.2), _em_rows("s1", 0.0, 0.19), _em_rows("dnb", 0.0, 0.05))
    cut = sorted(rows["origin"].unique())[1]
    res = es.em_score_rows(rows, _actual(), TEMP, HOURS[0], origin_since=pd.Timestamp(cut))
    assert res["origins"] == rows.loc[rows["origin"] >= cut, "origin"].nunique()   # inclusive

def test_em_score_rows_origin_since_after_all_origins_gives_no_rows():
    assert es.em_score_rows(rows, _actual(), TEMP, HOURS[0], origin_since=rows["origin"].max() + pd.Timedelta(hours=1))["reason"] == "no rows"

def test_main_passes_origin_since(monkeypatch):  # patch CaptureFrame.from_capture / sh.load_rows / em_score_rows; assert the parsed Timestamp arrives
```

`_em_rows(arm, day_off, night_off, days=range(5, 25))` (in `tests/test_backtest_wf_score.py`) issues 06 h and 18 h runs 48 h ahead. Do not change the helper.

- [ ] **Step 2: Run, expect FAIL.** `…/python -m pytest tests/test_backtest_em_score.py -q`: the first test fails with `different arm code`, the origin tests with `TypeError: unexpected keyword 'origin_since'`.

- [ ] **Step 3: Implement.** Order inside `em_score_rows`:
  1. empty → `no rows`;
  2. `origin_since` filter (`rows["origin"] >= origin_since`), then empty → `no rows`;
  3. parity filter;
  4. every-arm-present filter;
  5. `attach_actuals`;
  6. `day >= since`, then empty → `no rows`;
  7. **then** `codes` and the mixed-code refusal;
  8. the rest unchanged.

  In `report()`, add `origins since <ts>` to the header line when `origin_since` is set. To do that, `res` carries `origin_since` (`None` default).

- [ ] **Step 4: Run, expect PASS**: the file, then the full suite. Expected: 2070 + new tests passed, 1 skipped.

- [ ] **Step 5: Real-data check (read-only).** From the worktree, run with `PYTHONPATH=apps:.` in the `ha-energy-forecast` env:

  `python -m backtest.em_score /home/jovyan/work/ha-energy-forecast/data/captures --out /home/jovyan/work/ha-energy-forecast/data/backtest/shadow --since 2026-12-11 --origin-since "2026-12-10 20:06"`

  Expected: no `different arm code` line. With today's data, `no complete decision window` (3 post-ship origins) or a verdict list. The same command without `--origin-since` must also no longer print `different arm code`.

- [ ] **Step 6: Commit** (specific files, never `-A`): `backtest/em_score.py tests/test_backtest_em_score.py backtest/README.md CHANGELOG.md docs/superpowers/plans/2026-12-11-em-score-since-filter.md`. Message: `fix(backtest): em_score filters the window before the arm-code check, adds --origin-since`.

### After the branch (PM, not the implementer)

- Merge into `train/next` with a B.1 click. It ships with the next `/pm evening` and needs no deploy step: the PM runs it from `.worktrees/train`.
- Update check C-123-HEF-4 (and C-2026-12-25-HEF-RESCORE where it uses `em_score`): command `… --since 2026-12-11 --origin-since "2026-12-10 20:06"`.
- Policy §8 `backtest.em_score` entry: the new flag only filters and stays read-only. Add one line via a B.7 click.
