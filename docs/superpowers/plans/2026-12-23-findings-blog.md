# Findings Blog Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A GitHub Pages blog with one reviewed, owner-approved pilot post about Chronos-2 against hef.

**Architecture:** `backtest/claims.py` recomputes every published number from saved walk-forward rows into one claims
table. The draft and chart use only that table and stay in the gitignored `data/blog/` until approval. The site is
an orphan `gh-pages` branch, pushed only after the owner approves.

**Tech Stack:** Python 3.13, pandas, existing `backtest.wf_score` / `em_score`; Vega-Altair 6 with
`vl-convert` from the test env (chart only); GitHub's built-in Jekyll with the `minima` theme.

**Spec:** `docs/superpowers/specs/2026-12-23-findings-blog-design.md`

## Global Constraints
- No Claude session link in commit messages on either branch (owner 2026-12-23).
- **Push nothing** (either branch) before the owner's explicit approval in Task 5: the mirror makes it public.
- Main checkout: `HEF=/home/jovyan/work/ha-energy-forecast`. Code goes in `$HEF/.worktrees/findings-blog` (branch
  `docs/findings-blog`). Drafts, claims and reviews go in `$HEF/data/blog/pretrained-ai/`.
- Test env: `/home/jovyan/my_envs/ha-energy-forecast/bin/python`. To read row pickles use
  `/home/jovyan/my_envs/ha-energy-forecast-live/bin/python` with `PYTHONPATH=apps:.`.
- One test suite at a time on this machine.
- An interval that includes zero is "no clear difference". Below 10 week blocks nothing is "clear", only "suggestive".
- Error metrics only, by window or lead. No load profiles by clock hour or weekday, no dated series, no list of
  dropped days. Interactive charts embed only figures from `claims.csv`; a PNG is the fallback.
- Byline: "Written by Claude from Martin's experiments, reviewed and approved by Martin."
- Saved results under `data/backtest/` are read-only.

## Review Focus
1. The two models' rows cover different origins or hours: compare common (origin, ts) pairs only. (Task 1)
2. Missing meter hours: a day with too few hours is dropped for every arm and counted. (Task 1)
3. A one-sided interval from few weeks: worded "suggestive", never "clear". (Task 1)
4. The site lives under `/ha-energy-forecast/`: images and links must go through `relative_url`. (Tasks 2, 5)
5. A private string or e-mail in a post: the commit on `gh-pages` must fail. (Task 2)

---

### Task 1: Claims table

**Files:** Create `backtest/claims.py`, `tests/test_backtest_claims.py`; modify `backtest/README.md` (one line).

**Interfaces, produces:**
- `wording(lo: float, hi: float, blocks: int) -> str`
- `common_rows(base: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame`: both arms on shared `(origin, ts)` only
- `compare(rows, actual, daily_temp, since, arm="chronos2") -> pd.DataFrame`: columns `metric, days, days_dropped,
  blocks, base, arm, naive, pct, lo, hi, wording`; metrics `mae3, abs_bias, bias, mae`; for `bias` the
  `pct, lo, hi, wording` cells are empty
- CLI `python -m backtest.claims DATA_BACKTEST_DIR OUT_DIR` writes `claims.csv` (plus `window, version, source,
  label` columns) and `em_verdicts.json`

- [ ] **Step 1: Write the failing tests** (synthetic frames, no files)

```python
@pytest.mark.parametrize("lo,hi,blocks,want", [
    (-4.1, 13.9, 12, "no clear difference"),
    (0.0, 5.0, 12, "no clear difference"),
    (-25.7, -7.2, 4, "suggestive"),
    (-25.7, -7.2, 9, "suggestive"),
    (-25.7, -7.2, 10, "clear"),
])
def test_wording(lo, hi, blocks, want):
    assert wording(lo, hi, blocks) == want

def test_common_rows_keeps_only_shared_origin_and_hour():
    # base has origins 1 and 2, other has 2 and 3, same target hours
    out = common_rows(base, other)
    assert set(out["origin"]) == {origin2}
    assert out.groupby("arm").size().nunique() == 1

def test_compare_drops_and_counts_a_day_with_missing_meter_hours():
    # 3 full days, 3 target hours NaN on one of them
    out = compare(rows, actual, daily_temp, since).set_index("metric")
    assert out.loc["mae3", "days"] == 2
    assert out.loc["mae3", "days_dropped"] == 1

def test_compare_sign_and_absolute_kwh():
    # base always 1.0 kWh/h too high, chronos2 always 0.5 too high
    out = compare(rows, actual, daily_temp, since).set_index("metric")
    assert out.loc["mae3", "pct"] == pytest.approx(-50)
    assert out.loc["abs_bias", "base"] == pytest.approx(24)
    assert out.loc["bias", "arm"] == pytest.approx(12)
```

- [ ] **Step 2: Run them.** `/home/jovyan/my_envs/ha-energy-forecast/bin/python -m pytest tests/test_backtest_claims.py -v`
  Expected: FAIL, `backtest.claims` not found.
- [ ] **Step 3: Implement.** Reuse `wf_score.attach_actuals`, `day_ahead`, `add_naive`, `day_table` and
  `paired(..., n_boot=20000, seed=1)`. `blocks` = distinct ISO weeks of the paired days. Target and daily mean
  `temp_c` come from `chronos/inputs.csv`. All rows get `label="exploratory"`. Comparisons:

| window | version | base rows (under `data/backtest/`) | Chronos rows | days |
|---|---|---|---|---|
| Jan-Mar 2026 | before fix | `origin_known_fills_noharm/off/wf_base_0108_0331.pkl` | `chronos/wf_chronos2_0107_0402.csv` | from 2026-01-15 |
| Jan-Mar 2026 | after fix | `origin_known_fills_noharm/on/wf_base_0108_0331.pkl` | same | from 2026-01-15 |
| Nov-Dec 2026 | before fix | `origin_known_fills_gate/off/wf_base_1110_1208.pkl` | `chronos/wf_chronos2_1108_1215.csv` | from 2026-11-16 |
| Nov-Dec 2026 | after fix | `origin_known_fills_gate/on/wf_base_1110_1208.pkl` | same | from 2026-11-16 |

  `em_verdicts.json`: `em_score.em_score_rows` verdict for `chronos2` on the original pilot rows, Jan-Mar
  `rescore_on_fills_0108_0331/base/wf_base_0108_0331.pkl` with noise `.../s1/wf_s1_0108_0331.pkl`, Nov-Dec
  `wf_two_tier_holdoutA/wf_base_1109_1213.pkl` with noise `.../wf_jit_1109_1213.pkl`.
- [ ] **Step 4: Run the tests.** Same command. Expected: PASS.
- [ ] **Step 5: Produce the real table.** From the worktree: `PYTHONPATH=apps:. <live python> -m backtest.claims
  $HEF/data/backtest $HEF/data/blog/pretrained-ai`. It must match the spec's pilot table: `pct` within 0.1 points,
  `lo`/`hi` within 1.5 points, 66 days / 12 blocks and 25 days / 4 blocks, 12 dropped Jan-Mar days, both verdicts
  `FAIL`. **Any mismatch: stop and find the cause; do not edit the expected values.**
- [ ] **Step 6: Full suite, ruff, commit.** `<test python> -m pytest tests/ -q`, then `ruff check` and
  `ruff format` on the two new files. Commit `feat(backtest): claims table for published findings`.

### Task 2: Local site skeleton with its guard

**Files:** orphan branch `gh-pages` in the new worktree `$HEF/.worktrees/gh-pages`: `_config.yml`, `index.md`,
`about.md`, `.pre-commit-config.yaml`, `scripts/check_public_hygiene.py`.

**Interfaces, produces:** a local, unpushed branch; posts go in `_posts/`, images in `assets/<slug>/`.

- [ ] **Step 1: Create it.** `git -C $HEF worktree add --orphan -b gh-pages .worktrees/gh-pages`. `git ls-files`
  there must be empty.
- [ ] **Step 2: Add the guard.** Copy the checker unchanged from `dev` to the same path, because its exemption is by
  path. The pre-commit config holds only the `public-hygiene` hook.
- [ ] **Step 3: Add the site.** `_config.yml`: `title: HA Energy Forecast: findings`, `theme: minima`,
  `url: https://m-zenker.github.io`, `baseurl: /ha-energy-forecast`, `exclude: [scripts]`. `index.md` uses
  `layout: home`. `about.md`: what hef is, link to the repo, the byline, and that results come from one house.
- [ ] **Step 4: Prove the guard works.** Stage a scratch file containing an e-mail address, then one containing a
  line from `$HEF/.hygiene-denylist` (do not print it). Both commits must be refused. Stage a small PNG: the hook
  must pass without a decoding error. Remove all scratch files.
- [ ] **Step 5: Commit locally.** `docs: blog skeleton`. `git ls-remote origin gh-pages` must be empty.

### Task 3: Draft and chart

**Files:** in `$HEF/data/blog/pretrained-ai/`: `post.md`, `chart.py`, `chart.json`, `chart.png`.

**Interfaces, consumes:** `claims.csv` and `em_verdicts.json` from Task 1; no other source of numbers.

- [ ] **Step 1: Chart.** Load the `dataviz` skill first. Altair: 3 h block error in kWh for naive, hef before,
  hef after and Chronos, one panel per window, tooltips with the kWh values. `chart.py` reads only `claims.csv`, runs
  in the test env and writes the Vega-Lite spec `chart.json` and `chart.png`. Check that every number in
  `chart.json`'s data is in `claims.csv`, then open the PNG and check it is legible at phone width.
- [ ] **Step 2: Write `post.md`** with the spec's five sections, title "Can an AI that has never seen my house keep
  up with my own model?" and the byline at the top. The part before "For forecasters" is at most 700 words, defines
  any term it uses and leads with kWh. It must say:
  - before the fix Chronos did better on 3 h blocks in Nov-Dec (suggestive); after it, no clear difference
  - the fix was developed on mostly the same days, so the "after" result flatters hef
  - what it means for a reader choosing between a pretrained and a home-trained forecast, for this house only
- [ ] **Step 3: Write "For forecasters"** with the full claims table and every item under "Pilot" in the spec: the
  pre-registered rule and its inconclusive outcome, both score failures, bias, hourly error as secondary, actual
  weather for both, 28 days of context against full history, summed medians, dropped-day count, number of
  comparisons, reused windows. Link the public repo.
- [ ] **Step 4: Trace check.** List every number in `post.md` beside its `claims.csv` row in `trace.md`. A number
  without a row is removed, or added to `backtest/claims.py` with a test.

### Task 4: Review

**Files:** `$HEF/data/blog/pretrained-ai/review-1.md`, and `review-2.md` if needed.

- [ ] **Step 1: Three fresh, read-only reviewers**, each given the post, chart, claims table and spec:
  - **Statistician**, plus the row files: recompute the headline numbers without `backtest/claims.py`, and answer
    the five questions in the spec's "Production steps".
  - **HA user without ML background**, given only the part before "For forecasters" and the chart: say back the
    finding and the advice, and mark every sentence that was unclear or dull.
  - **Sceptic**: overclaiming, and privacy leaks in the text and by eye in the chart.
- [ ] **Step 2: Fix, then re-review** with the reviewers who objected. The statistician re-checks any changed number.
  At most two rounds; list what is still open for the owner.

### Task 5: Owner approval and publishing

- [ ] **Step 1: Hand over** the post, chart, open objections and a draft Discussion text. Ask for explicit approval
  to publish. **Stop here until it is given.** On a veto, nothing is pushed.
- [ ] **Step 2: Assemble.** Copy the post to `_posts/<publish date>-pretrained-ai-vs-my-model.md` with front matter
  (`layout: post`, `title`, `date`) and `chart.json` and `chart.png` to `assets/pretrained-ai/`, both embedded with
  `_includes/vega-chart.html`, which loads the self-hosted scripts in `assets/vendor/` (owner 2026-12-23: no third
  party). The PNG with alt text shows until the chart has loaded, and stays if it cannot. Squash the branch to one commit and run
  the checker over `git ls-files`.
- [ ] **Step 3: Push** `gh-pages` once, from the private drafts repo (owner 2026-12-28: branch and drafts live there, hef keeps
  no local copy): `git -C /home/jovyan/work/hef-blog-preview/site push http://forgejo:3000/martin/ha-energy-forecast.git gh-pages`.
  Steps 1-2 work in that `site/` checkout. If auto mode refuses, give the owner the exact `!` command.
- [ ] **Step 4: Owner enables Pages** on GitHub: Settings → Pages → Deploy from a branch → `gh-pages`, `/ (root)`.
- [ ] **Step 5: Verify live.** `https://m-zenker.github.io/ha-energy-forecast/`, the post, `chart.json` and the image return 200,
  and `/scripts/check_public_hygiene.py` returns 404.
- [ ] **Step 6: Owner posts the Discussion**; add its link to the post in a second approved push.

### Task 6: Close out

- [ ] **Step 1: Docs.** CHANGELOG entry for `backtest/claims.py` (`changelog` skill). In project memory, update
  `project_community_campaign.md` with the blog, its rules and the review date (three posts or 2027-06-30), and
  correct `project_chronos_baseline_2026_12_17.md`: "base wins" is not supported on 3 h blocks, and Nov-Dec overlaps
  the fix's development days.
- [ ] **Step 2: Schedule the stop-or-continue review** as a dated check in `~/.claude/pm/checks/ha-energy-forecast.md`.
- [ ] **Step 3: Merge `docs/findings-blog` into `train/next`** when the post is published, not before. The owner agreed
  on 2026-12-23 that spec, plan and `claims.py` may be public.
