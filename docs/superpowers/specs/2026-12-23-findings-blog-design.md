# Findings blog: design

**Date:** 2026-12-23 · **Status:** independently reviewed once, approved by owner 2026-12-23
**Replaces:** the bi-weekly prompts in `2026-06-22-community-engagement-design.md`

## Why
hef has produced real experiments with pre-registered rules and honest negative results. Sharing them should
bring users, start exchange with forecasting people, and sharpen our own thinking. The seeded "share your MAE"
threads got no replies; a concrete problem thread got 16.

## Goals
- One post per finding: interesting to an average reader, sound enough for a forecaster.
- Claude is the main author. Owner effort: one read and one Discussion post per finding, plus replies.

## Non-goals
Whitepapers, a fixed cadence, code tutorials, release notes.

## Anti-goals
Overclaiming from one house; leaking household routines; hiding the AI authorship; posts nobody approved.

## Approaches
- **A. GitHub Pages blog (chosen by owner 2026-12-23):** permanent links, charts, one home; some one-off setup.
- B. GitHub Discussions only: no setup, but weak for long reads.
- C. Light forum version plus deep blog version: best fit per audience, but double review and drift.

## Post format
1. Title as a question; why a homeowner should care
2. What we tried (one chart, no jargon)
3. What happened, including what did not work
4. What it means for you
5. **For forecasters:** data, setup, metrics, intervals, exploratory/confirmed label, limits

Byline (decided): written by Claude from Martin's experiments, reviewed and approved by Martin.

## Production steps
1. **Claims table (scripted):** every number recomputed from saved result rows, never copied from memory notes,
   with source file, window, block count, interval and exploratory/confirmed label. A mismatch blocks the post.
2. **Draft** text and charts.
3. **Review** by three independent reviewers:
   - forecasting statistician, who gets the row files, recomputes the headline numbers and must answer: was either
     model developed on this window? Are the rule fixed in advance and its outcome stated? Are all its metrics
     shown? Is there a naive baseline? How many blocks?
   - HA user without ML background
   - sceptic for overclaiming and privacy
   At most two rounds; open objections then go to the owner. Any changed number is reviewed again.
4. **Owner** reads, corrects or vetoes, and explicitly approves publishing.

## Soundness rules
- Exploratory unless the rule was fixed before the data was seen and neither model was developed on that data.
- State the pre-registered rule and its outcome, including "inconclusive". Other metrics are labelled secondary.
- An interval that includes zero is "no clear difference". Below 10 week blocks nothing is called clear, only
  "suggestive". Say how many comparisons were made.
- Always show a naive baseline, the bias, and absolute kWh next to percentages.
- Claims are about this house. Intervals cover variation over time, not across homes.

## Privacy rules
- Publish error metrics only, by window or lead time.
- No load profiles by clock hour or weekday (they are the household routine), no dated series, no list of dropped
  days. An exception needs the owner's decision per post.
- Charts are Vega-Altair and may be interactive (owner 2026-12-23). An interactive chart embeds its data, so it may
  hold only the aggregated error figures already in the post's table. A static PNG is the fallback. The chart
  scripts are hosted on the blog, so reading a post sends nothing to a third party.
- No location, names, absences or holidays.
- The hygiene check cannot detect routines or read images, so the sceptic checks both by eye.
- **Every branch pushed to Forgejo becomes public through the GitHub mirror**, this spec included once its branch
  is pushed or merged. Drafts, claims tables and review notes stay local until the owner approves publishing.

## Hosting (Claude's call)
- Orphan `gh-pages` branch in this repo, plain Markdown on GitHub's built-in Jekyll. Publishing does not touch
  `dev`, `main` or a deploy.
- The branch carries its own copy of the pre-commit config and hygiene checker, excluded from the site. The
  checker runs with the local denylist before every push; CI does not cover this branch.
- Pushing publishes at once and cannot be fully undone: one squashed commit per post, only after approval. Never
  edit on GitHub.
- The owner enables Pages once in the GitHub settings; no GitHub login exists in this environment.
- Per post: one Discussion for comments, posted by the owner. A forum note is optional, in the owner's own words,
  after checking the forum's current AI rules.

## Pilot: "Can an AI that has never seen my house keep up with my own model?"
Working title. Source: `data/backtest/chronos/`, `data/backtest/origin_known_fills_{gate,noharm}/`,
`backtest/experiments/chronos_baseline.py`. Chronos-2 against hef, day-ahead, positive = Chronos worse, 95 %
week-block bootstrap. "Fix" = the serve-time fills shipped 2026-12-10.

| | Jan-Mar 2026, 66 days, 12 blocks | Nov-Dec 2026, 25 days, 4 blocks |
|---|---|---|
| 3 h blocks, before fix | +0.5 % [-9.8, +11.3] | -14.6 % [-25.7, -7.2] |
| 3 h blocks, after fix | +4.8 % [-4.1, +13.9] | -0.1 % [-22.8, +17.4] |
| Daily total, before fix | +10.4 % [-19.1, +62.8] | -9.1 % [-39.0, +12.6] |
| Daily total, after fix | +20.9 % [-4.2, +59.6] | +65.1 % [-14.9, +171.3] |

- **Not a fair race after the fix:** the fix was developed on target days 11-10..12-08, so the Nov-Dec "after" rows
  flatter hef. Jan-Mar was its no-harm check, so it is reused as well. Everything here is exploratory.
- **Pre-registered rule (2026-12-17):** Chronos within 2 % of hef on 3 h blocks in both windows, or hef clearly
  better. Neither was met: inconclusive. Chronos failed the energy-manager score in both windows.
- **Hourly error** (Chronos -1.5 % and -8.4 % after the fix) is secondary: it rewards forecasting too low, and
  Chronos runs low by 2.0 and 3.5 kWh/day.
- **Must be in the post:** both models got actual rather than forecast weather; Chronos got 28 days of history and
  no tuning; hef retrains on all history; daily totals add hourly medians, which penalises Chronos; 12 of 78
  Jan-Mar days were dropped for missing meter hours.
- **Framing:** zero-shot against tuned, in one house. Not a ranking of the models.
- The test ran after the fix, so do not claim that Chronos found the bug.

## Later candidates
- The improvement that passed, then failed on fresh data (NaN-lag rows).
- The model was fine, its inputs were not: the fix in detail, only after its holdout verdict.

## Success
Review after three posts or on 2027-06-30, whichever comes first (date proposed by Claude). Continue only with at
least one substantive outside reply on a finding and if the owner still finds the effort worth it.
