# Findings blog: design

**Date:** 2026-12-23 · **Status:** awaiting owner approval
**Replaces:** the bi-weekly prompts in `2026-06-22-community-engagement-design.md`

## Why
hef has produced real experiments with pre-registered rules and honest negative results. Sharing them should
bring users, start exchange with forecasting people, and sharpen our own thinking. The seeded "share your MAE"
threads got no replies; a concrete problem thread got 16.

## Goals
- One post per finding: interesting to an average reader, sound enough for a forecaster.
- Claude is the main author. Owner effort: one read per post, then publish.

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
1. **Claims sheet:** every claim with source file, window, interval, and exploratory/confirmed label.
2. **Recompute** each number from saved result rows, not from memory notes. A mismatch blocks the post.
3. **Draft** text and charts.
4. **Review** by three independent reviewers: forecasting statistician, HA user without ML background, and a
   sceptic for overclaiming and privacy. Repeat until no serious objection remains; after three rounds, open
   objections go to the owner.
5. **Owner** reads, corrects or vetoes, and explicitly approves publishing.

## Soundness rules
- Exploratory unless the rule was fixed before the data was seen. Reused windows are named.
- An interval that includes zero is reported as "no clear difference", never as a win.
- Claims are about this house. Intervals cover variation over time, not across homes.

## Privacy rules
- No raw or dated hourly/daily series; only window-level aggregates and average profiles.
- No location, names, absences or holidays. The public-hygiene check must pass.
- **Every branch pushed to Forgejo becomes public through the GitHub mirror.** Drafts, claims sheets and review
  notes stay local until the owner approves publishing.

## Hosting (Claude's call)
- Orphan `gh-pages` branch in this repo, plain Markdown on GitHub's built-in Jekyll. Publishing does not touch
  `dev`, `main` or a deploy, and the internal files in `docs/` are not rendered as a site.
- The owner enables Pages once in the GitHub settings; no GitHub login exists in this environment.
- Per post: one Discussion for comments and a short forum note, both posted by the owner. The owner writes the
  forum note in their own words, after checking the forum's current AI rules.

## Pilot: "Can a pretrained AI model beat one trained on my house?"
Source: `data/backtest/chronos/`, `backtest/experiments/chronos_baseline.py`.
Chronos-2 against the hef model, day-ahead, change in error with 95 % interval (positive = Chronos worse):

| | Jan-Mar 2026 (66 days) | Nov-Dec 2026 (30 days) |
|---|---|---|
| Hourly error | -1.5 % [-3.8, +0.3] | -7.4 % [-12.9, -2.8] |
| 3 h block error | +4.8 % [-4.1, +14.1] | +2.0 % [-14.9, +22.1] |
| Daily total error | +20.9 % [-3.5, +61.7] | +91.3 % [+21.2, +190.0] |

- Reading: no simple winner. Chronos was better by the hour and worse on daily totals, each clear only in the
  second window. "hef wins" is not supported on 3 h blocks.
- Averaging both models looked best on 3 h blocks, but both windows were reused: exploratory.
- The claims sheet must settle what weather and history each model saw, and whether the comparison is fair.

## Later candidates
- The improvement that passed, then failed on fresh data (NaN-lag rows).
- The model was fine, its inputs were not (serve-time fills): only after its holdout verdict.

## Success
After three posts: at least one substantive outside reply on a finding, and the owner still finds the effort
worth it. Otherwise stop.
