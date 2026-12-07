# hef scripts: tracking, safe pull and public-repo hygiene — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Put hef's operational scripts under version control without publishing anything private. Make the data
pull safe and loss-free, and give `scripts/` the same layout, metadata and recipe as ha-energy-manager.

**Architecture:**
- Build a leak guard first: one stdlib checker, `scripts/check_public_hygiene.py`, used by both a pre-commit hook
  and a pytest test over `git ls-files`.
- Then add a small read-only Samba helper (`scripts/_share.py`, the same pattern as EM's, copied rather than
  shared: the repos have shared no code since 2026-06-09).
- Rebuild `pull_ha_data.py` on that helper, with a validated rule per file.
- Then track the reviewed operational scripts one by one with `git add -f`; the blanket `scripts/` ignore stays.
- All work happens in a dedicated worktree. The main tree and the live shadow runner stay on the old untracked
  scripts until the merge.

**Tech Stack:** Python 3.13, pysmb, pytest, ruff, pre-commit 4.x (`language: python` local hook), Forgejo CI.

**Spec:** none. Source: the owner review session of 2026-12-03 (EM `refactor/scripts-consolidation` follow-up)
and an independent plan review the same day; findings are summarised under Context.

## Context (findings 2026-12-03)

- **Most scripts are untracked.** `.gitignore` ignores all of `scripts/` (deliberately: this repo is public).
  Only 5 of the 29 top-level scripts are tracked.
  - **Never committed:** `deploy.py`, `pull_ha_data.py` and `pull_captures.py`.
  - **Tracked code that depends on untracked scripts:** `backtest/shadow_nightly.sh` (calls
    `$DATA/../scripts/pull_captures.py`); `tests/test_check_ha_status.py` and `tests/test_backtest_data.py`
    (both skip when the script is missing).
- **The shadow runner** is the `hef-shadow` container. It loops `.worktrees/train/backtest/shadow_nightly.sh`, so
  `$CODE` is the train worktree, while `$DATA` is the main tree's `data/`.
- **The hef main tree is on a feature branch**, not on `dev`. Once a script is tracked, checking out a branch
  without it deletes the file from the working tree. A "run from the main tree" rule is therefore unreliable after
  tracking: run tracked scripts from `.worktrees/train` and pass the data directory explicitly.
- **`scripts/forecast_audit_2026_11_13/` holds data:** 44 walk-forward `.pkl` and 3 `.txt` outputs. Some contain
  away/people-home series, which is occupancy data. **They must never be published.**
- **Hard-coded default Samba username** in four untracked scripts, and in one old tracked plan doc. The
  locality-specific test fixtures in `tests/test_weather.py` (coordinates, postal code) are already public.
- **`pull_ha_data.py` overwrites every local file.**
  - `pred_history.json` is pruned to 30 days on HA, so every pull also drops older forecasts locally.
  - `energy_history.csv` is legitimately rewritten by the weekly compaction (dedup, tz normalisation, partial-hour
    strip), so a size-only "never shrink" rule would be wrong. Its row count and time span are what must not
    regress.
  - `regime_log.jsonl` is append-only.
- **Live actuals are not stable.** The app evicts EV hours from actuals and once migrated actuals to the target
  basis (`actuals_basis`). An archive must follow live inside the live window and must never mix bases.
- **No tokens, private IPs, e-mail addresses or passwords** were found in the scripts to be tracked; their only
  entity IDs are hef's own `sensor.ha_energy_forecast_*`. `/home/jovyan` paths (the generic Jupyter user) are not
  sensitive.

## Global Constraints

- **Work tree:** `git worktree add .worktrees/scripts-tracking -b chore/scripts-tracking dev`, after checking
  that `git log dev..main --oneline` is empty. Copy the untracked sources needed by Tasks 3–4 in from the main
  tree; the originals stay in place.
- **Main tree:** not modified until Task 8 (post-merge). The main tree's `scripts/pull_ha_data.py` and
  `scripts/pull_captures.py` keep serving PM A.9 and the shadow runner until then.
- **Finish:** merge into `train/next` from `.worktrees/train` (Task 7). No deploy and no tag; nothing under
  `apps/` changes.
- **Nothing is pushed until Task 7's owner review has passed.** This repo is public; a push cannot be undone
  without a force push, which is never allowed.
- **Credentials** come only from `EM_SMB_USER`, `EM_SMB_PASSWORD` and `EM_HA_TOKEN`, with no defaults. A missing
  one prints `NO-CREDENTIAL: …` and exits 2.
- **Tests:** `/home/jovyan/my_envs/ha-energy-forecast/bin/python -m pytest tests/ -q`, full suite after every
  task. Pre-commit: `/home/jovyan/my_envs/ha-energy-forecast/bin/pre-commit`.
- **Bootstrap** (scripts run under `python -I`, which ignores `PYTHONPATH`): put
  `ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "apps")]`
  at the top. Never use `-m scripts.x`.
- **Data directory default:** `default_data_dir() -> Path` returns `<main worktree>/data`, resolved from
  `git rev-parse --path-format=absolute --git-common-dir` (its parent), falling back to `ROOT / "data"`. This
  makes a run from `.worktrees/train` write to the main tree's `data/`, the same place the runner reads.
- **Reference pattern:** EM `scripts/_share.py`, `scripts/README.md` and `tests/test_scripts_catalogue.py`.
  These are currently only on EM `train/next` (`/home/jovyan/work/ha-energy-manager/.worktrees/train`). Copy the
  pattern; never import EM code.

## Review Focus

1. **Someone runs `git add -f` on data** under `scripts/`, `backtest/` or `data/`, or on `apps/apps.yaml`.
   The commit must fail. Task 1: `test_forbidden_paths` and the hook run on a staged `.pkl`.
2. **The remote `energy_history.csv` loses rows or time span** (truncated, or deleted and rebuilt on HA). Keep
   the local copy, write a side file, print a WARNING. A normal compaction (fewer bytes, same span) replaces
   silently. Task 3: `test_history_regression_keeps_local` and `test_history_compaction_replaces`.
3. **A remote `pred_history.json` without `bands`, with an evicted actual, or with a different
   `actuals_basis`.** Missing sections must not crash, an evicted key must leave the archive inside the live
   window, and a different basis must start a separate archive. Task 3: `test_archive_*`.
4. **The pull is interrupted halfway through a capture**, so the sidecar is missing. The next run must re-fetch
   that capture. Task 3: `test_capture_without_sidecar_refetched`.
5. **The shadow runner pulls from the train worktree.** Captures must land in `$DATA/captures`, not in
   `.worktrees/train/data`. Task 3: `test_shadow_wrapper_passes_data_dir` and `test_default_data_dir_from_worktree`.

---

### Task 1: Public-hygiene guard (before anything new is tracked)

**Files:**
- Create: `scripts/check_public_hygiene.py` (`git add -f`; stdlib only; lifecycle `dev`)
- Create: `tests/test_public_hygiene.py`
- Modify: `.gitignore`: add `.hygiene-denylist`, a local file of literal private strings (username, postal code,
  real coordinates), one per line and never tracked
- Modify: `.pre-commit-config.yaml`: add a `repo: local` hook `public-hygiene`, `language: python`,
  `entry: python scripts/check_public_hygiene.py`, `pass_filenames: true`
- Modify: `.forgejo/workflows/test.yml`: `ruff check apps/ tests/ backtest/ scripts/`
- Modify: `docs/superpowers/plans/2026-07-16-physics-sensor-cache-dedup.md:585`: drop the default username
  argument
- Modify: `tests/test_weather.py:565-723`: replace the locality fixtures (coordinates and postal code) with Bern
  (`46.9480,7.4474`, postal code `3011`) wherever the test logic allows. They are already public, so this is
  hygiene, not secrecy, and no presence test is added.

**Interfaces:**
- Produces (`scripts/check_public_hygiene.py`):
  - `RULES: dict[str, re.Pattern]`:
    - `credential_default`: `(getenv|environ\.get)\(\s*['"]EM_[A-Z_]+['"]\s*,\s*['"][^'"]+['"]`
    - `token`: `eyJ[A-Za-z0-9_-]{20,}`
    - `private_ip`: `\b(?:192\.168|10\.\d{1,3})\.\d{1,3}\.\d{1,3}\b`, a full four-octet address, so
      `192.168.1.x` passes
    - `email`: any address except `noreply@…`
  - `FORBIDDEN_PATH: re.Pattern`, matching any of:
    - `^data/`
    - `^apps/apps\.yaml$`
    - `^(scripts|backtest)/.*\.(gz|csv|json|jsonl|txt|db|sqlite|parquet|log)$`
    - `\.pkl(\.gz)?$`, except under `^tests/fixtures/`
  - `load_denylist(root: Path) -> list[str]`: `[]` when `.hygiene-denylist` is absent.
  - `check_file(path: str, text: str, denylist: list[str]) -> list[str]`: violations as `"<path>:<line>: <rule>"`.
  - `main(argv: list[str]) -> int`: checks the given files; exit 1 on any violation.
  - Exempt from the content rules: the checker itself and `tests/test_public_hygiene.py`.

- [ ] **Step 1: Write the failing tests** in `tests/test_public_hygiene.py`:
  - unit tests on `check_file`/`FORBIDDEN_PATH`:
    - `test_rules_hit` (one positive sample per rule);
    - `test_placeholder_ip_allowed` (`192.168.1.x`);
    - `test_jupyter_home_path_allowed`;
    - `test_forbidden_paths` (`scripts/a.pkl`, `data/x.csv`, `apps/apps.yaml` and `foo/b.pkl.gz` hit;
      `tests/fixtures/c.pkl` and `tests/fixtures/composite_golden.json` pass);
    - `test_denylist_literal_hits`.
  - `test_tracked_tree_clean`: runs `main` over `git ls-files`. When git is unavailable it skips, unless the
    `CI` env var is set, in which case it fails.
- [ ] **Step 2: Run the tests.** Expected: the unit tests FAIL (module missing).
- [ ] **Step 3: Implement** the checker. Then `test_tracked_tree_clean` fails on the old plan doc's line 585 and,
  with a local denylist, on `tests/test_weather.py`. Fix both files.
- [ ] **Step 4: Write the local `.hygiene-denylist`** (owner values; never committed). Re-run the tests.
  Expected: PASS.
- [ ] **Step 5: Verify the hook without committing:**
  - `pre-commit run public-hygiene --all-files`: expected Passed.
  - `touch scripts/x.pkl && pre-commit run public-hygiene --files scripts/x.pkl`: expected Failed.
  - `rm scripts/x.pkl`.
- [ ] **Step 6: Run the full suite, then commit** with
  `chore(hygiene): public-repo leak guard (pre-commit + tests), CI lints scripts/`.

### Task 2: `scripts/_share.py` — read-only Samba helper

**Files:**
- Create: `scripts/_share.py` (`git add -f`)
- Create: `tests/smb_fake.py`, copied from EM `tests/smb_fake.py` and extended with
  `connect() -> True`, `file_size` on list entries, and `listPath` raising for missing directories
- Test: `tests/test_share.py`

**Interfaces:**
- Produces:
  - Constants `SMB_HOST = "homeassistant"`, `SMB_SHARE = "addon_configs"`,
    `AD_BASE = "a0d7b954_appdaemon/apps"`, `FORECAST_REMOTE = f"{AD_BASE}/energy_forecast"`,
    `MODELS_REMOTE = f"{FORECAST_REMOTE}/models"`, `CAPTURES_REMOTE = f"{FORECAST_REMOTE}/captures"`.
  - Exceptions `ShareError(RuntimeError)` and `NoCredential(ShareError)`.
  - Functions:
    - `credentials() -> tuple[str, str]`.
    - `connect(client: str = "hef-script", timeout: int = 30)`: imports pysmb lazily.
    - `retrieve(conn, path: str) -> bytes`.
    - `list_entries(conn, remote_dir: str) -> list[tuple[str, int, bool]] | None`: (name, size, is_dir); `None`
      when the directory is missing.
    - `write_atomic(path: Path, data: bytes) -> None`: writes `.part`, then `os.replace`.
    - `default_data_dir() -> Path`, as defined under Global Constraints.
  - `SCRIPT_META` with `lifecycle: "lib"` and `live_writes: False`.

- [ ] **Step 1: Write the failing tests:**
  - `test_missing_user_raises_no_credential`: the message starts `NO-CREDENTIAL`.
  - `test_missing_pysmb_raises_share_error`.
  - `test_list_entries_missing_dir_returns_none`.
  - `test_write_atomic_leaves_no_part`.
  - `test_default_data_dir_from_worktree`: in a temp repo with a worktree, the function called with the
    worktree as root returns `<main>/data`.
- [ ] **Step 2: Run the tests**, expect FAIL; **implement**; **run the tests**, expect PASS; then run the full
  suite.
- [ ] **Step 3: Commit** with `feat(scripts): _share read-only Samba helper (no credential defaults)`.

### Task 3: `pull_ha_data.py` — validated per-file rules, forecast archive, captures folded in

**Files:**
- Create (first tracked version, `git add -f`): `scripts/pull_ha_data.py`, rebuilt on `_share` in the worktree
  from a copy of the main tree's file
- Modify: `backtest/shadow_nightly.sh`: the pull line becomes
  `"$ENVS/ha-energy-forecast/bin/python" -I "$CODE/scripts/pull_ha_data.py" --only captures --data-dir "$DATA"`.
  The `SHADOW_PULL` override is unchanged.
- Modify: `tests/test_backtest_shadow_wrapper.py`: add `test_shadow_wrapper_passes_data_dir`, which greps the
  script for `--data-dir "$DATA"`
- Modify: `backtest/README.md`: the pull command
- Test: `tests/test_pull_ha_data.py`
- **Not** in this task: deleting the main tree's `pull_captures.py` (Task 8).

**Interfaces:**
- Consumes: Task 2's `_share.*`.
- Produces:
  - CLI `pull_ha_data.py [--data-dir DIR] [--only {fixed,caches,models,captures} ...]`. Defaults:
    `default_data_dir()` and everything.
  - Exit codes: 0 ok; 1 a capture skipped or a capture folder unlistable (the old `pull_captures.py` contract);
    2 NO-CREDENTIAL; 3 connection failure.
  - Functions:
    - `history_regressed(local: bytes, remote: bytes) -> str | None`: a reason, or `None`.
    - `merge_pred_archive(archive: dict, live: dict) -> dict`.
    - `archive_name(basis: str) -> str`: `f"pred_history_archive_{basis}.json"`.

**Rules:**

| Remote | Rule |
|---|---|
| `energy_history.csv` | Parse both sides. **Regressed** if the remote has fewer than 90 % of the local rows, a later first timestamp, or an earlier last timestamp. Regressed: keep the local copy, save the remote as `energy_history.csv.remote-<UTC %Y%m%dT%H%M%SZ>`, and print `WARNING: remote energy_history.csv regressed (<reason>) - local copy kept, remote saved as <side>`. Otherwise copy the local file to `energy_history.csv.prev` (one rolling copy) and replace atomically. |
| `regime_log.jsonl` | Append-only: a smaller remote counts as regressed and gets the same side-file and WARNING handling. Otherwise replace. |
| `pred_history.json` | Replace (the exact live copy, which `backtest.live_gate` and `em_score` expect), then merge into `archive_name(live["actuals_basis"])`. |
| `apps.yaml`, cache CSVs (today's name filter, verbatim), `models/*.{pkl,sha256,json}` | Replace atomically. |
| `captures/{retrain,predict}/` | Incremental, using today's `_pull_captures` logic; the sidecar is written last and marks a capture complete. |

`merge_pred_archive` rules:
- The window starts at the earliest timestamp key in live `pred ∪ actuals`.
- For keys at or after the window start, live is authoritative for `pred`, `actuals` and `bands`: archive keys
  missing from live are dropped, which carries evictions over.
- Keys before the window start are kept from the archive.
- Missing sections count as `{}`; unknown top-level keys are copied from live.
- Each basis has its own archive file, so bases never mix.

- [ ] **Step 1: Write the failing tests:**
  - `test_history_regression_keeps_local`: local with 100 rows, remote with 50.
  - `test_history_compaction_replaces`: remote with fewer bytes but the same span and rows; replaced, and
    `.prev` is written.
  - `test_regime_log_smaller_keeps_local`.
  - `test_replace_files_overwritten_atomically`.
  - `test_archive_keeps_history_beyond_window`.
  - `test_archive_follows_eviction_inside_window`.
  - `test_archive_tolerates_missing_and_extra_keys`.
  - `test_archive_name_per_basis`.
  - `test_capture_without_sidecar_refetched`.
  - `test_only_captures_exit_1_on_skip`, `test_missing_credentials_exit_2`, `test_connection_failure_exit_3`.
- [ ] **Step 2: Run the tests**, expect FAIL; **implement**; **run the tests**, expect PASS; then run the full
  suite.
- [ ] **Step 3: Live check (read-only)** from the worktree:
  - Run with `--data-dir <scratchpad>/hefdata`; expect exit 0. A second run fetches no new captures, and the
    archive key count doesn't drop.
  - Run `SHADOW_DATA=<scratchpad>/hefdata bash backtest/shadow_nightly.sh` once; its log shows `pull 0`. Use the
    scratchpad, never the live `data/`, until the merge.
- [ ] **Step 4: Commit** with
  `feat(scripts): pull_ha_data validated rules, per-basis forecast archive, captures folded in (track)`.

### Task 4: Track and clean the operational scripts

**Files:** copy each script from the main tree into the worktree, read it in full, clean it, add `SCRIPT_META`,
and `git add -f`:
- `scripts/deploy.py`:
  - use `_share.connect` and drop the default user;
  - move `from smb.smb_structs import OperationFailure` into `_ensure_dir` (CI has no pysmb);
  - write paths are unchanged (a backup-before-write helper is a follow-up).
- `scripts/check_ha_status.py`, `scripts/check_ha_logs.py`, `scripts/check_cold_onset_gate.py`
- `scripts/measure_override_trim_122.py`: needs the full bootstrap (`apps/` and root) because it unpickles
  captures; fix its docstring, which names `measure_122.py`.
- `scripts/measure_dhw_cycle_energy_126.py`, only if ROADMAP #126 is still open; otherwise leave it out
  (local, Task 8).
- Modify: `tests/test_check_ha_status.py`: remove the "gitignored/local-only" skip.
- Modify: `tests/test_backtest_data.py`: delete `test_parity_with_backtest_regime_label`. It compared against an
  untracked one-off and never ran in CI.
- Test: `tests/test_deploy.py` (new)

**Interfaces:**
- Consumes: Task 2's `_share.connect` and `retrieve`.
- Produces: tracked scripts, each with
  `SCRIPT_META = {"lifecycle", "purpose", "reads", "writes", "creds", "live_writes"[, "cadence"]}`. Lifecycle
  values are `lib|pull|score|check|ops|watch|dev`; `deploy.py` is `ops` with `live_writes: True`.

- [ ] **Step 1: Write characterization tests** in `tests/test_deploy.py`. Both functions already exist, so these
  pin current behaviour; they pass in the worktree once `deploy.py` is copied in.
  - `test_extract_yaml_block_stops_at_next_top_level_key`
  - `test_patch_apps_yaml_appends_missing_block_only`: an existing block stays byte-identical; a missing block
    is appended once.
  - `test_import_without_pysmb`: with `sys.modules["smb"] = None`, the module imports.
- [ ] **Step 2: Clean each script.**
  - Remove credential defaults.
  - Replace absolute paths with the bootstrap's `ROOT`.
  - Add `SCRIPT_META`.
  - Run `ruff check` and `ruff format`.
- [ ] **Step 3: Gate each file.** Run `pre-commit run public-hygiene --files <file>`, then `git add -f <file>`,
  one file at a time, never the directory.
- [ ] **Step 4: Run the full suite** (including the now-unskipped `test_check_ha_status.py`), then commit with
  `chore(scripts): track deploy, check_* and measure scripts (no credential defaults, SCRIPT_META)`.

### Task 5: Catalogue, recipe and docs

**Files:**
- Create (`git add -f`): `scripts/README.md`. It follows EM's structure (layout, lifecycles, recipe, catalogue)
  with these hef-specific differences:
  - Recipe: new model-replay or experiment work goes into `backtest/experiments/`, not a script.
  - Recipe: the repo is public, so before `git add -f`, run the hygiene hook and read the whole diff; data
    never goes under `scripts/`.
  - Tracked scripts run from `.worktrees/train` (or a `dev` worktree) with the data directory resolved by
    `default_data_dir()`.
  - One-offs stay local in `scripts/local/`.
- Create: `tests/test_scripts_catalogue.py`, ported from EM:
  - every tracked top-level `scripts/*.py` has `SCRIPT_META` and is listed in the README;
  - the read-only tripwire (docstring and comments excluded);
  - `scripts/archive/` is exempt.
- Add `SCRIPT_META` to the 4 already-tracked scripts.
- `git mv scripts/backfill_compare_solaredge.py scripts/archive/`: already public, a finished one-off.
- Modify: `.gitignore`: add `scripts/local/`, with a comment that it is never tracked and may hold personal data.
- Modify: `CHANGELOG.md` `[Unreleased]`, written with the `/changelog` skill.

- [ ] **Step 1: Write the failing catalogue test**; expect FAIL (no README, missing metadata).
- [ ] **Step 2: Write the README and metadata**, do the archive move, then run the full suite and
  `pre-commit run --all-files`. Expected: PASS.
- [ ] **Step 3: Commit** with `docs(scripts): README recipe + catalogue test`.

### Task 6: Whole-branch review

- [ ] **Step 1:** One independent reviewer checks the whole branch diff against this plan, with emphasis on
  public-repo leakage.
- [ ] **Step 2:** Fix the findings, re-run the full suite, commit.

### Task 7: Owner review gate, then merge to the train

- [ ] **Step 1: Generate the review bundle:**
  - `git diff --stat dev...chore/scripts-tracking`
  - every added path from `git diff dev...chore/scripts-tracking --name-status | grep '^A'`
  - `git ls-files scripts`
  - the result of `pre-commit run public-hygiene --all-files`
- [ ] **Step 2: Owner approval** (AskUserQuestion): *Publish* / *Drop file(s)* / *Not yet*. Nothing is pushed
  before *Publish*.
- [ ] **Step 3: On approval:**
  - `git -C .worktrees/train merge --no-ff chore/scripts-tracking`;
  - run the full suite in the train worktree;
  - plain `git push origin train/next`, and push the branch.

  The shadow runner picks up the new `shadow_nightly.sh` and `pull_ha_data.py` on its next loop.

### Task 8: Post-merge switch-over (local and PM, no git history)

- [ ] **Step 1: Verify the switch-over.** The next shadow log shows `pull 0` from the new command. Run
  `python -I .worktrees/train/scripts/pull_ha_data.py` once; expect exit 0 and the archive file written into
  the main tree's `data/`.
- [ ] **Step 2: Main tree clean-up** (all files are untracked, so this is a plain `mv` or `rm`):
  - delete `scripts/pull_captures.py`;
  - move to `scripts/local/`: the one-off `analyze_*`, `backtest_*`, `indoor_projection_candidate.py`,
    `measure_deficit_recovery.py`, `replay_*.py`, `forecast_audit_2026_11_13/`, `forecast_gap_2026_11_04/`,
    and `measure_dhw_cycle_energy_126.py` if it wasn't tracked;
  - move their `*.pkl` and `*.txt` outputs to `data/analysis/<folder>/`.

  Before moving, grep `apps tests backtest` for each name. Docstring mentions (for example `backtest/data.py:3`)
  don't count. Afterwards, `find scripts -name "*.pkl" -o -name "*.txt"` must be empty.
- [ ] **Step 3: PM switch-over.** In `~/.claude/pm/policy.md` (A.9 and §8 hef entries, including the
  contradictory `:197` "pull_ha_data.py itself is not on this list" line) and `~/.claude/skills/pm/SKILL.md`:
  - hef pulls run from `.worktrees/train` as `scripts/pull_ha_data.py` (data directory resolved automatically);
  - `pull_captures.py` becomes `pull_ha_data.py --only captures`;
  - hef entries defer run details to `SCRIPT_META`;
  - `measure_override_trim_122.py` runs with `-I`, now that the bootstrap adds `apps/`.
- [ ] **Step 4: Memory and local rules.**
  - hef `CLAUDE.md` (local): point to `scripts/README.md` and record "public repo: `git add -f` only after the
    hygiene hook".
  - `MEMORY.md` plus `memory/project_scripts_tracking.md`; update `memory/project_shadow_runner.md` with the new
    pull command.

## Follow-ups (not in this plan)

- **Backups in hef `deploy.py`.** It writes to the live share without a backup, unlike EM's. Add a
  backup-before-write helper.
- **Old history.** The default username line and the locality fixtures stay in this public repo's history.
  Scrubbing them needs a force push and history rewrite, which is the owner's decision. The Samba password has
  never been in the repo.
