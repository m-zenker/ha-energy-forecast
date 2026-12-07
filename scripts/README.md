# scripts/

Operator tooling that runs **from this container** against the live system or local data. The app itself lives in
`apps/energy_forecast/`; model replays and experiments live in `backtest/` (see `backtest/README.md`).

**This repository is public.** `.gitignore` ignores all of `scripts/`, and each script is tracked deliberately with
`git add -f` after the hygiene checks (recipe step 8). `tests/test_scripts_catalogue.py` enforces three rules:
every tracked script has a `SCRIPT_META` header; it is listed in the catalogue below; and a script with
`live_writes: False` contains none of the live-write calls. `tests/test_public_hygiene.py` and the
`public-hygiene` pre-commit hook guard the whole repo against credentials, private data and data files.

## Layout

| Where | What |
|---|---|
| `scripts/<verb>_<object>.py` | Tracked runnable scripts, one CLI each. |
| `scripts/_<name>.py` | Tracked shared helpers (`lifecycle: lib`). Never run directly. |
| `scripts/archive/` | Finished one-offs that were already public. Not maintained, no metadata required. |
| `scripts/local/` | **Never tracked.** Local one-offs and their outputs; may hold personal data. |
| `backtest/`, `backtest/experiments/` | Model replays, walk-forwards, experiments (tracked, tested). |
| `data/` (gitignored) | Pulled live data and analysis outputs. **Never under `scripts/`.** |

## Where to run

Tracked scripts can disappear from the main checkout when it sits on an older branch. Run them from
`.worktrees/train` (or a `dev` worktree). Scripts resolve the data directory with `_share.default_data_dir()`,
which always points at the main checkout's `data/`. `logs/` resolves the same way, so a run from a worktree
reads and writes the same files as one from the main tree.

## Lifecycles (`SCRIPT_META["lifecycle"]`)

| Tag | Meaning | Examples |
|---|---|---|
| `pull` | Copies live data into `data/`, atomically; never lets a regressed remote replace a good local copy. | `pull_ha_data.py` |
| `score` | Computes a gate, a measurement or a report from local data. | `analyze_energy_signature.py`, `measure_*` |
| `check` | One-shot read-only look at live state, logs or a gate. | `check_ha_status.py`, `check_cold_onset_gate.py` |
| `ops` | Changes the live system. | `deploy.py` |
| `dev` | Tooling for development: guards, harnesses. | `check_public_hygiene.py`, `regime_harness.py` |
| `lib` | Imported by the others. | `_share.py` |

## Recipe for a new script

1. **Check first.**
   - Can an existing script take a flag instead?
   - Is the data already in `data/` (`pull_ha_data.py`)?
   - Is it really a model replay or experiment? Then it goes into `backtest/experiments/` (see its contract),
     not here.
2. **One-off or recurring?** A one-off goes into `scripts/local/` and stays untracked. Its outputs go to
   `data/analysis/<topic>/`. If it ends up run again, or a gate or PM depends on it, promote it with this recipe.
3. **Name it** `<verb>_<object>.py`. Helpers are named `_<name>.py`.
4. **Bootstrap** (scripts run under `python -I`, which ignores `PYTHONPATH`):
   ```python
   ROOT = Path(__file__).resolve().parents[1]
   sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "apps")]
   import _share
   ```
   Do not use `python -m scripts.x`. Add `apps/` only when the script imports `energy_forecast` or unpickles
   captures.
5. **Samba only through `_share`:** use `connect()`, `retrieve()`, `list_entries()` and `write_atomic()`. Take
   the host, share and paths from `_share`; never hard-code them.
6. **Credentials come from the environment only:** `EM_SMB_USER`, `EM_SMB_PASSWORD`, `EM_HA_TOKEN`.
   - **Never give a credential a default value.** The hygiene guard rejects it.
   - When one is missing, print `NO-CREDENTIAL: …` and exit 2.
7. **Writes:**
   - Read-only scripts write only to `data/`, `logs/`, an explicit output argument, or stdout.
   - Local writes are atomic (`_share.write_atomic`).
   - Live writes are `ops` only.
8. **Public-repo gate before tracking:**
   - no data files, names, addresses, coordinates, private IPs or e-mail addresses in the file;
   - run `pre-commit run public-hygiene --files scripts/<file>`;
   - read the whole diff;
   - then `git add -f scripts/<file>`, one file at a time, never the directory.

   Private literals that the generic rules can't catch belong in your local `.hygiene-denylist` (gitignored).
9. **Fill in `SCRIPT_META`** after the imports:
   ```python
   SCRIPT_META = {
       "lifecycle": "check", "purpose": "...", "reads": "...", "writes": "...",
       "creds": ["EM_HA_TOKEN"], "live_writes": False, "cadence": "weekly",  # cadence optional
   }
   ```
   The /pm allow-list review (`~/.claude/pm/policy.md` §8) starts from this header, and still reads the whole
   file.
10. **Test it and list it:**
    - Add `tests/test_<script>.py` (fakes in `tests/smb_fake.py`; patch `sys.modules["smb.SMBConnection"]`).
    - A test must never depend on an untracked file.
    - Add a catalogue row below.
    - Anything that must run regularly goes into /pm, never into a reminder.

## Catalogue

| Script | Lifecycle | Live writes | Purpose |
|---|---|---|---|
| `pull_ha_data.py` | pull | no | History, caches, models and live captures into `data/`, plus a long-term forecast archive per actuals basis. `--only captures` serves the shadow runner. |
| `analyze_energy_signature.py` | score | no | Energy-insights shadow: weather-adjusted consumption signature and weekly digest. |
| `backtest_regime.py` | score | no | #110 regime-label backtest. |
| `measure_override_trim_122.py` | score | no | #122 override-trim measurement on live predict captures. |
| `measure_dhw_cycle_energy_126.py` | score | no | #126 DHW reheat-cycle energy vs the model (re-run on or after 2027-01-08). |
| `check_cold_onset_gate.py` | check | no | Cold-onset gate: per-day bias, #118 relative gate verdict, band coverage. |
| `check_regime_stability.py` | check | no | #110 post-deploy regime-label stability. |
| `check_ha_status.py` | check | no | Add-on state, forecast freshness and setup status into `logs/ha_status.md`. |
| `check_ha_logs.py` | check | no | New AppDaemon log errors and warnings into `logs/ha_errors.md`. |
| `deploy.py` | ops | yes | Upload the app, append its `apps.yaml` entry, restart AppDaemon (no backup yet), then wait (max 180 s) for AppDaemon to report started and scan the post-restart log (`--no-wait` skips). |
| `check_public_hygiene.py` | dev | no | Public-repo leak guard (pre-commit hook and CI test). |
| `regime_harness.py` | dev | no | Live-equivalent training harness for `backtest_regime.py`. |
| `_share.py` | lib | no | Samba read helpers, atomic writes, data-directory resolution. |

Archived: `archive/backfill_compare_solaredge.py` (one-off SolarEdge history comparison, 2026).
