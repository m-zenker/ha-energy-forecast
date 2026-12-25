#!/bin/bash
# One shadow run: pull new captures from HA (read-only), then log the arms' forecasts. Safe to run any time.
# Needs EM_SMB_USER / EM_SMB_PASSWORD in the environment for the pull, and EM_HA_TOKEN to report failures to HA.
# Exit: run's code, else 1 if the pull failed; 3 if the run was skipped because live has other library versions.
# SHADOW_DATA, SHADOW_PULL, SHADOW_RUN and SHADOW_GUARD override the defaults (used by the tests).
set -u
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DATA=${SHADOW_DATA:-/home/jovyan/work/ha-energy-forecast/data}
ENVS=/home/jovyan/my_envs
OUT=$DATA/backtest/shadow
mkdir -p "$OUT/log"

exec 9>"$OUT/.lock"
flock -n 9 || { echo "another shadow run is active"; exit 0; }

LOG=$OUT/log/$(date +%F).log
started=$(date +%s)
cd "$CODE" || exit 1
export PYTHONPATH=apps:. PYTHONDONTWRITEBYTECODE=1
guard() {
  if [ -n "${SHADOW_GUARD:-}" ]; then timeout 120 "$SHADOW_GUARD" "$@"
  else timeout 120 "$ENVS/ha-energy-forecast-live/bin/python" -m backtest.shadow_guard "$@"; fi
}
{
  echo "== $(date -Is) shadow run"
  # smb is only in the test env; the arms need the env that matches the HA host
  if [ -n "${SHADOW_PULL:-}" ]; then timeout 600 "$SHADOW_PULL"
  else timeout 600 "$ENVS/ha-energy-forecast/bin/python" -I "$CODE/scripts/pull_ha_data.py" --only captures --data-dir "$DATA"; fi
  pull=$?
  [ $pull -eq 0 ] || echo "pull failed (exit $pull); continuing with local captures"
  guard check "$DATA/captures"
  if [ $? -eq 3 ]; then run=3  # only a proven mismatch skips the run, a crashed check does not
  elif [ -n "${SHADOW_RUN:-}" ]; then "$SHADOW_RUN" run "$DATA/captures" --out "$OUT" --pull-exit $pull; run=$?
  else "$ENVS/ha-energy-forecast-live/bin/python" -m backtest.shadow run "$DATA/captures" --out "$OUT" --pull-exit $pull; run=$?; fi
  echo "== $(date -Is) done: pull $pull, run $run"
} >>"$LOG" 2>&1

ls -1 "$OUT"/log/*.log | sort | head -n -30 | xargs -r rm -f
code=$run
[ $code -eq 0 ] && [ $pull -ne 0 ] && code=1
# explaining a parity failure can crash or time out: then alert without it
{ guard report $code "$LOG" --captures "$DATA/captures" --out "$OUT" --started $started || guard report $code "$LOG"; } >>"$LOG" 2>&1
exit $code
