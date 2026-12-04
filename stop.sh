#!/usr/bin/env bash
# Adapted from Mia's AI Lab’s GLM TensorFold launcher for this four-Spark recipe.
# Drain rank zero and stop this recipe's four containers.
set -euo pipefail
case "${1:-}" in
  '') ;;
  -h|--help|help) printf 'Usage: ./stop.sh\n'; exit 0 ;;
  *) printf 'Usage: ./stop.sh\n' >&2; exit 2 ;;
esac
(( $# == 0 )) || { printf 'Usage: ./stop.sh\n' >&2; exit 2; }
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./scripts/prepare.sh
source ./scripts/tp4.sh
read_nvidia_ring
[[ "$CONTAINER_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || fail E_CONFIG 'Invalid container name.'
[[ "$STOP_TIMEOUT" =~ ^[1-9][0-9]*$ && "$LOG_KEEP" =~ ^[1-9][0-9]*$ ]] || fail E_CONFIG 'STOP_TIMEOUT and LOG_KEEP must be positive integers.'
if [[ "$DRY_RUN" == 1 ]]; then
  log "Drain and stop $CONTAINER_NAME only on ranks owned by this recipe, then archive their logs under $LOG_DIR."
  exit 0
fi
umask 077
if [[ "${GLM_STOP_LOCK_HELD:-0}" != 1 ]]; then
  mkdir -p -- "$STATE_DIR"
  exec 8>"$STATE_DIR/start.lock"
  flock -n 8 || fail E_LOCK 'Another start or stop is in progress.'
fi

public_ranks
if [[ -n "${GLM_MEMGUARD_HEAD_ID:-}" && "${PUBLIC_IDS[0]}" != "$GLM_MEMGUARD_HEAD_ID" ]]; then
  log 'The monitored rank has already exited.'
  exit 0
fi
if [[ -z "${PUBLIC_IDS[0]}${PUBLIC_IDS[1]}${PUBLIC_IDS[2]}${PUBLIC_IDS[3]}" ]]; then
  rm -f -- "$STATE_DIR/rank.key"
  log "No $CONTAINER_NAME containers to stop."
  exit 0
fi

# All four owners have been checked. Use the recorded immutable container IDs.
for rank in 0 1 2 3; do
  [[ "${PUBLIC_RUNNING[rank]}" == true ]] || continue
  id=${PUBLIC_IDS[rank]}
  log "Stopping rank $rank (grace period ${STOP_TIMEOUT}s)."
  if ! rank_docker "$rank" stop -t "$STOP_TIMEOUT" "$id" >/dev/null; then
    running=$(rank_docker "$rank" inspect -f '{{.State.Running}}' "$id") || fail E_STOP "Cannot verify rank $rank after stop."
    if [[ "$running" == true ]]; then
      rank_docker "$rank" kill "$id" >/dev/null || fail E_STOP "Cannot terminate rank $rank."
    fi
  fi
  running=$(rank_docker "$rank" inspect -f '{{.State.Running}}' "$id") || fail E_STOP "Cannot verify that rank $rank stopped."
  [[ "$running" == false ]] || fail E_STOP "Rank $rank is still running."
done

mkdir -p -- "$LOG_DIR"
log_root=$(cd -- "$LOG_DIR" && pwd -P)
current=$(readlink -f "$LOG_DIR/current" 2>/dev/null || true)
if [[ -d "$current" && "$(dirname -- "$current")" == "$log_root" && "$(basename -- "$current")" == run-tp4-* ]]; then
  run_dir=$current
else
  run_dir=$(mktemp -d "$log_root/run-tp4-stopped-XXXXXXXX")
fi
for rank in 0 1 2 3; do
  id=${PUBLIC_IDS[rank]}
  [[ -n "$id" ]] || continue
  rank_docker "$rank" logs --timestamps "$id" > "$run_dir/rank$rank.log" 2>&1 || warn W_LOG "Could not save rank $rank logs."
done
archive="$log_root/glm53-tfq3-tp4-$(date -u +%Y%m%dT%H%M%SZ)-$$.tar.gz"
tar -czf "$archive.tmp" -C "$run_dir" . || fail E_LOG 'Could not archive rank logs. The stopped containers remain available.'
mv -- "$archive.tmp" "$archive"
for rank in 0 1 2 3; do
  id=${PUBLIC_IDS[rank]}
  [[ -n "$id" ]] || continue
  rank_docker "$rank" rm "$id" >/dev/null || fail E_STOP "Could not remove the stopped rank $rank container."
  if (( rank != 0 )); then
    wssh_n "$rank" sh -c 'rm -f -- "$HOME/$1/state/rank.env" "$HOME/$1/state/rank.key"' sh "$TP4_WORKER_CACHE_REL" || warn W_STOP "Could not remove rank $rank's temporary environment."
  fi
done
if [[ -L "$LOG_DIR/current" && "$(readlink -f "$LOG_DIR/current")" == "$run_dir" ]]; then
  rm -- "$LOG_DIR/current"
fi
rm -rf -- "$run_dir"
python3 -B - "$log_root" "$LOG_KEEP" <<'PY'
from pathlib import Path
import sys
archives = sorted(Path(sys.argv[1]).glob("glm53-tfq3-tp4-*.tar.gz"), key=lambda path: path.stat().st_mtime_ns, reverse=True)
for path in archives[int(sys.argv[2]):]:
    path.unlink()
PY
rm -f -- "$STATE_DIR/rank.key"
log "Stopped the GLM ranks. Logs: $archive"
