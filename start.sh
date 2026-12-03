#!/usr/bin/env bash
# Adapted from Mia's AI Lab’s GLM TensorFold launcher for this four-Spark recipe.
# Start GLM-5.3-Flash on a four-Spark NVIDIA switchless ring.
set -euo pipefail
umask 077
case "${1:-}" in
  '') MODE=start ;;
  restart) MODE=restart ;;
  -h|--help|help) printf 'Usage: ./start.sh [restart]\nDRY_RUN=1 shows the launch plan.\n'; exit 0 ;;
  *) printf 'Usage: ./start.sh [restart]\n' >&2; exit 2 ;;
esac
(( $# <= 1 )) || { printf 'Usage: ./start.sh [restart]\n' >&2; exit 2; }
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./scripts/prepare.sh
source ./scripts/tp4.sh
source ./scripts/banner.sh
python3 -B scripts/check-tfq3-runtime.py
read_nvidia_ring
validate_config
set_image
CTX=$CONTEXT
step() { printf '\n[%s/6] %s\n' "$1" "$2"; }
bits() { case "$1" in bf16) echo 16 ;; q8) echo 8 ;; q6) echo 6 ;; q4) echo 4 ;; esac; }
API_HOST="$HOST"
[[ "$HOST" != 0.0.0.0 && "$HOST" != :: ]] || API_HOST=127.0.0.1
[[ "$API_HOST" != *:* ]] || API_HOST="[$API_HOST]"
URL="http://$API_HOST:$PORT"

case "$CHAT_TEMPLATE" in
  auto) TEMPLATE_FILE=; [[ "$VISION" != 1 ]] || TEMPLATE_FILE="$PWD/templates/glm-5.3-flash-vision.jinja" ;;
  none) TEMPLATE_FILE= ;;
  /*) TEMPLATE_FILE=$CHAT_TEMPLATE ;;
  *) fail E_CONFIG 'CHAT_TEMPLATE must be auto, none or an absolute file path.' ;;
esac
[[ -z "$TEMPLATE_FILE" || -f "$TEMPLATE_FILE" ]] || fail E_CONFIG "Chat template not found: $TEMPLATE_FILE"
# EFFORT_LINE=thinking: the served template uses the chosen base (the checkpoint's own with VISION=0) with its effort line
# set from reasoning_effort, which the engine passes with thinking on only (null with thinking off: prompt.zig), so a
# thinking-off prompt no longer carries `<|system|>Reasoning Effort: Max`. Written to STATE_DIR every start; the base
# line must be the one the checkpoint ships, else the start stops rather than serve a template it did not understand.
effort_template() {
  [[ -f "$EFFORT_BASE" ]] || fail E_CONFIG "Chat template not found: $EFFORT_BASE (EFFORT_LINE=thinking rewrites its effort line)."
  [[ "$DRY_RUN" == 1 ]] || mkdir -p "$STATE_DIR"
  python3 - "$EFFORT_BASE" "$STATE_DIR/chat_template.jinja" "$DRY_RUN" <<'PY' || fail E_CONFIG "EFFORT_LINE=thinking: $EFFORT_BASE has no effort line this recipe knows; set EFFORT_LINE=always or CHAT_TEMPLATE to a file."
import sys
base = "{%- set effective_reasoning_effort = reasoning_effort if reasoning_effort is defined and reasoning_effort in ['low', 'high'] else 'max' -%}"
line = "{%- set effective_reasoning_effort = (reasoning_effort if reasoning_effort in ['low', 'high'] else 'max') if (reasoning_effort is defined and reasoning_effort is not none) else none -%}"
src = open(sys.argv[1], encoding="utf-8").read()
if src.count(base) != 1:
    sys.exit(1)
if sys.argv[3] != "1":  # DRY_RUN=1 checks the base and writes nothing
    open(sys.argv[2], "w", encoding="utf-8").write(src.replace(base, line))
PY
}
if [[ "$CHAT_TEMPLATE" == auto && "$EFFORT_LINE" == thinking ]]; then
  EFFORT_BASE=${TEMPLATE_FILE:-$MODEL_DIR/chat_template.jinja}
  TEMPLATE_FILE="$STATE_DIR/chat_template.jinja"
fi
build_serve_args() {
  local -a extra=()
  SERVE_ARGS=(--name "$SERVED_NAME" --host "$HOST" --port "$PORT" --context "$1" --parallel "$PARALLEL"
    --max-tokens "$MAX_TOKENS" --kv-cache "$KV" --no-update-check)
  if [[ "$THINKING" == 1 ]]; then SERVE_ARGS+=(--thinking); else SERVE_ARGS+=(--no-thinking); fi
  [[ -z "$REASONING_EFFORT" ]] || SERVE_ARGS+=(--reasoning-effort "$REASONING_EFFORT")
  [[ "$VISION" != 1 ]] || SERVE_ARGS+=(--vision --vision-max-images "$VISION_MAX_IMAGES")
  [[ -z "$TEMPLATE_FILE" ]] || SERVE_ARGS+=(--chat-template /templates/chat_template.jinja)
  case "$DRAFTER" in
    dflash2) SERVE_ARGS+=(--drafter "$CONTAINER_DFLASH2_DIR" --drafter-bits "$DRAFTER_BITS") ;;
    none) SERVE_ARGS+=(--no-drafts) ;;
  esac
  if [[ "$DRAFTER" != none ]]; then
    [[ -z "$MTP_DRAFTS" ]] || SERVE_ARGS+=(--mtp-drafts "$MTP_DRAFTS")
    [[ -z "$MTP_CONFIDENCE" ]] || SERVE_ARGS+=(--mtp-confidence "$MTP_CONFIDENCE")
  fi
  [[ -z "$PROMPT_CACHE_GIB" ]] || SERVE_ARGS+=(--prompt-cache-gib "$PROMPT_CACHE_GIB")
  # Rank zero holds optional on-disk conversation snapshots.
  [[ "$LEARN_GIB" == 0 ]] || SERVE_ARGS+=(--learn-conversations --learn-dir /state/learn --learn-gib "$LEARN_GIB"
    --learn-min-free-gib "$LEARN_MIN_FREE_GIB")
  read -r -a extra <<< "$SERVE_EXTRA_ARGS"
  if [[ -n "$SERVE_EXTRA_ARGS" ]]; then SERVE_ARGS+=("${extra[@]}"); fi
}

declare -a PASS_ENV=()
MANAGED_ENV=' HOME HF_HUB_OFFLINE CUDA_DEVICE_ORDER CUDA_VISIBLE_DEVICES TENSORFOLD_NO_UPDATE_CHECK TENSORFOLD_NO_LIVE
 TENSORFOLD_MEMORY_RESERVE_GIB TF_GLM_DENSE_BITS TF_GLM_HEAD_BITS TF_GLM_CLEAR_THINKING TF_GLM_RANK TF_GLM_WORLD TF_CUDA_DEVICE
 TF_KV_PAGES TF_GLM_CE_EXCHANGE TF_GLM_ABSORB_MMA TF_GLM_W8A8 TF_GLM_HOST_CACHE_GIB TENSORFOLD_PREFILL_SHARE TENSORFOLD_PREFILL_BUDGET TF_PROMPT_CACHE_FIRST
 TF_GLM_KV_SHARD TF_GLM_L2PF TF_EXTRA_EOS TF_THINK_OFF_SPLIT TF_ROCE TF_ROCE_RING TF_ROCE_MAX_KB TF_ROCE_HCA TF_BIN TF_REPO TF_REF TF_GLM_PREFILL_REDUCE
 NCCL_COMM_ID NCCL_SOCKET_IFNAME NCCL_IB_HCA NCCL_IB_GID_INDEX NCCL_MIN_NCHANNELS NCCL_MAX_NCHANNELS NCCL_ALGO NCCL_GRAPH_FILE
 NCCL_CROSS_NIC NCCL_IB_SUBNET_AWARE_ROUTING NCCL_P2P_DISABLE NCCL_SHM_DISABLE NCCL_IB_MERGE_NICS NCCL_IB_SUBNET_PREFIX_LEN
 NCCL_RUNTIME_CONNECT NCCL_CUMEM_ENABLE NCCL_CUMEM_HOST_ENABLE '
MANAGED_ENV+=' NCCL_NET NCCL_NET_PLUGIN NCCL_IB_DISABLE NCCL_IB_ADDR_FAMILY NCCL_IB_ROCE_VERSION_NUM '
build_env_args() {
  local key
  ENV_ARGS=(-e HOME=/state/home -e HF_HUB_OFFLINE=1 -e TENSORFOLD_NO_UPDATE_CHECK=1 -e TENSORFOLD_NO_LIVE=1
    -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e "TENSORFOLD_MEMORY_RESERVE_GIB=$MEMORY_RESERVE_GIB"
    -e "TF_GLM_DENSE_BITS=$(bits "$DENSE")" -e "TF_GLM_HEAD_BITS=$(bits "$HEAD")" -e "TF_GLM_CLEAR_THINKING=$CLEAR_THINKING"
    -e "TF_KV_PAGES=$KV_PAGES" -e "TF_GLM_CE_EXCHANGE=$CE_EXCHANGE" -e "TF_GLM_ABSORB_MMA=$ABSORB_MMA" -e "TF_GLM_W8A8=$W8A8"
    -e "TF_CUDA_DEVICE=0" -e "TF_GLM_WORLD=$TP" -e "NCCL_COMM_ID=$MASTER_ADDR:$NCCL_PORT"
    -e "TF_GLM_PREFILL_REDUCE=$PREFILL_REDUCE" -e "TF_ROCE=$([[ "$ROCE_RING" == on ]] && echo 1 || echo 0)" -e "TF_ROCE_MAX_KB=$ROCE_MAX_KB"
    -e "TF_BIN=$TF_BIN" -e "TENSORFOLD_PREFILL_SHARE=$PREFILL_SHARE")
  [[ -z "$HOST_CACHE_GIB" ]] || ENV_ARGS+=(-e "TF_GLM_HOST_CACHE_GIB=$HOST_CACHE_GIB")
  [[ -z "$PREFILL_BUDGET" ]] || ENV_ARGS+=(-e "TENSORFOLD_PREFILL_BUDGET=$PREFILL_BUDGET")
  [[ "$CACHE_FIRST" != 1 ]] || ENV_ARGS+=(-e "TF_PROMPT_CACHE_FIRST=1")
  [[ "$L2PF" != 1 ]] || ENV_ARGS+=(-e "TF_GLM_L2PF=1")
  [[ "$EXTRA_EOS" == none ]] || ENV_ARGS+=(-e "TF_EXTRA_EOS=$EXTRA_EOS")
  [[ "$THINK_OFF_SPLIT" == 0 ]] || ENV_ARGS+=(-e "TF_THINK_OFF_SPLIT=$THINK_OFF_SPLIT")
  PASS_ENV=()
  while IFS= read -r key; do
    [[ "$MANAGED_ENV" != *" $key "* ]] || continue
    case "$key" in TF_*|TENSORFOLD_*|NCCL_*) ENV_ARGS+=(-e "$key"); PASS_ENV+=("$key") ;; esac
  done < <(compgen -e | LC_ALL=C sort)
}
# Worker i's copy of the exported variables, as a root-readable-only env file there; sets WENV_FILE (or empty).
write_worker_env() {
  local i=$1 key
  WENV_FILE=''
  (( ${#PASS_ENV[@]} )) || return 0
  WENV_FILE="${WORKER_STATE[i]}/rank.env"
  for key in "${PASS_ENV[@]}"; do
    [[ "${!key}" != *$'\n'* && "${!key}" != *$'\r'* ]] || fail E_CONFIG "Docker environment values must fit on one line: $key."
  done
  { for key in "${PASS_ENV[@]}"; do printf '%s=%s\n' "$key" "${!key}"; done; } \
    | wssh_n "$i" sh -c "umask 077; cat > $(printf '%q' "$WENV_FILE")" \
    || fail E_START "Could not place the environment file on $(whost "$i")."
}

RUN_ARGS=(--gpus all --ipc=host --network host --shm-size 16g --cap-add IPC_LOCK
          --ulimit memlock=-1 --ulimit stack=67108864)
[[ ! -e /dev/infiniband ]] || RUN_ARGS+=(--device /dev/infiniband)
# The primary checkpoint uses the read-only /hf-cache mount below.

show_ranks() {
  local r
  for (( r = 3; r >= 0; r-- )); do
    if (( r == 0 )); then printf '  rank 0 here (%s), HTTP server and vision tower:\n    ' "$(hostname)"
    else printf '  rank %s on %s (follows rank 0'"'"'s steps, binds no port):\n    ' "$r" "$(whost "$r")"; fi
    shq env "TF_GLM_RANK=$r" "TF_GLM_WORLD=$TP" TF_CUDA_DEVICE=0 "NCCL_COMM_ID=$MASTER_ADDR:$NCCL_PORT" "TF_GLM_PREFILL_REDUCE=$PREFILL_REDUCE" \
      "$TF_BIN" serve "$CONTAINER_MODEL_DIR" "${SERVE_ARGS[@]}"
    printf '\n'
  done
}

api_curl() {
  if [[ -n "${TENSORFOLD_API_KEY:-}" ]]; then
    curl --header @<(printf 'Authorization: Bearer %s\n' "${TENSORFOLD_API_KEY%%,*}") "$@"
  else
    curl "$@"
  fi
}

# --- launch: ranks 3, 2, 1 on the workers (each retries its line to rank 0 for up to 300 s), then rank 0 here ----------
launch() {
  local ctx=$1 i a
  local -a user_args=() mounts=() cmd=() wcmd=() worker_env=()
  build_serve_args "$ctx"
  build_env_args
  RUN_LOG_DIR="$LOG_DIR/run-tp4-$(date -u +%Y%m%dT%H%M%SZ)-$$"
  log "Ranks:"
  show_ranks
  mkdir -p "$RUN_LOG_DIR" "$CACHE_DIR/home"
  [[ "$LEARN_GIB" == 0 ]] || mkdir -p "$CACHE_DIR/learn"
  ln -sfn -- "$RUN_LOG_DIR" "$LOG_DIR/current"
  for i in 3 2 1; do
    wssh_n "$i" mkdir -p "${WORKER_CACHE[i]}/home" "${WORKER_STATE[i]}" \
      || fail E_START "Could not create ${WORKER_CACHE[i]} on $(whost "$i")."
    tp4_rank_env "$i"
    tp4_worker_mounts "$i"
    write_worker_env "$i"
    worker_env=()
    for a in "${ENV_ARGS[@]}"; do
      [[ "$a" != -e && "$a" == *=* ]] && worker_env+=(-e "$a")
    done
    [[ -z "$WENV_FILE" ]] || worker_env+=(--env-file "$WENV_FILE")
    user_args=(); [[ -z "$CONTAINER_USER" ]] || user_args=(--user "$(tp4_container_user "$i")")
    wcmd=(docker run -d --name "$CONTAINER_NAME" --label tf.recipe=glm53-aakaash-tfq3-public --label "tf.patches=$PATCHES_HASH"
      --init --restart=no "${RUN_ARGS[@]}" "${user_args[@]}" "${worker_env[@]}" "${RANK_ENV[@]}" "${WMOUNTS[@]}"
      --entrypoint "$TF_BIN" "$IMAGE" serve "$CONTAINER_MODEL_DIR" "${SERVE_ARGS[@]}")
    if ! wssh_n "$i" "${wcmd[@]}" >/dev/null; then
      [[ -z "$WENV_FILE" ]] || wssh_n "$i" rm -f -- "$WENV_FILE" || true
      fail E_START "Docker could not launch rank $i."
    fi
    [[ -z "$WENV_FILE" ]] || wssh_n "$i" rm -f -- "$WENV_FILE" || fail E_START "Could not remove the temporary rank $i environment."
    log "Started rank $i on $(whost "$i")."
  done
  tp4_rank_env 0
  user_args=(); [[ -z "$CONTAINER_USER" ]] || user_args=(--user "$CONTAINER_USER")
  mounts=(-v "$HF_HUB_CACHE:/hf-cache:ro")
  [[ -z "$TEMPLATE_FILE" ]] || mounts+=(-v "$TEMPLATE_FILE:/templates/chat_template.jinja:ro")
  mounts+=(-v "$CACHE_DIR:/state")
  cmd=(docker run -d --name "$CONTAINER_NAME" --label tf.recipe=glm53-aakaash-tfq3-public --label "tf.patches=$PATCHES_HASH"
    --init --restart=no "${RUN_ARGS[@]}" "${user_args[@]}" "${ENV_ARGS[@]}" "${RANK_ENV[@]}" "${mounts[@]}"
    --entrypoint "$TF_BIN" "$IMAGE" serve "$CONTAINER_MODEL_DIR" "${SERVE_ARGS[@]}")
  "${cmd[@]}" >/dev/null || { fail E_START 'Docker could not launch rank 0. Check its error and rerun.'; }
  log "Started rank 0 here (logs: $RUN_LOG_DIR)."
}


stop_follower() { kill "${log_follower:-}" 2>/dev/null || true; wait "${log_follower:-}" 2>/dev/null || true; log_follower=; }
# 0 once /health answers (rank 0 listens only after every rank loaded and agreed); 1 when a container stopped.
wait_ready() {
  local started=$SECONDS heartbeat=$SECONDS i
  docker logs --follow --tail 5 "$CONTAINER_NAME" 8>&- &
  log_follower=$!
  
  until curl --fail --silent --max-time 5 "$URL/health" >/dev/null 2>&1; do
    if [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null || true)" != true ]]; then
      stop_follower; return 1
    fi
    if (( (SECONDS - started) % 30 < 5 )); then
      for i in $(worker_ids); do
        if ! wssh_n "$i" docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null | grep -qx true; then
          stop_follower
          warn W_RANK "Rank $i on $(whost "$i") is no longer running."
          return 1
        fi
      done
    fi
    if (( SECONDS - started >= WAIT_TIMEOUT )); then
      stop_follower
      tp4_collect_logs
      warn W_API "API readiness timed out after $WAIT_TIMEOUT seconds."
      return 1
    fi
    if (( SECONDS - heartbeat >= 30 )); then
      log "Waiting for the API ($((SECONDS - started)) s). Each rank verifies its cached checkpoint, loads the weights and prepares CUDA graphs."
      heartbeat=$SECONDS
    fi
    sleep 5
  done
  stop_follower
}
show_failure() {
  local f
  tp4_collect_logs
  for f in "$RUN_LOG_DIR"/rank*.log; do
    [[ -f "$f" ]] || continue
    printf '\n--- %s (last 15 lines) ---\n' "$f" >&2
    tail -n 15 -- "$f" >&2
  done
}

live_message() {
  brand_style
  printf '%s%s is now LIVE! on port %s (four Sparks, TP=4)%s\n%sEndpoint: %s/v1%s\n' \
    "$AE_SILVER" "$SERVED_NAME" "$PORT" "$AE_RESET" "$AE_WHITE" "$URL" "$AE_RESET"
}

SMOKE_JSON=$(python3 - "$SERVED_NAME" <<'PY'
import json, sys
print(json.dumps({"model": sys.argv[1], "messages": [{"role": "user", "content": "Reply with exactly: ready"}],
                  "temperature": 0, "max_tokens": 32, "chat_template_kwargs": {"enable_thinking": False}}))
PY
)

# Rank 0's startup line: the pool's pages, the prompt cache and any stream the plan could not keep.
startup_report() {
  local f="$RUN_LOG_DIR/rank0.log" line
  [[ -f "$f" ]] || return 0
  line=$(grep -h -m1 -E 'taking [0-9]+ pages of 512 rows' "$f" 2>/dev/null || true)
  [[ -z "$line" ]] || log "Startup: ${line#*] }"
  line=$(grep -h -m1 -i -E 'prompt cache' "$f" 2>/dev/null || true)
  [[ -z "$line" ]] || log "Startup: ${line#*] }"
  if grep -q -i 'cannot keep one state' "$f" 2>/dev/null; then
    warn W_CACHE 'Rank 0 says it cannot keep one prompt state: the prompt cache is empty at this reserve. Check the configured cache budget and available memory.'
  fi
}

finish_start() {
  tp4_collect_logs
  api_curl --fail --silent --show-error --max-time 10 "$URL/v1/models" > "$RUN_LOG_DIR/models.json" \
    || fail E_API "GET /v1/models failed (an API key mismatch?). Inspect $LOG_DIR/current/rank0.log."
  python3 -c 'import json,sys; ids=[m.get("id") for m in json.load(open(sys.argv[1])).get("data", [])]; sys.exit(0 if sys.argv[2] in ids else 1)' \
    "$RUN_LOG_DIR/models.json" "$SERVED_NAME" || fail E_API "/v1/models does not list $SERVED_NAME (see $RUN_LOG_DIR/models.json)."
  api_curl --fail --silent --show-error --max-time "$SMOKE_TIMEOUT" "$URL/v1/chat/completions" \
    -H 'Content-Type: application/json' -d "$SMOKE_JSON" > "$RUN_LOG_DIR/smoke.json" \
    || fail E_SMOKE "The smoke request failed. Inspect $LOG_DIR/current/rank0.log and retry."
  python3 - "$RUN_LOG_DIR/smoke.json" <<'PY' || fail E_SMOKE "The smoke test returned no answer, or one character repeated. Inspect $LOG_DIR/current/smoke.json and rank0.log."
import json, sys
reply = json.load(open(sys.argv[1], encoding="utf-8"))
if reply.get("error") is not None: sys.exit("an error reply")
message = reply["choices"][0]["message"]
content = message.get("content")
if message.get("role") != "assistant" or not isinstance(content, str) or not content.strip(): sys.exit("no answer from the assistant")
text = content.strip()
if len(text) >= 8 and len(set(text)) <= 2: sys.exit("one character repeated")
print("Smoke test passed: " + text[:120])
PY
  printf '\n'
  grep -h -m1 -E 'CUDA sm_[0-9]+ device' "$RUN_LOG_DIR/rank0.log" 2>/dev/null || true
  grep -h -m1 -E '^.*serving .* at http' "$RUN_LOG_DIR/rank0.log" 2>/dev/null || true
  startup_report
  printf 'Health: %s/health\nLogs: %s/current/rank*.log\n' "$URL" "$LOG_DIR"
  live_message
}


banner
printf '%s streams | %s-token context | %s reasoning | %s dense | %s head | %s KV\n' \
  "$PARALLEL" "$CTX" "$REASONING_EFFORT" "$DENSE" "$HEAD" "$KV"
printf 'Drafter %s | vision %s | reserve %s GiB | port %s | prefill exchange %s\n' \
  "$DRAFTER" "$VISION" "$MEMORY_RESERVE_GIB" "$PORT" "$PREFILL_REDUCE"

if [[ "$DRY_RUN" == 1 ]]; then
  log "Image: $IMAGE (reuse if present, otherwise build here and distribute to the workers)."
  log "Mount each rank's Hugging Face hub at /hf-cache read-only."
  build_serve_args "$CTX"
  show_ranks
  exit 0
fi

step 1 'Check the four Sparks, cache placement and service ownership'
[[ "$(uname -s)" == Linux && "$(uname -m)" == aarch64 ]] || fail E_PLATFORM 'This recipe requires Linux aarch64 (DGX Spark, GB10).'
for cmd in docker curl python3 flock gzip tar sha256sum nvidia-smi ssh ip awk getent; do
  command -v "$cmd" >/dev/null || fail E_DEPENDENCY "Missing command: $cmd. See README requirements."
done
docker info >/dev/null 2>&1 || fail E_DOCKER 'Cannot talk to Docker. Start the daemon and check socket permissions.'
if (( EUID != 0 )) && ! id -nG | tr ' ' '\n' | grep -qx docker; then
  fail E_DOCKER_GROUP 'Your login is not in the docker group. Add it and start a new login session.'
fi
nvidia_docker_ready || fail E_NVIDIA_RUNTIME 'Docker cannot give a container the GPU: install NVIDIA Container Toolkit.'
log '[I_PLATFORM] Linux aarch64, Docker access and GPU passthrough are ready here.'
tp4_probe_workers
mkdir -p "$STATE_DIR"
exec 8>"$STATE_DIR/start.lock"
flock -n 8 || fail E_LOCK 'Another start, stop or preparation is in progress.'

public_ranks
if [[ "$MODE" == start && "${PUBLIC_RUNNING[*]}" == 'true true true true' ]]; then
  RUN_LOG_DIR=$(readlink -f "$LOG_DIR/current") || fail E_LOG 'Cannot find the active rank logs.'
  [[ -d "$RUN_LOG_DIR" ]] || fail E_LOG 'Cannot find the active rank logs.'
  wait_ready || fail E_START 'The existing ranks did not become ready. Inspect their logs or run ./start.sh restart.'
  finish_start
  exit 0
fi
check_nvidia_ring
check_cached_weights "$MODEL_DIR" "$DFLASH2_DIR" "$DRAFTER" || fail E_WEIGHTS 'Complete the pinned Hugging Face snapshots on the head Spark.'
tp4_prepare_worker_weights
if [[ -n "${PUBLIC_IDS[0]}${PUBLIC_IDS[1]}${PUBLIC_IDS[2]}${PUBLIC_IDS[3]}" ]]; then
  if [[ "$MODE" != restart ]]; then
    fail E_START 'A partial recipe deployment exists. Inspect its logs, then use ./start.sh restart.'
  fi
  GLM_STOP_LOCK_HELD=1 "$REPO_ROOT/stop.sh"
fi
names=$(nvidia-smi -L 2>/dev/null) || fail E_GPU 'Cannot list GPUs. Check the driver.'
grep -q 'GB10' <<< "$names" || warn W_GPU "This Spark's GPU is not a GB10: $(head -1 <<< "$names")."
log "[I_GPU] rank 0: $(sed -n '1s/ (UUID.*//p' <<< "$names")."
tp4_worker_gpu
read -r mine parked <<< "$(mem_avail_gb)"
total=$(mem_total_gb)
if [[ -n "$mine" ]]; then
  log "[I_RAM] rank 0: $mine GiB available of $total GiB${parked:+ (${parked} GiB of it parked on the per-CPU page lists)}."
  at_least "$mine" "$MIN_AVAIL_GIB" || fail E_MEMORY "This Spark has $mine GiB available; MIN_AVAIL_GIB=$MIN_AVAIL_GIB is required. Stop whatever else holds its memory and try again."
else warn W_RAM 'Cannot read MemAvailable on this Spark.'; fi
tp4_worker_memory
if ! image_ready; then
  docker_root=$(docker info --format '{{.DockerRootDir}}') || fail E_DISK 'Cannot locate Docker storage.'
  free=$(df -Pk -- "$docker_root" | awk 'END {printf "%d\n", $4 / 1048576}')
  (( free >= IMAGE_FREE_GIB )) || fail E_DISK "Need $IMAGE_FREE_GIB GiB free under $docker_root for the image build; only $free GiB available."
fi
log '[I_DISK] Enough disk space on this Spark for what is still missing.'
tp4_worker_disk
python3 - "$HOST" "$PORT" "$NCCL_PORT" <<'PY' || fail E_PORT "Port $PORT or $NCCL_PORT-$((NCCL_PORT + 1)) is already in use. Inspect the existing service before starting GLM."
import socket, sys
host, port, nccl = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
for h, p in ((host, port), ("0.0.0.0", nccl), ("0.0.0.0", nccl + 1)):
    family = socket.AF_INET6 if ":" in h else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((h, p))
PY
log "[I_PORT] Port $PORT and $NCCL_PORT-$((NCCL_PORT + 1)) are free."


step 2 "Build or reuse the pinned TensorFold image ($PATCH_COUNT patches)"
prepare_image
step 3 'Make the same runtime image available on each worker'
tp4_ship_image
step 4 'Prepare the reasoning template and rank settings'
if [[ "$CHAT_TEMPLATE" == auto && "$EFFORT_LINE" == thinking ]]; then effort_template; fi

# Clean only the owned ranks started by this launch on a failure or interruption.
cleanup_failed_launch() {
  local status=$?
  trap - EXIT INT TERM
  if [[ -n "${log_follower:-}" ]]; then stop_follower; fi
  if (( status != 0 )); then
    show_failure || true
    GLM_STOP_LOCK_HELD=1 "$REPO_ROOT/stop.sh" || warn W_STOP 'Could not finish cleanup. Run ./stop.sh after restoring connectivity.'
  fi
  exit "$status"
}
trap cleanup_failed_launch EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
step 5 'Launch the three workers and the head rank'
launch "$CTX"
step 6 'Wait for readiness and check a greedy completion'
wait_ready || fail E_START "A rank failed to start at the requested $CTX-token context."
finish_start
tp4_start_memguard
trap - EXIT INT TERM
