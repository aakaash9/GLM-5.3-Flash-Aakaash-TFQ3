# TP4 SSH, image distribution, shared-cache mounts and memory monitoring.
# Adapted from Mia's AI Lab's multi-Spark TensorFold launcher for NVIDIA's manual four-node ring.
[[ "${_GLM_TP4_LOADED:-0}" == 1 ]] && return 0
_GLM_TP4_LOADED=1

# --- the three workers -------------------------------------------------------------------------------------------------
worker_ids() { echo 1 2 3; }
wvar() { if (( $2 == 1 )); then printf '%s' "$1"; else printf '%s%s' "$1" "$2"; fi; }   # WORKER, WORKER2, WORKER3
wtarget() { local v; v=$(wvar WORKER "$1"); printf '%s' "${!v}"; }
whost() { local t; t=$(wtarget "$1"); printf '%s' "${t#*@}"; }
# wssh_n <rank> <words...>: a command on worker <rank>'s host, the words quoted for its shell.
wssh_n() {
  local rank=$1
  shift
  # shellcheck disable=SC2086
  ssh $SSH_OPTS -- "$(wtarget "$rank")" "$(shq "$@")"
}
# shellcheck disable=SC2086
wsh_n() { ssh $SSH_OPTS -- "$(wtarget "$1")" bash -s <<< "$2"; }
wfn_n() {
  local i=$1
  shift
  local -a names=()
  while (( $# )) && [[ "$1" != -- ]]; do names+=("$1"); shift; done
  shift || true
  wsh_n "$i" "$(declare -f "${names[@]}"); $*"
}

# Filled by tp4_probe_workers: each worker's home (its cache and state live under it: the workers may be other logins
# than this Spark's), uid:gid and host name.
declare -a WORKER_HOME=() WORKER_UG=() WORKER_NAME=() WORKER_CACHE=() WORKER_STATE=()
TP4_WORKER_CACHE_REL='.cache/glm53-flash-tfq3-public/zig-home'
declare -a WORKER_HUB=()
tp4_nvidia_ready() {
  local runtimes
  runtimes=$(wssh_n "$1" docker info --format '{{json .Runtimes}}' 2>/dev/null || true)
  [[ "$runtimes" != *'"nvidia"'* ]] || return 0
  wssh_n "$1" test -x /usr/bin/nvidia-container-runtime-hook >/dev/null 2>&1 && return 0
  wssh_n "$1" test -x /usr/bin/nvidia-ctk >/dev/null 2>&1 && return 0
  return 1
}
tp4_probe_workers() {
  local rank out home hub folder line
  local -a fields
  for rank in $(worker_ids); do
    out=$(wssh_n "$rank" sh -c 'printf "%s\n" "$(uname -m)" "$(id -u):$(id -g)" "$HOME" "$(hostname)" "${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"') \
      || fail E_WORKER "Cannot reach $(wtarget "$rank"). Check key-based SSH and RING_SSH_USER."
    fields=()
    while IFS= read -r line; do fields+=("$line"); done <<< "$out"
    [[ ${#fields[@]} == 5 && "${fields[0]}" == aarch64 && "${fields[1]}" =~ ^[0-9]+:[0-9]+$ && -n "${fields[3]}" ]] \
      || fail E_WORKER "Expected an aarch64 Spark and its login information from $(whost "$rank")."
    home=${fields[2]}
    hub=${RING_WORKER_HF_HUB_CACHE:-${fields[4]}}
    for folder in "$home" "$hub"; do
      [[ "$folder" == /* && "$folder" != / && "$folder" != *:* && "$folder" != *,* && "$folder" != *[[:cntrl:]]* ]] \
        || fail E_WORKER "Invalid absolute home or shared Hugging Face cache path on $(whost "$rank")."
    done
    wssh_n "$rank" docker info >/dev/null 2>&1 || fail E_WORKER "The SSH login cannot access Docker on $(whost "$rank")."
    tp4_nvidia_ready "$rank" || fail E_WORKER "The NVIDIA Container Toolkit is required on $(whost "$rank")."
    WORKER_HOME[rank]=$home
    WORKER_UG[rank]=${fields[1]}
    WORKER_NAME[rank]=${fields[3]}
    WORKER_HUB[rank]=$hub
    WORKER_CACHE[rank]="$home/$TP4_WORKER_CACHE_REL"
    WORKER_STATE[rank]="${WORKER_CACHE[rank]}/state"
    log "[I_WORKER] rank $rank: ${WORKER_NAME[rank]} ($(whost "$rank")), aarch64, Docker with the NVIDIA runtime."
  done
}
# The user the ranks run as on worker i: the worker's own login when CONTAINER_USER is this Spark's login (the default),
# else CONTAINER_USER as given (root, or a fixed UID:GID).
tp4_container_user() {
  if [[ "$CONTAINER_USER" == "$(id -u):$(id -g)" ]]; then printf '%s' "${WORKER_UG[$1]}"; else printf '%s' "$CONTAINER_USER"; fi
}
tp4_worker_gpu() {
  local i names
  for i in $(worker_ids); do
    names=$(wssh_n "$i" nvidia-smi -L 2>/dev/null) || fail E_GPU "Cannot list GPUs on $(whost "$i"). Check its driver."
    grep -q 'GB10' <<< "$names" || warn W_GPU "$(whost "$i")'s GPU is not a GB10: $(head -1 <<< "$names")."
    log "[I_GPU] rank $i: $(sed -n '1s/ (UUID.*//p' <<< "$names") on $(whost "$i")."
  done
}
tp4_worker_avail_gib() { wfn_n "$1" mem_counting mem_avail_gb -- 'mem_avail_gb' 2>/dev/null | awk '{print $1}'; }
tp4_worker_memory() {
  local i theirs
  for i in $(worker_ids); do
    theirs=$(tp4_worker_avail_gib "$i")
    if [[ -z "$theirs" ]]; then warn W_RAM "Cannot read $(whost "$i")'s available memory; the start goes on."; continue; fi
    log "[I_RAM] rank $i: $theirs GiB available on $(whost "$i")."
    at_least "$theirs" "$MIN_AVAIL_GIB" \
      || fail E_MEMORY "$(whost "$i") has $theirs GiB available; MIN_AVAIL_GIB=$MIN_AVAIL_GIB is required. Stop whatever else holds its memory and try again."
  done
}
tp4_worker_disk() {
  local i root free
  for i in $(worker_ids); do
    if wssh_n "$i" docker image inspect "$IMAGE" >/dev/null 2>&1; then continue; fi
    root=$(wssh_n "$i" docker info --format '{{.DockerRootDir}}' 2>/dev/null || echo /var/lib/docker)
    free=$(wssh_n "$i" df -Pk -- "$root" 2>/dev/null | awk 'END {printf "%d\n", $4 / 1048576}')
    [[ "$free" =~ ^[0-9]+$ ]] || { warn W_DISK "Cannot read $(whost "$i")'s free disk space; the start goes on."; continue; }
    (( free >= IMAGE_FREE_GIB )) || fail E_DISK "$(whost "$i") needs about $IMAGE_FREE_GIB GiB free for the image; it has $free GiB on $root."
    log "[I_DISK] $(whost "$i") has $free GiB free for the image."
  done
}

# --- the image on every Spark --------------------------------------------------------------------------------------------
tp4_image_ident() { local s; s=$(wssh_n "$1" docker image inspect -f "$IMAGE_IDENT" "$2" 2>/dev/null) && sha256sum <<<"$s" | cut -c1-64 || echo missing; }
# Every worker runs the very image this Spark holds; a missing or different copy is streamed there (docker save | ssh
# docker load), over the management connection.
tp4_ship_image() {
  local i here there
  if [[ "$DRY_RUN" == 1 ]]; then
    log 'Compare the image on every Spark by content; where a worker'"'"'s copy differs or is missing:'
    for i in $(worker_ids); do plan docker save "$IMAGE" '|' ssh "$(wtarget "$i")" docker load; done
    return 0
  fi
  here=$(image_ident "$IMAGE")
  [[ "$here" != missing ]] || fail E_IMAGE "The image $IMAGE is missing on the head. Check the build output and rerun ./start.sh."
  for i in $(worker_ids); do
    there=$(tp4_image_ident "$i" "$IMAGE")
    if [[ "$here" == "$there" ]]; then log "[I_IMAGE] $(whost "$i") already runs this image ($IMAGE, ${here:0:12})."; continue; fi
    log "Sending $IMAGE to $(whost "$i") (its copy is ${there:0:12}); this takes a few minutes."
    # shellcheck disable=SC2086
    docker save "$IMAGE" | ssh $SSH_OPTS -o Compression=no -- "$(wtarget "$i")" docker load >/dev/null \
      || fail E_IMAGE "Could not load $IMAGE on $(whost "$i"). Check its disk space and Docker access."
    there=$(tp4_image_ident "$i" "$IMAGE")
    [[ "$here" == "$there" ]] || fail E_IMAGE "$(whost "$i") still reports another image for $IMAGE (${there:0:12} against ${here:0:12})."
    log "[I_IMAGE] $(whost "$i") now runs this image ($IMAGE, ${here:0:12})."
  done
}


declare -a NODE_DEV=() NODE_HCAS=() NODE_GID=()

# Text only. The external vLLM-Docker .env is generated by NVIDIA's documented manual setup.
# Each rank row contains validated management and interface names and its two IPv4 addresses per neighbour.
declare -a NODE_MGMT=() NODE_PREV_RAILS=() NODE_NEXT_RAILS=()
read_nvidia_ring() {
  local plan rank addr nic hcas prev next key
  [[ "$RING_SSH_USER" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*$ ]] || fail E_CONFIG 'RING_SSH_USER must be a login name.'
  plan=$(python3 -B "$REPO_ROOT/scripts/nvidia-ring.py" profile "$NVIDIA_RING_ENV") \
    || fail E_FABRIC "Could not read the four-Spark NVIDIA ring profile at $NVIDIA_RING_ENV."
  while read -r rank addr nic hcas prev next; do
    NODE_MGMT[rank]=$addr; NODE_DEV[rank]=$nic; NODE_HCAS[rank]=$hcas
    NODE_PREV_RAILS[rank]=$prev; NODE_NEXT_RAILS[rank]=$next
    if (( rank == 0 )); then
      MASTER_ADDR=$addr
      SOCKET_IFNAME=$nic
    else
      key=$(wvar WORKER "$rank")
      printf -v "$key" '%s@%s' "$RING_SSH_USER" "$addr"
    fi
  done <<< "$plan"
}

check_nvidia_ring() {
  local rank result gid prev next
  local helper="$REPO_ROOT/scripts/nvidia-ring.py"
  for rank in 0 1 2 3; do
    local -a args=(node "${NODE_MGMT[rank]}" "$MASTER_ADDR" "${NODE_DEV[rank]}" "${NODE_HCAS[rank]}"
                   "${NODE_PREV_RAILS[rank]}" "${NODE_NEXT_RAILS[rank]}")
    if (( rank == 0 )); then
      result=$(python3 -B "$helper" "${args[@]}") || fail E_FABRIC "The head's NVIDIA ring links differ from its profile."
    else
      result=$(wssh_n "$rank" python3 -B - "${args[@]}" < "$helper") || fail E_FABRIC "Rank $rank's NVIDIA ring preflight failed."
    fi
    read -r gid prev next <<< "$result"
    [[ "$gid" =~ ^([0-9]+|-)$ && "$prev" =~ ^[[:alnum:]_.-]+,[[:alnum:]_.-]+$ && "$next" =~ ^[[:alnum:]_.-]+,[[:alnum:]_.-]+$ ]] \
      || fail E_FABRIC "Unexpected response from rank $rank during NVIDIA ring preflight."
    NODE_GID[rank]=${gid#-}
    log "[I_FABRIC] Rank $rank: IPv4 RoCEv2 GID ${NODE_GID[rank]:-per device}, previous $prev, next $next; management ${NODE_DEV[rank]}, MTU 1500."
  done
}

# Followers leave NCCL_SOCKET_IFNAME unset so the pinned GLM backend keeps NCCL_COMM_ID.
# The head's management address selects the bootstrap route; data uses the four verified HCAs.
tp4_rank_env() {
  local r=$1
  RANK_ENV=(-e "TF_GLM_RANK=$r" -e "NCCL_IB_HCA=${NODE_HCAS[r]}")
  (( r != 0 )) || RANK_ENV+=(-e "NCCL_SOCKET_IFNAME=${NODE_DEV[r]}")
  [[ -z "${NODE_GID[r]}" ]] || RANK_ENV+=(-e "NCCL_IB_GID_INDEX=${NODE_GID[r]}")
  RANK_ENV+=(-e NCCL_ALGO=Ring -e NCCL_CROSS_NIC=1 -e NCCL_IB_SUBNET_AWARE_ROUTING=1
             -e NCCL_P2P_DISABLE=1 -e NCCL_SHM_DISABLE=1 -e NCCL_IB_MERGE_NICS=0
             -e NCCL_RUNTIME_CONNECT=1 -e NCCL_CUMEM_ENABLE=1 -e NCCL_CUMEM_HOST_ENABLE=0
             -e "NCCL_MIN_NCHANNELS=$NCCL_CHANNELS" -e "NCCL_MAX_NCHANNELS=$NCCL_CHANNELS"
             -e NCCL_IB_SUBNET_PREFIX_LEN=24 -e NCCL_NET=IB -e NCCL_NET_PLUGIN=none -e NCCL_IB_DISABLE=0
             -e NCCL_IB_ADDR_FAMILY=AF_INET -e NCCL_IB_ROCE_VERSION_NUM=2)
}

tp4_prepare_worker_weights() {
  local rank hub
  for rank in $(worker_ids); do
    hub=${WORKER_HUB[rank]}
    wfn_n "$rank" check_cached_weights -- "$(shq check_cached_weights "$hub/$MODEL_CACHE_SUFFIX" "$hub/$DRAFT_CACHE_SUFFIX" "$DRAFTER")" \
      || fail E_WEIGHTS "The pinned model or drafter is incomplete in the shared cache on $(whost "$rank")."
    log "[I_WEIGHTS] Rank $rank has the required snapshots."
  done
}

# A read-only hub mount keeps snapshot-to-blob links valid in the container at the same path on every rank.
tp4_worker_mounts() {
  local i=$1
  WMOUNTS=(-v "${WORKER_HUB[i]}:/hf-cache:ro")
  if [[ -n "$TEMPLATE_FILE" ]]; then
    [[ "$DRY_RUN" == 1 ]] || wssh_n "$i" tee "${WORKER_STATE[i]}/chat_template.jinja" < "$TEMPLATE_FILE" >/dev/null \
      || fail E_START "Could not place the chat template on $(whost "$i")."
    WMOUNTS+=(-v "${WORKER_STATE[i]}/chat_template.jinja:/templates/chat_template.jinja:ro")
  fi
  WMOUNTS+=(-v "${WORKER_CACHE[i]}:/state")
}

# --- logs and the memory guard over four Sparks ------------------------------------------------------------------------------
tp4_collect_logs() {
  local i
  [[ -n "${RUN_LOG_DIR:-}" && -d "$RUN_LOG_DIR" ]] || return 0
  docker logs "$CONTAINER_NAME" > "$RUN_LOG_DIR/rank0.log" 2>&1 || true
  for i in $(worker_ids); do wssh_n "$i" docker logs "$CONTAINER_NAME" > "$RUN_LOG_DIR/rank$i.log" 2>&1 || true; done
}
# Every Spark's weights, KV pool and everything else it runs share one pool, and a box driven into reclaim can stop
# answering long before the OOM killer picks a victim. The guard samples this Spark every tick and one worker a tick
# in turn (an ssh round trip each), and stops the server when any Spark stays under the floor.
tp4_start_memguard() {
  local guard_id
  [[ "$MEMGUARD" == 1 ]] || return 0
  if [[ "$DRY_RUN" == 1 ]]; then
    log "Memory guard: sample MemAvailable (plus parked pages) on every Spark (this one each ${MEMGUARD_INTERVAL_S} s, a worker"
    log "in turn) and run ./stop.sh when one stays under ${MEMGUARD_FLOOR_GIB} GiB for ${MEMGUARD_HOLD_S} s."
    return 0
  fi
  guard_id=$(docker inspect -f '{{.Id}}' "$CONTAINER_NAME") && [[ "$guard_id" =~ ^[a-f0-9]{64}$ ]] \
    || fail E_MEMGUARD 'Cannot identify the head container for memory monitoring.'
  ( exec 8>&- </dev/null >> "$RUN_LOG_DIR/memguard.log" 2>&1
    trap "" HUP
    declare -a under=(0 0 0 0) sample=('' '' '' '')
    tick=0
    while sleep "$MEMGUARD_INTERVAL_S"; do
      [[ "$(docker inspect -f '{{.State.Running}}' "$guard_id" 2>/dev/null || true)" == true ]] || exit 0
      sample[0]=$(mem_avail_gb | awk '{print $1}')
      w=$(( tick % 3 + 1 )); sample[w]=$(tp4_worker_avail_gib "$w" || true)
      tick=$(( tick + 1 ))
      for r in 0 1 2 3; do
        if [[ -n "${sample[r]}" ]] && ! at_least "${sample[r]}" "$MEMGUARD_FLOOR_GIB"; then
          under[r]=$(( under[r] + MEMGUARD_INTERVAL_S ))
        else under[r]=0; fi
        if (( under[r] >= MEMGUARD_HOLD_S )); then
          who=$(hostname); (( r == 0 )) || who=$(whost "$r")
          printf '[memguard] %s: %s GiB available, under the %s GiB floor for %s s; stopping the server\n' \
            "$who" "${sample[r]}" "$MEMGUARD_FLOOR_GIB" "$MEMGUARD_HOLD_S" >&2
          GLM_MEMGUARD_HEAD_ID="$guard_id" MEMGUARD=0 "$REPO_ROOT/stop.sh" >> "$RUN_LOG_DIR/memguard.log" 2>&1 || true
          exit 0
        fi
      done
    done ) &
  MEMGUARD_PID=$!
  log "[I_MEMGUARD] Watching all four Sparks: a stop below ${MEMGUARD_FLOOR_GIB} GiB held ${MEMGUARD_HOLD_S} s (pid $MEMGUARD_PID; MEMGUARD=0 turns it off)."
}
