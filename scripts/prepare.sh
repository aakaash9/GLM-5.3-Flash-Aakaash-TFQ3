#!/usr/bin/env bash
# Adapted from Mia's AI Lab’s GLM TensorFold launcher for this four-Spark recipe.
# Build helpers and cache checks for the four-Spark launcher.
set -euo pipefail
# shellcheck source=scripts/config.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/config.sh"

log() { printf '%s\n' "$*"; }
fail() { printf '[%s] %s\n' "$1" "$2" >&2; exit 1; }
warn() { printf '[%s] %s\n' "$1" "$2" >&2; }
# Words as a shell would read them back: plain when safe, else single-quoted.
shq() {
  local arg quote="'" escaped="'\\''"
  for arg in "$@"; do
    if [[ "$arg" =~ ^[A-Za-z0-9_./:=,@%+-]+$ ]]; then
      printf '%s ' "$arg"
    else
      printf "'%s' " "${arg//$quote/$escaped}"
    fi
  done
}
plan() { printf '  '; shq "$@"; printf '\n'; }
run() { if [[ "$DRY_RUN" == 1 ]]; then plan "$@"; else "$@"; fi; }
is_number() { [[ "$1" =~ ^[0-9]+([.][0-9]+)?$ ]]; }
at_least() { python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) >= float(sys.argv[2]) else 1)' "$1" "$2"; }

source "$(dirname -- "${BASH_SOURCE[0]}")/nodes.sh"

validate_config() {
  local key path
  [[ "$TP" == 4 ]] || fail E_CONFIG 'This launcher requires four ranks.'
  [[ "$MODEL_SOURCE" == local && "$WORKER_WEIGHTS" == check ]] || fail E_CONFIG 'Each Spark needs the two published snapshots in its Hugging Face cache.'
  [[ "$MODEL_ID" == aakaashj/GLM-5.3-Flash-Uncensored-Aakaash-TFQ3 && "$MODEL_REVISION" =~ ^[0-9a-f]{40}$ ]] || fail E_CONFIG 'Set the published GLM model ID and pinned revision.'
  [[ "$DFLASH2_ID" == incoai/GLM-5.3-Flash-DFlash2 && "$DFLASH2_REVISION" =~ ^[0-9a-f]{40}$ ]] || fail E_CONFIG 'Set the published DFlash2 model ID and pinned revision.'
  [[ "$MODEL_DIR" == "$HF_HUB_CACHE/models--${MODEL_ID//\//--}/snapshots/$MODEL_REVISION" && "$DFLASH2_DIR" == "$HF_HUB_CACHE/models--${DFLASH2_ID//\//--}/snapshots/$DFLASH2_REVISION" ]] || fail E_CONFIG 'Expected Hugging Face cache snapshot paths for the model and drafter.'
  [[ "$DRY_RUN" =~ ^[01]$ ]] || fail E_CONFIG 'DRY_RUN must be 0 or 1.'
  [[ "$DRAFTER" =~ ^(dflash2|mtp|none)$ ]] || fail E_CONFIG 'DRAFTER must be dflash2, mtp or none.'
  [[ "$KV" =~ ^(fp8|bf16)$ ]] || fail E_CONFIG 'KV must be fp8 or bf16 (--kv-cache).'
  [[ "$KV_PAGES" =~ ^(on|off|auto)$ ]] || fail E_CONFIG 'KV_PAGES must be on, off or auto (TF_KV_PAGES).'
  [[ "$CE_EXCHANGE" =~ ^[01]$ && "$ABSORB_MMA" =~ ^[01]$ && "$W8A8" =~ ^[01]$ ]] || fail E_CONFIG 'CE_EXCHANGE, ABSORB_MMA and W8A8 must be 0 or 1.'
  for key in DENSE HEAD; do
    [[ "${!key}" =~ ^(bf16|q8|q6|q4)$ ]] || fail E_CONFIG "$key must be bf16, q8, q6 or q4 (TF_GLM_${key}_BITS 16, 8, 6 or 4)."
  done
  for key in MAX_TOKENS PORT NCCL_PORT LOG_KEEP WAIT_TIMEOUT SMOKE_TIMEOUT STOP_TIMEOUT \
             MIN_AVAIL_GIB IMAGE_FREE_GIB CONTEXT_MAX SM NCCL_CHANNELS ROCE_MAX_KB; do
    [[ "${!key}" =~ ^[1-9][0-9]*$ ]] || fail E_CONFIG "$key must be a positive integer."
  done
  [[ "$PARALLEL" == auto || ( "$PARALLEL" =~ ^[1-9][0-9]*$ && PARALLEL -le 64 ) ]] || fail E_CONFIG 'PARALLEL must be auto or 1-64.'
  (( CONTEXT_MAX <= 1048576 )) || fail E_CONFIG 'CONTEXT_MAX must be at most 1048576 (the model window).'
  [[ "$CONTEXT" =~ ^[1-9][0-9]*$ && CONTEXT -le CONTEXT_MAX ]] || fail E_CONFIG 'Set CONTEXT to an explicit token count up to CONTEXT_MAX.'
  (( PORT <= 65535 && NCCL_PORT < 65535 && PORT != NCCL_PORT && PORT != NCCL_PORT + 1 )) \
    || fail E_CONFIG 'PORT and NCCL_PORT must be distinct ports (the ranks also use NCCL_PORT+1).'
  [[ "$VISION_MAX_IMAGES" =~ ^[1-9][0-9]*$ && VISION_MAX_IMAGES -le 64 ]] || fail E_CONFIG 'VISION_MAX_IMAGES must be 1-64.'
  for key in THINKING VISION CLEAR_THINKING; do [[ "${!key}" =~ ^[01]$ ]] || fail E_CONFIG "$key must be 0 or 1."; done
  [[ -z "$REASONING_EFFORT" || "$REASONING_EFFORT" =~ ^(low|medium|high|xhigh)$ ]] || fail E_CONFIG 'REASONING_EFFORT must be low, medium, high, xhigh or empty.'
  [[ "$EFFORT_LINE" =~ ^(thinking|always)$ ]] || fail E_CONFIG 'EFFORT_LINE must be thinking or always.'
  [[ "$EXTRA_EOS" =~ ^[^[:space:],]+(,[^[:space:],]+)*$ ]] \
    || fail E_CONFIG 'EXTRA_EOS must be none or a comma-separated list of tokens, e.g. <|assistant|>.'
  [[ "$THINK_OFF_SPLIT" =~ ^[0-9]+$ ]] || fail E_CONFIG 'THINK_OFF_SPLIT must be 0 (off) or a token count, e.g. 1024.'
  [[ "$DRAFTER_BITS" =~ ^[04]$ ]] || fail E_CONFIG 'DRAFTER_BITS must be 4 or 0 (bf16).'
  [[ -z "$MTP_DRAFTS" || ( "$MTP_DRAFTS" =~ ^[0-9]+$ && MTP_DRAFTS -le 64 ) ]] || fail E_CONFIG 'MTP_DRAFTS must be empty or 0-64.'
  [[ -z "$MTP_CONFIDENCE" ]] || { is_number "$MTP_CONFIDENCE" && python3 -c 'import sys; sys.exit(0 if 0 <= float(sys.argv[1]) <= 1 else 1)' "$MTP_CONFIDENCE"; } \
    || fail E_CONFIG 'MTP_CONFIDENCE must be empty or a probability in [0, 1].'
  # GB10 is a unified-memory device, where the engine's own reserve floor is 2 GiB (cuda_memory.zig's floor(unified)).
  is_number "$MEMORY_RESERVE_GIB" && at_least "$MEMORY_RESERVE_GIB" 2 \
    || fail E_CONFIG 'MEMORY_RESERVE_GIB must be a number of GiB, at least 2 (the engine floor on a unified-memory device).'
  [[ -z "$HOST_CACHE_GIB" || "$HOST_CACHE_GIB" == auto ]] || is_number "$HOST_CACHE_GIB" \
    || fail E_CONFIG 'HOST_CACHE_GIB must be a number of GiB, 0 (off), auto or empty (TF_GLM_HOST_CACHE_GIB).'
  [[ "$MEMGUARD" =~ ^[01]$ ]] || fail E_CONFIG 'MEMGUARD must be 0 or 1.'
  is_number "$MEMGUARD_FLOOR_GIB" || fail E_CONFIG 'MEMGUARD_FLOOR_GIB must be a number of GiB.'
  for key in MEMGUARD_HOLD_S MEMGUARD_INTERVAL_S; do
    [[ "${!key}" =~ ^[1-9][0-9]*$ ]] || fail E_CONFIG "$key must be a positive integer."
  done
  [[ -z "$PROMPT_CACHE_GIB" ]] || is_number "$PROMPT_CACHE_GIB" || fail E_CONFIG 'PROMPT_CACHE_GIB must be empty or a number of GiB (0: none).'
  [[ "$CACHE_FIRST" =~ ^[01]$ ]] || fail E_CONFIG 'CACHE_FIRST must be 0 or 1.'
  [[ "$CACHE_FIRST" == 0 ]] || { [[ -n "$PROMPT_CACHE_GIB" ]] && at_least "$PROMPT_CACHE_GIB" 1; } \
    || fail E_CONFIG 'CACHE_FIRST=1 sets PROMPT_CACHE_GIB aside first: set PROMPT_CACHE_GIB to the GiB to keep (1 or more).'
  is_number "$LEARN_GIB" || fail E_CONFIG 'LEARN_GIB must be a number of GiB (0: off).'
  [[ "$L2PF" =~ ^[01]$ ]] || fail E_CONFIG 'L2PF must be 0 or 1 (TF_GLM_L2PF).'
  is_number "$LEARN_MIN_FREE_GIB" || fail E_CONFIG 'LEARN_MIN_FREE_GIB must be a number of GiB.'
  [[ -z "$PROMPT_CACHE_MIN_GIB" ]] || is_number "$PROMPT_CACHE_MIN_GIB" \
    || fail E_CONFIG 'PROMPT_CACHE_MIN_GIB must be empty (no check) or a number of GiB.'
  [[ "$WITH_VIDEO" =~ ^[01]$ ]] || fail E_CONFIG 'WITH_VIDEO must be 0 or 1.'

  [[ "$KV_SHARD" == 0 ]] || fail E_CONFIG 'This four-rank recipe requires KV_SHARD=0.'
  [[ "$PREFILL_REDUCE" =~ ^(ring|gather)$ && "$RING_NCCL_ALGO" == Ring && "$ROCE_RING" == off ]] || fail E_CONFIG 'Use NCCL Ring with PREFILL_REDUCE=ring or gather and ROCE_RING=off.'
  for key in WORKER WORKER2 WORKER3; do
    [[ -n "${!key}" ]] || fail E_CONFIG "$key is empty: set WORKER, WORKER2 and WORKER3 to the other three Sparks' ssh targets (on a ring, in its order from this Spark) in the cluster configuration."
    [[ "${!key}" =~ ^[A-Za-z0-9_.@:-]+$ ]] || fail E_CONFIG "$key must be an ssh target such as user@host, with no spaces."
  done
  [[ "$WORKER" != "$WORKER2" && "$WORKER" != "$WORKER3" && "$WORKER2" != "$WORKER3" ]] || fail E_CONFIG 'WORKER, WORKER2 and WORKER3 must name three different Sparks.'
  [[ "$CONTAINER_NAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || fail E_CONFIG 'CONTAINER_NAME contains unsupported characters.'
  [[ -z "$CONTAINER_USER" || "$CONTAINER_USER" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*(:[a-zA-Z0-9_][a-zA-Z0-9_.-]*)?$ ]] || fail E_CONFIG 'CONTAINER_USER must be UID[:GID], a user name, root or empty.'
  [[ "$SERVED_NAME" =~ ^[^[:space:]]+$ ]] || fail E_CONFIG 'SERVED_NAME must be one word.'
  [[ "$HOST" =~ ^[A-Za-z0-9.:_-]+$ ]] || fail E_CONFIG 'HOST must be an address or host name.'
  [[ "$IMAGE" == '' || "$IMAGE" =~ ^[a-z0-9][a-z0-9._/:@-]*$ ]] || fail E_CONFIG 'IMAGE is not a valid image reference.'
  [[ "$TF_BIN" == /* ]] || fail E_CONFIG 'TF_BIN must be an absolute path inside the image.'

  for key in HF_HUB_CACHE CACHE_DIR STATE_DIR LOG_DIR; do
    path=${!key}
    [[ "$path" == /* && "$path" != *:* && "$path" != *$'\n'* && "$path" != *,* ]] || fail E_CONFIG "$key requires an absolute path without colons, commas or newlines."
  done
}
# Build identity includes the Dockerfile, ordered patches, compiler and engine pins.
image_inputs() {
  (cd "$REPO_ROOT" && { [[ ! -f docker/Dockerfile ]] || printf 'docker/Dockerfile\0'
    find patches/engine -maxdepth 1 -type f -name '*.patch' -print0 2>/dev/null | LC_ALL=C sort -z; } | tr '\0' '\n')
}
set_image() {
  local f
  IMAGE_FILES=()
  while IFS= read -r f; do IMAGE_FILES+=("$f"); done < <(image_inputs)
  PATCH_COUNT=$(printf '%s\n' "${IMAGE_FILES[@]}" | grep -c '^patches/engine/' || true)
  PATCHES_HASH=$({
    printf 'TF_REPO=%s\nTF_REF=%s\nZIG_VERSION=%s\nZIG_SHA256=%s\nSM=%s\nZIG_CPU=%s\nNCCL_WHEEL=%s\n' "$TF_REPO" "$TF_REF" "$ZIG_VERSION" "$ZIG_SHA256" "$SM" "$ZIG_CPU" "$NCCL_WHEEL"
    for f in "${IMAGE_FILES[@]}"; do [[ -n "$f" ]] || continue; printf '\0%s\0' "$f"; cat -- "$REPO_ROOT/$f"; done
    [[ "$WITH_VIDEO" != 1 ]] || printf '\0WITH_VIDEO=1\0'  # its own tag; the default's hash is as it was
  } | sha256sum | cut -c1-12)
  IMAGE=${IMAGE:-$IMAGE_REPO:$PATCHES_HASH}
}
image_ready() { [[ "$(docker image inspect -f '{{index .Config.Labels "tf.patches"}}' "$IMAGE" 2>/dev/null || true)" == "$PATCHES_HASH" ]]; }

nvidia_docker_ready() {
  local runtimes
  runtimes=$(docker info --format '{{json .Runtimes}}' 2>/dev/null || true)
  [[ "$runtimes" != *'"nvidia"'* ]] || return 0
  [[ ! -x /usr/bin/nvidia-container-runtime-hook ]] || return 0
  [[ ! -x /usr/bin/nvidia-ctk ]] || return 0
  return 1
}
prepare_image() {
  local -a build_flags=()
  read -r -a build_flags <<< "$DOCKER_BUILD_FLAGS"
  if [[ ! -f "$REPO_ROOT/docker/Dockerfile" ]]; then
    [[ "$DRY_RUN" == 1 ]] || fail E_IMAGE 'docker/Dockerfile is missing: the image cannot be built.'
    warn W_DOCKERFILE 'docker/Dockerfile is missing; the plan shows the build it would run.'
  fi
  if [[ "$DRY_RUN" != 1 ]]; then
    if image_ready; then log "Image is ready: $IMAGE (tf.patches=$PATCHES_HASH)"; return; fi
    local other
    other=$(docker images -q --filter "label=tf.patches=$PATCHES_HASH" | head -n1)
    if [[ -n "$other" ]]; then
      docker tag "$other" "$IMAGE" || fail E_IMAGE "Cannot tag image $other as $IMAGE."
      log "Image is ready: $other tagged $IMAGE (tf.patches=$PATCHES_HASH)"; return
    fi
  else
    log "Skipped when an image labelled tf.patches=$PATCHES_HASH exists (docker image inspect $IMAGE):"
  fi
  log "Build $IMAGE: TensorFold ${TF_REF:0:12} with $PATCH_COUNT engine patches, Zig $ZIG_VERSION, sm_$SM."
  run docker build -f "$REPO_ROOT/docker/Dockerfile" -t "$IMAGE" --label "tf.patches=$PATCHES_HASH" \
    --build-arg "TF_REPO=$TF_REPO" --build-arg "TF_REF=$TF_REF" --build-arg "ZIG_VERSION=$ZIG_VERSION" \
    --build-arg "ZIG_SHA256=$ZIG_SHA256" --build-arg "SM=$SM" --build-arg "PATCHES_HASH=$PATCHES_HASH" \
    --build-arg "ZIG_CPU=$ZIG_CPU" ${NCCL_WHEEL:+--build-arg "NCCL_WHEEL=$NCCL_WHEEL"} --build-arg "WITH_VIDEO=$WITH_VIDEO" \
    "${build_flags[@]}" "$REPO_ROOT" || fail E_IMAGE 'Image build failed. Check disk space, network access and the first build error.'
  run docker run --rm --network none --entrypoint "$TF_BIN" "$IMAGE" --version \
    || fail E_IMAGE "The built image has no working $TF_BIN."
}



# Runs locally or via SSH. Only metadata and file presence are checked.
check_cached_weights() {
  python3 -B - "$1" "$2" "$3" <<'PY'
import json
from pathlib import Path
import sys

model, draft = map(Path, sys.argv[1:3])
try:
    config = json.loads((model / "config.json").read_text())
    if config.get("model_type") != "glm5_next":
        raise ValueError("expected a glm5_next checkpoint")
    weight_map = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("empty checkpoint weight map")
    files = {"tokenizer.json", "pw_v3_tables.bin", *weight_map.values()}
    files.update(f"layer_{layer:02d}.tffpw" for layer in range(3, 45))
    for name in sorted(files):
        if not isinstance(name, str) or Path(name).name != name or not (model / name).is_file():
            raise ValueError(f"missing or invalid model file {name!r}")
    if sys.argv[3] == "dflash2":
        for name in ("config.json", "model.safetensors"):
            if not (draft / name).is_file():
                raise ValueError(f"missing DFlash2 file {draft / name}")
except (OSError, ValueError, TypeError, KeyError) as error:
    raise SystemExit(f"Checkpoint cache check failed: {error}")
PY
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  case "${1:-}" in
    --label) set_image; printf '%s\n' "$PATCHES_HASH" ;;
    *) printf 'Run ./start.sh on the head Spark.\n' >&2; exit 2 ;;
  esac
fi
