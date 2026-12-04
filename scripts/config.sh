#!/usr/bin/env bash
# Derived from Mia's AI Lab's GLM native TensorFold recipe. This version configures four GB10 ranks.
[[ ${_GLM_CONFIG_LOADED:-0} == 1 ]] && return 0
_GLM_CONFIG_LOADED=1
REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)

# A recipe-local .env is optional and private. Read assignments literally; exported values take precedence.
if [[ -f "$REPO_ROOT/.env" ]]; then
  while IFS= read -r _cfg_line || [[ -n "$_cfg_line" ]]; do
    [[ "$_cfg_line" =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    _cfg_key=${BASH_REMATCH[2]}; _cfg_value=${BASH_REMATCH[3]}
    if [[ "$_cfg_value" =~ ^\"([^\"]*)\"[[:space:]]*(#.*)?$ || "$_cfg_value" =~ ^\'([^\']*)\'[[:space:]]*(#.*)?$ ]]; then
      _cfg_value=${BASH_REMATCH[1]}
    else
      _cfg_value=${_cfg_value%%#*}; _cfg_value=${_cfg_value%"${_cfg_value##*[![:space:]]}"}
    fi
    [[ -n "${!_cfg_key+set}" ]] || export "$_cfg_key=$_cfg_value"
  done < "$REPO_ROOT/.env"
fi
unset _cfg_key _cfg_line _cfg_value

# Source and image pins for the qualified Linux aarch64 runtime.
TF_REPO="${TF_REPO:-https://github.com/ashhart/TensorFold.git}"
TF_REF="${TF_REF:-fb00ac31e4823c7370006a51f60b2727c997a205}"
ZIG_VERSION="${ZIG_VERSION:-0.17.0}"
ZIG_SHA256="${ZIG_SHA256:-9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8}"
SM="${SM:-121}"
ZIG_CPU="${ZIG_CPU:-native}"
NCCL_WHEEL="${NCCL_WHEEL:-}"
IMAGE="${IMAGE:-}"
WITH_VIDEO="${WITH_VIDEO:-0}"
IMAGE_REPO="${IMAGE_REPO:-tensorfold-glm53-aakaash-tfq3}"
DOCKER_BUILD_FLAGS="${DOCKER_BUILD_FLAGS:-}"
TF_BIN="${TF_BIN:-/usr/local/bin/tensorfold-native}"
CONTAINER_NAME="${CONTAINER_NAME:-glm53-flash-aakaash-tfq3-tp4-v138}"
CONTAINER_USER="${CONTAINER_USER-$(id -u):$(id -g)}"

# The generated management addresses and interface names are resolved only when starting or stopping the ring.
TP=4
GLM_TP4=1
NVIDIA_RING_ENV="${NVIDIA_RING_ENV:-$HOME/llm/spark-vllm-docker/.env}"
RING_SSH_USER="${RING_SSH_USER:-$(id -un)}"
SSH_OPTS="${SSH_OPTS:--o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes -o ServerAliveInterval=15}"
WORKER=''
WORKER2=''
WORKER3=''
MASTER_ADDR=''
SOCKET_IFNAME=''
NCCL_CHANNELS=4
NCCL_PORT="${NCCL_PORT:-29583}"
PORT=8888
HOST="${HOST:-0.0.0.0}"
SERVED_NAME=GLM-5.3-Flash-Uncensored-Aakaash-TFQ3
PREFILL_REDUCE="${PREFILL_REDUCE:-ring}"
RING_NCCL_ALGO=Ring
ROCE_RING=off
ROCE_MAX_KB=4096

# All four ranks read the same snapshots, each from its own existing Hugging Face hub.
MODEL_SOURCE=local
WORKER_WEIGHTS=check
MODEL_ID=aakaashj/GLM-5.3-Flash-Uncensored-Aakaash-TFQ3
MODEL_REVISION=17ff688ec555fed3649f00346791100dddea4b62
DFLASH2_ID=incoai/GLM-5.3-Flash-DFlash2
DFLASH2_REVISION=7d74cdd881ed7e32c31175984a67823127b66cfe
MODEL_CACHE_SUFFIX="models--${MODEL_ID//\//--}/snapshots/$MODEL_REVISION"
DRAFT_CACHE_SUFFIX="models--${DFLASH2_ID//\//--}/snapshots/$DFLASH2_REVISION"
HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
MODEL_DIR="$HF_HUB_CACHE/$MODEL_CACHE_SUFFIX"
DFLASH2_DIR="$HF_HUB_CACHE/$DRAFT_CACHE_SUFFIX"
CONTAINER_MODEL_DIR="/hf-cache/$MODEL_CACHE_SUFFIX"
CONTAINER_DFLASH2_DIR="/hf-cache/$DRAFT_CACHE_SUFFIX"
# Optional shared setting for workers whose hub has the same absolute mount path.
RING_WORKER_HF_HUB_CACHE="${RING_WORKER_HF_HUB_CACHE:-}"
CACHE_DIR="${CACHE_DIR:-$REPO_ROOT/.state/zig-home}"
STATE_DIR="${STATE_DIR:-$REPO_ROOT/.state}"
LOG_DIR="${LOG_DIR:-$REPO_ROOT/logs}"
LOG_KEEP="${LOG_KEEP:-10}"

# Defaults measured on four 128 GiB DGX Sparks. An insufficient-memory start does not shorten the window.
DRAFTER="${DRAFTER:-dflash2}"
DRAFTER_BITS="${DRAFTER_BITS:-4}"
MTP_DRAFTS="${MTP_DRAFTS:-}"
MTP_CONFIDENCE="${MTP_CONFIDENCE:-}"
PARALLEL="${PARALLEL:-16}"
PREFILL_SHARE="${PREFILL_SHARE:-0.68}"
PREFILL_BUDGET="${PREFILL_BUDGET:-}"
CONTEXT="${CONTEXT:-1048576}"
CONTEXT_MAX="${CONTEXT_MAX:-1048576}"
KV="${KV:-fp8}"
KV_PAGES="${KV_PAGES:-on}"
DENSE="${DENSE:-q8}"
HEAD="${HEAD:-bf16}"
MEMORY_RESERVE_GIB="${MEMORY_RESERVE_GIB:-6.5}"
CACHE_FIRST="${CACHE_FIRST:-1}"
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-8}"
PROMPT_CACHE_MIN_GIB="${PROMPT_CACHE_MIN_GIB:-}"
HOST_CACHE_GIB="${HOST_CACHE_GIB:-0}"
LEARN_GIB="${LEARN_GIB:-0}"
LEARN_MIN_FREE_GIB="${LEARN_MIN_FREE_GIB:-15}"
KV_SHARD="${KV_SHARD:-0}"
L2PF="${L2PF:-auto}"
VISION="${VISION:-1}"
VISION_MAX_IMAGES="${VISION_MAX_IMAGES:-50}"
CHAT_TEMPLATE="${CHAT_TEMPLATE:-auto}"
EFFORT_LINE="${EFFORT_LINE:-thinking}"
EXTRA_EOS="${EXTRA_EOS:-<|assistant|>}"
THINK_OFF_SPLIT="${THINK_OFF_SPLIT:-0}"
THINKING="${THINKING:-1}"
REASONING_EFFORT="${REASONING_EFFORT:-xhigh}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
CLEAR_THINKING="${CLEAR_THINKING:-1}"
CE_EXCHANGE="${CE_EXCHANGE:-0}"
ABSORB_MMA="${ABSORB_MMA:-1}"
W8A8="${W8A8:-0}"
SERVE_EXTRA_ARGS="${SERVE_EXTRA_ARGS:-}"
MEMGUARD="${MEMGUARD:-1}"
MEMGUARD_FLOOR_GIB="${MEMGUARD_FLOOR_GIB:-2.5}"
MEMGUARD_HOLD_S="${MEMGUARD_HOLD_S:-4}"
MEMGUARD_INTERVAL_S="${MEMGUARD_INTERVAL_S:-2}"
DRY_RUN="${DRY_RUN:-0}"
WAIT_TIMEOUT="${WAIT_TIMEOUT:-2400}"
SMOKE_TIMEOUT="${SMOKE_TIMEOUT:-180}"
STOP_TIMEOUT="${STOP_TIMEOUT:-45}"
MIN_AVAIL_GIB="${MIN_AVAIL_GIB:-100}"

# Settings measured with the 1.3.8 runtime on this ring.
export TF_GLM_EXPERT_FORM="${TF_GLM_EXPERT_FORM:-classic}"
export TF_GLM_SHARED_EXPERT="${TF_GLM_SHARED_EXPERT:-0}"
