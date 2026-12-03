# Adapted from Mia's AI Lab’s GLM TensorFold launcher for this four-Spark recipe.
source "$(dirname -- "${BASH_SOURCE[0]}")/memavail.sh"

# An image's identity by content (its layers' diffIDs and runtime config), the same under Docker's overlay2 and
# containerd image stores: .Id is the config digest under one and the manifest digest under the other, so it would
# never match across a mixed pair. The template holds no spaces: it passes through ssh, which re-splits arguments.
IMAGE_IDENT='{{.RootFS.Layers}}{{.Config.Env}}{{.Config.Entrypoint}}{{.Config.Cmd}}{{.Config.WorkingDir}}'
image_ident() { local s; s=$(docker image inspect -f "$IMAGE_IDENT" "$1" 2>/dev/null) && sha256sum <<<"$s" | cut -c1-64 || echo missing; }


# Capture exact container IDs before any stop. The label guards against
# colliding names, and using IDs keeps a replacement container out of scope.
rank_docker() {
  local rank=$1
  shift
  if (( rank == 0 )); then docker "$@"; else wssh_n "$rank" docker "$@"; fi
}
public_ranks() {
  local rank rows name id label state
  PUBLIC_IDS=('' '' '' '')
  PUBLIC_RUNNING=(false false false false)
  for rank in 0 1 2 3; do
    rows=$(rank_docker "$rank" ps --all --no-trunc --format '{{.Names}} {{.ID}}') || fail E_DOCKER "Cannot list containers on rank $rank."
    while read -r name id; do
      [[ "$name" == "$CONTAINER_NAME" ]] || continue
      label=$(rank_docker "$rank" inspect --format '{{index .Config.Labels "tf.recipe"}}' "$id") || fail E_DOCKER "Cannot identify $name on rank $rank."
      [[ "$label" == glm53-aakaash-tfq3-public ]] || fail E_OWNER "$name on rank $rank belongs to a different service."
      state=$(rank_docker "$rank" inspect --format '{{.State.Running}}' "$id") || fail E_DOCKER "Cannot inspect $name on rank $rank."
      PUBLIC_IDS[rank]=$id
      PUBLIC_RUNNING[rank]=$state
    done <<< "$rows"
  done
}
