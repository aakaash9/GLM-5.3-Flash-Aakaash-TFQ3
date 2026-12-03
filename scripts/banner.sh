#!/usr/bin/env bash
# Startup display for the public four-Spark TFQ3 recipe.
brand_style() {
  AE_WHITE= AE_SILVER= AE_RESET=
  if [[ -t 1 && ! ${NO_COLOR+x} && ${TERM:-} != dumb ]]; then
    AE_WHITE=$'\033[1m'
    AE_SILVER=$'\033[36m'
    AE_RESET=$'\033[0m'
  fi
}

banner() {
  brand_style
  printf '%s%s%s\n' "$AE_WHITE" "$SERVED_NAME" "$AE_RESET"
  printf '%sTensorFold · %s× DGX Spark · TP%s · TFQ3%s\n' "$AE_SILVER" "$TP" "$TP" "$AE_RESET"
}
