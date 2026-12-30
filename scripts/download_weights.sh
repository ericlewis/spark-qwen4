#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${SCRIPT_DIR}/nodes.conf" ]]; then
  source "${SCRIPT_DIR}/nodes.conf"
fi
MODELS_DIR="${MODELS_HOST_DIR:-$HOME/models}"
mkdir -p "$MODELS_DIR"

echo "Downloading RadixArk/Qwen4-35B-A3B-NVFP4 (~43.7 GiB) to ${MODELS_DIR}/Qwen4-35B-A3B-NVFP4 ..."
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir "${MODELS_DIR}/Qwen4-35B-A3B-NVFP4"

echo "Downloading RadixArk/Qwen4-35B-A3B-Dflash2 (~0.74 GiB) to ${MODELS_DIR}/Qwen4-35B-A3B-Dflash2 ..."
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir "${MODELS_DIR}/Qwen4-35B-A3B-Dflash2"

if [[ -n "${ALL_NODES[*]:-}" && "${#ALL_NODES[@]}" -gt 1 ]]; then
  echo "Syncing weights across $(( ${#ALL_NODES[@]} - 1 )) worker Sparks over 200GbE..."
  for ((i=1; i<${#ALL_NODES[@]}; i++)); do
    IFS=: read -r _r host ip <<< "${ALL_NODES[$i]}"
    (
      ssh -n -o BatchMode=yes "${SSH_USER}@${ip}" "mkdir -p '${MODELS_DIR}'"
      rsync -a "${MODELS_DIR}/Qwen4-35B-A3B-NVFP4" "${MODELS_DIR}/Qwen4-35B-A3B-Dflash2" "${SSH_USER}@${ip}:${MODELS_DIR}/"
      echo "Synced weights to ${host}"
    ) &
  done
  wait
fi
echo "All weights ready in ${MODELS_DIR}."
