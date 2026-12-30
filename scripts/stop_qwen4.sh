#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/nodes.conf"
for entry in "${ALL_NODES[@]}"; do
  IFS=: read -r _r _h ip <<< "$entry"
  ssh -n -o BatchMode=yes "${SSH_USER}@${ip}" "docker rm -f qwen4-vllm qwen4-proxy muse-vllm glm54-vllm >/dev/null 2>&1 || true" &
done
wait
echo "Stopped qwen4-vllm qwen4-proxy / muse-vllm / glm54-vllm across all Sparks."
