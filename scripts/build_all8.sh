#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${SCRIPT_DIR}/nodes.conf"

TAG="${1:-spark-qwen4:sm121-v1}"
NUM_NODES="${2:-${#ALL_NODES[@]}}"

echo "Building ${TAG} locally on head..."
docker build -t "$TAG" "$REPO_DIR"

if (( NUM_NODES > 1 )); then
  echo "Syncing and building ${TAG} on $((NUM_NODES - 1)) worker Sparks in parallel..."
  for ((i=1; i<NUM_NODES; i++)); do
    IFS=: read -r _r host ip <<< "${ALL_NODES[$i]}"
    (
      tar -C "$REPO_DIR" -cf - Dockerfile .dockerignore patches | \
        ssh -o BatchMode=yes "${SSH_USER}@${ip}" \
          "mkdir -p '${REPO_DIR}' && tar -C '${REPO_DIR}' -xf - && docker build -q -t '${TAG}' '${REPO_DIR}' >/dev/null && echo \"BUILT ${host}\""
    ) &
  done
  wait
fi
echo "All ${NUM_NODES} Spark(s) built ${TAG}."
