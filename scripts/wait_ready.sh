#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/nodes.conf"
TIMEOUT="${1:-900}"
NODES_CHECK="${2:-1}"
START=$(date +%s)
ITER=0
while true; do
  CODE=$(curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8000/v1/models || true)
  if [[ "$CODE" == "200" ]]; then
    ELAPSED=$(( $(date +%s) - START ))
    echo "READY HTTP 200 in ${ELAPSED}s!"
    docker logs --tail 35 qwen4-vllm 2>&1 || true
    exit 0
  fi
  if (( ITER > 0 && ITER % 4 == 0 )); then
    for ((i=0; i<NODES_CHECK; i++)); do
      IFS=: read -r _r host ip <<< "${ALL_NODES[$i]}"
      STATE=$(ssh -n -o BatchMode=yes -o ConnectTimeout=5 "${SSH_USER}@${ip}" "docker inspect -f \"{{.State.Running}}\" qwen4-vllm 2>/dev/null || echo missing" 2>/dev/null || echo "ssh_transient")
      if [[ "$STATE" == "false" || "$STATE" == "missing" ]]; then
        echo "ERROR: qwen4-vllm exited on ${host} (${ip}) during startup (state=${STATE})!"
        ssh -n -o BatchMode=yes "${SSH_USER}@${ip}" "docker logs --tail 80 qwen4-vllm 2>&1" || true
        exit 1
      fi
    done
  fi
  NOW=$(date +%s)
  if (( NOW - START > TIMEOUT )); then
    echo "TIMEOUT after ${TIMEOUT}s"
    docker logs --tail 60 qwen4-vllm 2>&1 || true
    exit 2
  fi
  ITER=$((ITER + 1))
  sleep 4
done
