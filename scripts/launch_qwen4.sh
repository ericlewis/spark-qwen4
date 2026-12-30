#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/nodes.conf"

IMAGE="spark-qwen4:sm121-v1"
MODEL_DIR="/models/Qwen4-35B-A3B-NVFP4"
DFLASH_DIR="/models/Qwen4-35B-A3B-Dflash2"
SERVED_NAME="qwen4-35b-a3b-nvfp4"
MASTER_PORT="29507"
REPLICAS="1"
DP_SIZE="1"
TP_SIZE="8"
DRAFT_TP="8"
SPEC_METHOD="dflash"   # dflash | mtp | none
SPEC_K="7"
PROB_DRAFT="0"
ADAPTIVE_VERIFY="0"
FULL_MAX_REQS="2"
FULL_MAX_TOKS="32"
KV_DTYPE="fp8"
DRAFT_KV=""
ATTN_BACKEND=""
LINEAR_MODE="auto"
ENGRAM_MODE="ram"      # ram | disk
MAX_MODEL_LEN="262144"
MAX_NUM_SEQS="32"
MAX_BATCHED_TOKENS="8192"
GMU="0.78"
USE_ROCE_ONESHOT=1
RUST_FRONTEND=1
CONTAINER_MEM_LIMIT="116g"
CACHE_TAG="v1"
EXTRA_VLLM_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --image) IMAGE="$2"; shift 2 ;;
    --replicas) REPLICAS="$2"; shift 2 ;;
    --dp) DP_SIZE="$2"; shift 2 ;;
    --tp) TP_SIZE="$2"; shift 2 ;;
    --draft-tp) DRAFT_TP="$2"; shift 2 ;;
    --spec-method) SPEC_METHOD="$2"; shift 2 ;;
    --spec-k) SPEC_K="$2"; shift 2 ;;
    --prob-draft) PROB_DRAFT="1"; shift ;;
    --adaptive) ADAPTIVE_VERIFY="1"; shift ;;
    --full-max-reqs) FULL_MAX_REQS="$2"; shift 2 ;;
    --full-max-toks) FULL_MAX_TOKS="$2"; shift 2 ;;
    --kv) KV_DTYPE="$2"; shift 2 ;;
    --draft-kv) DRAFT_KV="$2"; shift 2 ;;
    --attn) ATTN_BACKEND="$2"; shift 2 ;;
    --linear) LINEAR_MODE="$2"; shift 2 ;;
    --engram) ENGRAM_MODE="$2"; shift 2 ;;
    --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
    --max-num-seqs) MAX_NUM_SEQS="$2"; shift 2 ;;
    --max-batched-tokens) MAX_BATCHED_TOKENS="$2"; shift 2 ;;
    --gmu) GMU="$2"; shift 2 ;;
    --no-roce-oneshot) USE_ROCE_ONESHOT=0; shift ;;
    --no-rust) RUST_FRONTEND=0; shift ;;
    --cache-tag) CACHE_TAG="$2"; shift 2 ;;
    --) shift; EXTRA_VLLM_ARGS+=("$@"); break ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

IFS=: read -r _r0 _h0 HEAD_ADDR <<< "${ALL_NODES[0]}"
TOTAL_NODES=$((REPLICAS * DP_SIZE * TP_SIZE))

echo "Stopping prior containers across all Sparks and dropping cold host page cache..."
for entry in "${ALL_NODES[@]}"; do
  IFS=: read -r _r _h ip <<< "$entry"
  ssh -n -o BatchMode=yes "${SSH_USER}@${ip}" "docker rm -f qwen4-vllm qwen4-proxy muse-vllm glm54-vllm >/dev/null 2>&1 || true; sync; sudo -n sysctl -w vm.drop_caches=3 >/dev/null 2>&1 || true; mkdir -p '${CACHE_HOST_DIR}/rep${REPLICAS}-dp${DP_SIZE}-tp${TP_SIZE}-dtp${DRAFT_TP}-${SPEC_METHOD}${SPEC_K}-${LINEAR_MODE}-${ENGRAM_MODE}-${CACHE_TAG}'" &
done
wait

case "$LINEAR_MODE" in
  auto)
    KERNEL_CFG='{"enable_flashinfer_autotune":false}'
    ;;
  humming)
    KERNEL_CFG='{"linear_backend_per_quant":{"nvfp4_w4a16":"humming","nvfp4_w4a4":"humming"},"enable_flashinfer_autotune":false}'
    ;;
  b12x)
    KERNEL_CFG='{"linear_backend":"b12x","enable_flashinfer_autotune":false}'
    ;;
  *)
    echo "Unknown --linear: $LINEAR_MODE" >&2; exit 2 ;;
esac

COMP_CFG='{"cudagraph_capture_sizes":[1,2,4,8,16,32,48,64,96,128,192,256,384,512],"pass_config":{"fuse_norm_quant":true}}'

for ((i=0; i<TOTAL_NODES; i++)); do
  IFS=: read -r rank host ip <<< "${ALL_NODES[$i]}"
  NODES_PER_REPLICA=$((DP_SIZE * TP_SIZE))
  REPLICA_IDX=$((i / NODES_PER_REPLICA))
  LOCAL_RANK=$((i % NODES_PER_REPLICA))
  ROLE=$([[ "$LOCAL_RANK" -eq 0 ]] && echo "head" || echo "worker")
  SERVE_PORT=$([[ "$REPLICAS" -gt 1 ]] && echo "8001" || echo "8000")
  CACHE_SUB="/cache/rep${REPLICAS}-dp${DP_SIZE}-tp${TP_SIZE}-dtp${DRAFT_TP}-${SPEC_METHOD}${SPEC_K}-${LINEAR_MODE}-${ENGRAM_MODE}-${CACHE_TAG}"
  DP_GROUP_IDX=$((i / TP_SIZE))
  IFS=: read -r _mr _mh GROUP_MASTER_ADDR <<< "${ALL_NODES[$((DP_GROUP_IDX * TP_SIZE))]}"
  IFS=: read -r _rr _rh REPLICA_HEAD_ADDR <<< "${ALL_NODES[$((REPLICA_IDX * NODES_PER_REPLICA))]}"

  EXTRA_ENV=(
    -e "VLLM_USE_RUST_FRONTEND=${RUST_FRONTEND}"
    -e "VLLM_CACHE_ROOT=${CACHE_SUB}/vllm"
    -e "XDG_CACHE_HOME=${CACHE_SUB}/xdg"
    -e "TORCHINDUCTOR_CACHE_DIR=${CACHE_SUB}/inductor"
    -e "TRITON_CACHE_DIR=${CACHE_SUB}/triton"
    -e "CUDA_CACHE_PATH=${CACHE_SUB}/nv"
    -e CUDA_CACHE_MAXSIZE=4294967296
    -e "SPARK_ADAPTIVE_FULL_MAX_REQS=${FULL_MAX_REQS}"
    -e "SPARK_ADAPTIVE_FULL_MAX_TOKENS=${FULL_MAX_TOKS}"
    -e PYTHONHASHSEED=0
  )

  EXTRA_ARGS=(
    --dtype bfloat16
    --disable-custom-all-reduce
    --enable-prefix-caching
    --enable-auto-tool-choice
    --tool-call-parser qwen4
    --reasoning-parser qwen4
    --kv-cache-dtype "$KV_DTYPE"
    --kernel-config "$KERNEL_CFG"
    --compilation-config "$COMP_CFG"
  )

  if [[ "$ENGRAM_MODE" == "ram" ]]; then
    EXTRA_ARGS+=(--engram-config '{"cpu_offload":false,"disk_offload":false}')
  elif [[ "$ENGRAM_MODE" == "disk" ]]; then
    EXTRA_ARGS+=(--engram-config '{"disk_offload":true}')
  fi
  if [[ -n "$ATTN_BACKEND" ]]; then
    EXTRA_ARGS+=(--attention-backend "$ATTN_BACKEND")
  fi

  if [[ "$SPEC_METHOD" == "dflash" && "$SPEC_K" -gt 0 ]]; then
    SPEC_JSON="\"method\":\"dflash\",\"model\":\"${DFLASH_DIR}\",\"num_speculative_tokens\":${SPEC_K},\"draft_tensor_parallel_size\":${DRAFT_TP}"
    if [[ "$PROB_DRAFT" -eq 1 ]]; then
      SPEC_JSON="${SPEC_JSON},\"draft_sample_method\":\"probabilistic\""
    fi
    if [[ "$ADAPTIVE_VERIFY" -eq 1 ]]; then
      SPEC_JSON="${SPEC_JSON},\"enable_adaptive_verification\":true"
    fi
    if [[ -n "$DRAFT_KV" ]]; then
      SPEC_JSON="${SPEC_JSON},\"kv_cache_dtype\":\"${DRAFT_KV}\""
    fi
    EXTRA_ARGS+=(--speculative-config "{${SPEC_JSON}}" --hf-overrides '{"aux_hidden_state":"hc_mix"}')
  elif [[ "$SPEC_METHOD" == "mtp" && "$SPEC_K" -gt 0 ]]; then
    EXTRA_ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${SPEC_K},\"index_share_for_mtp_iteration\":true}")
  fi

  if [[ "$DP_SIZE" -gt 1 ]]; then
    EXTRA_ARGS+=(
      --data-parallel-size "$DP_SIZE"
      --data-parallel-address "$REPLICA_HEAD_ADDR"
      --data-parallel-rpc-port 29552
    )
  fi
  if [[ "$NODES_PER_REPLICA" -gt 1 ]]; then
    EXTRA_ARGS+=(
      --tensor-parallel-size "$TP_SIZE"
      --nnodes "$NODES_PER_REPLICA"
      --node-rank "$LOCAL_RANK"
      --master-addr "$GROUP_MASTER_ADDR"
      --master-port "$MASTER_PORT"
      --distributed-executor-backend mp
    )
  fi
  if [[ "$TP_SIZE" -gt 1 && "$USE_ROCE_ONESHOT" -eq 1 ]]; then
    EXTRA_ENV+=(
      -e B12X_ROCE_ENABLE=1
      -e B12X_ROCE_ALLGATHER=1
      -e "B12X_ROCE_HCA=${ROCE_HCA}"
      -e B12X_ROCE_TRAFFIC_CLASS=106
      -e B12X_ROCE_MAX_BYTES=2097152
      -e B12X_ROCE_MAX_GATHER_BYTES=16777216
      -e B12X_ROCE_PROXY_CPU=19
      -e B12X_WORKER_CPUS=5,6,7,8,9,15,16,17,18
    )
  fi

  if [[ "$ROLE" == "head" ]]; then
    EXTRA_ARGS+=(--host 0.0.0.0 --port "$SERVE_PORT")
  else
    EXTRA_ARGS+=(--headless)
  fi

  CMD=(
    docker run -d --name qwen4-vllm
    --network host --ipc host --gpus all
    --cpuset-cpus="5-9,15-19"
    --memory="$CONTAINER_MEM_LIMIT" --memory-swap="$CONTAINER_MEM_LIMIT"
    --device /dev/infiniband:/dev/infiniband:rwm
    --cap-add IPC_LOCK
    --ulimit core=0 --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 --ulimit nofile=1048576:1048576
    --security-opt seccomp=unconfined --security-opt label=disable
    -v "${MODELS_HOST_DIR}:/models:ro"
    -v "${CACHE_HOST_DIR}:/cache"
    -e "VLLM_HOST_IP=${ip}"
    -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
    -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=900
    -e VLLM_ENGINE_READY_TIMEOUT_S=3600
    -e VLLM_NO_USAGE_STATS=1
    -e DO_NOT_TRACK=1
    -e HF_HUB_OFFLINE=1
    -e TRANSFORMERS_OFFLINE=1
    -e SAFETENSORS_FAST_GPU=1
    -e CUDA_DEVICE_MAX_CONNECTIONS=32
    -e PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6
    -e MALLOC_ARENA_MAX=2
    -e MALLOC_MMAP_THRESHOLD_=1048576
    -e OMP_NUM_THREADS=1
    -e NCCL_NET=IB
    -e NCCL_NET_PLUGIN=none
    -e NCCL_IB_DISABLE=0
    -e "NCCL_IB_HCA==${ROCE_HCA}"
    -e "NCCL_SOCKET_IFNAME==${NCCL_IFNAME}"
    -e "GLOO_SOCKET_IFNAME=${NCCL_IFNAME}"
    -e "TP_SOCKET_IFNAME=${NCCL_IFNAME}"
    -e NCCL_IB_ROCE_VERSION_NUM=2
    -e NCCL_IB_GID_INDEX=3
    -e NCCL_IB_TC=106
    -e NCCL_IB_MERGE_NICS=1
    -e NCCL_IB_SUBNET_AWARE_ROUTING=1
    -e NCCL_CROSS_NIC=1
    -e NCCL_CUMEM_ENABLE=0
    -e NCCL_P2P_DISABLE=1
    -e NCCL_SHM_DISABLE=1
    -e NCCL_IB_ADDR_FAMILY=AF_INET
    -e NCCL_COLLNET_ENABLE=0
    -e NCCL_NVLS_ENABLE=0
    -e NCCL_MNNVL_ENABLE=0
    -e NCCL_GIN_ENABLE=0
    -e NCCL_RMA_DISABLE=1
    -e NCCL_PAT_ENABLE=0
    -e NCCL_IGNORE_CPU_AFFINITY=1
    -e "NCCL_PROTO=^LL128"
    -e NCCL_BUFFSIZE=2097152
    -e NCCL_DEBUG=WARN
    -e NCCL_DEBUG_SUBSYS=INIT
    -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1
    "${EXTRA_ENV[@]}"
    --entrypoint vllm
    "$IMAGE"
    serve "$MODEL_DIR"
    --served-model-name "$SERVED_NAME"
    --max-model-len "${MAX_MODEL_LEN}"
    --max-num-seqs "${MAX_NUM_SEQS}"
    --max-num-batched-tokens "${MAX_BATCHED_TOKENS}"
    --gpu-memory-utilization "${GMU}"
    "${EXTRA_ARGS[@]}"
    "${EXTRA_VLLM_ARGS[@]}"
  )

  REMOTE_CMD=$(printf "%q " "${CMD[@]}")
  echo "Launching Qwen4 rank=$i on $host ($ip, $ROLE, dp=$DP_SIZE, tp=$TP_SIZE, spec=${SPEC_METHOD}:${SPEC_K}, engram=$ENGRAM_MODE)..."
  (for _try in 1 2 3; do ssh -n -o BatchMode=yes -o ConnectTimeout=8 "${SSH_USER}@${ip}" "$REMOTE_CMD" && break || sleep 1; done) &
  sleep 0.15
done
wait
echo "All ${TOTAL_NODES} Qwen4 containers started (dp=${DP_SIZE}, tp=${TP_SIZE})."

if [[ "$REPLICAS" -gt 1 ]]; then
  BACKENDS_CSV=""
  NODES_PER_REPLICA=$((DP_SIZE * TP_SIZE))
  for ((r=0; r<REPLICAS; r++)); do
    IFS=: read -r _rr _rh rip <<< "${ALL_NODES[$((r * NODES_PER_REPLICA))]}"
    BACKENDS_CSV="${BACKENDS_CSV:+$BACKENDS_CSV,}${rip}:8001"
  done
  echo "Starting qwen4-proxy load balancer on ${HEAD_ADDR}:8000 -> ${BACKENDS_CSV}..."
  docker run -d --name qwen4-proxy --network host --cpuset-cpus="0-4"     -v "${SCRIPT_DIR}/scaleout_proxy.py:/scaleout_proxy.py:ro"     --entrypoint python3 "$IMAGE" /scaleout_proxy.py 8000 "$BACKENDS_CSV"
fi
