# GB10 (`SM 12.1`) & Dual-Rail 200GbE RoCEv2 Optimization Notes for `Qwen 4 35B-A3B`

## 1. Critical `DFlash-2` Hyper-Connection Tap Discovery (`aux_hidden_state: "hc_mix"`)

`Qwen 4 35B-A3B` uses `hc_count = 4` Hyper-Connection residual streams across 40 hybrid layers (`3:1` Gated DeltaNet linear attention + QSA FP8-indexed sparse attention). `RadixArk/Qwen4-35B-A3B-Dflash2` taps 5 target layers (`target_layer_ids = [19, 23, 27, 31, 35]`, concatenated to `5 × 2048 = 10,240` dims before `fc.weight`).

`vLLM`'s `Qwen4ExpModel` supports two Hyper-Connection auxiliary reduction modes:
- `"hc_mean"`: arithmetic mean across the 4 streams at the end of layer `L`.
- `"hc_mix"`: the next layer's mixed Hyper-Connection read-out row (`attn_hc.mix(hidden_states)` `block_input` at layer `L + 1`, matching `TF_FLASHNEXT_TAP = 6` / `Mode.mixed`).

`RadixArk/Qwen4-35B-A3B-Dflash2` was trained on **`"hc_mix"`**:
- With `"hc_mean"`, `DFlash-2` (`k=7`) accepts only `~2.21` tokens/round (`149.18 tok/s` cold mean on `TP=8`).
- Switching `--hf-overrides '{"aux_hidden_state":"hc_mix"}'` raises `DFlash-2` acceptance to `3.6–6.0+` tokens/round, jumping `TP=8` cold 16-prompt mean to **`240.32 tok/s`** (`3x` median **`243.72 tok/s`**, `json_schema` peak **`463.77 tok/s`**, `16/16 PASS`) with zero weight changes!

## 2. Eliminating the 1-Spark Engram RAM-vs-SSD Trade-Off on `2×`–`8×` Sparks

`Qwen 4 35B-A3B` includes a `20.5 GB` FP8 PLE ("Engram") n-gram embedding table:
- On **1× DGX Spark (`TP=1`)**, keeping the table in RAM consumes `~32+ GiB` and squeezes KV cache below `600K` tokens, forcing `--engram-config '{"disk_offload":true}'` (`--engram disk` in `launch_qwen4.sh`, which still hits **`92.03 tok/s` mean** and **`1.347 s` cold ~9K TTFT** with `DFlash-2`).
- On **2× to 8× DGX Sparks (`TP=2..8`)**, passing `--engram-config '{"cpu_offload":false,"disk_offload":false}'` (`--engram ram`) shards `Qwen4ExpPLEDeviceEmbedding` across all TP ranks in GPU memory (`~9.6 GiB/Spark` on `TP=2`, **`~2.4 GiB/Spark` on `TP=8`**). Total consumed memory on `TP=8` (target NVFP4 + BF16 trunk + `DFlash-2` drafter + Engram PLE in GPU RAM) is only **`9.8–10.0 GiB/Spark`**, leaving **`11.27M` (`256K` mode, `gmu=0.78`) to `14.63M` (`1M` mode, `gmu=0.82`) `FP8` KV tokens**!

## 3. Container Patches Applied in `Dockerfile`

1. **`patches/apply_b12x_roce_comm.py` (`RoCEnante` Dual-Rail 1-Shot RDMA on Cortex-X925):**
   - Wires `b12x` dual-rail `ibverbs` 1-shot RDMA (`rocep1s0f1,roceP2p1s0f1`, traffic class `106`) into vLLM's `CudaCommunicator` for latency-critical TP `AllReduce` (`<= 2 MiB`) and `AllGather` (`<= 16 MiB`).
   - Compiles the C++ RDMA polling proxy ahead-of-time with `-O3 -mcpu=native`, pins the proxy thread to Cortex-X925 `CPU 19` with zero `usleep` backoff, and pins worker threads to the remaining 9 Cortex-X925 performance cores (`CPUs 5–9, 15–18`).
2. **`patches/apply_sm121_qwen4.py`:**
   - **`Patch Q1` (`Qwen4ExpForCausalLM.compute_logits_local`):** Implements `skip_gather=True` local vocabulary logits so vLLM's batch-sharded sampler avoids gathering full `[B*(k+1), 248320]` logit tensors across RoCE on every speculative verification step.
   - **`Patch Q3` (`prompt_logprob.py` `CHUNK_SIZE = 1024 -> 128`):** Caps transient `[CHUNK, 248320]` FP32 allocations on GB10 unified memory.
   - **`Patch Q4` (Upstream `vllm-project/vllm#79167`):** Ensures `reconfigure_for_independent_dp_rank()` updates both `parallel_config` and `speculative_config.draft_parallel_config` across multi-node `DP × TP` topologies.

## 4. Two Complementary 8-Spark Topologies

Because `Qwen 4 35B-A3B` has `num_key_value_heads = 2`:
- **`TP=8 + draft-tp=8` (Single-User Latency & `512K–1M` Long-Context Champion):** Streams all BF16 dense projections, `lm_head`, Hyper-Connections, routed experts, Engram PLE, and `DFlash-2` across 8 LPDDR5X controllers (`~2 TB/s` aggregate bandwidth) — delivering **`243.72 tok/s`** 16-prompt mean (`463.8 tok/s` JSON, `440.6 tok/s` thinking math), **`89.37 s` cold `524K`-token prefill** (`273.5–289.1 tok/s` decode at `524K` depth!), and **`14.63M` `FP8` KV tokens** at `1,048,576` native context.
- **`4× TP=2` Scale-Out (`--replicas 4 --tp 2 --draft-tp 2`, Multi-User `C=16..64` & Max-KV Champion):** Runs 4 independent `TP=2` pairs (zero KV-head replication across all 8 Sparks = **`22,952,160` `FP8` KV tokens**) behind a zero-buffering async least-inflight load balancer pinned to efficiency cores `0–4`, delivering **`2,715.8 tok/s`** (`C=64` code) and **`1,525.5 tok/s`** (`C=64` prose) with `0` errors.
