# `spark-qwen4` — High-Speed `Qwen 4 35B-A3B NVFP4 + DFlash-2` on `1×`, `2×`, and `8×` NVIDIA DGX Sparks (`GB10`, `SM 12.1`)

Turnkey, **lossless**, **multimodal** OpenAI-compatible serving recipe for **[`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** across **1×, 2×, 4×, and 8× NVIDIA DGX Sparks** (`aarch64` Grace-Blackwell `GB10`, `SM 12.1`, 128 GB unified LPDDR5X, dual-rail ConnectX-7 200GbE RoCEv2).

Built directly on upstream `vllm/vllm-openai:nightly` (`arm64`) with **Cortex-X925-pinned `RoCEnante` dual-rail 1-shot RDMA**, **batch-sharded local vocabulary sampling (`compute_logits_local`)**, **`aux_hidden_state="hc_mix"` `DFlash-2` (`k=7`) block speculation**, **coupled Gumbel-max probabilistic drafting**, and **GPU-sharded `20.5 GB` Engram PLE in RAM**.

### Headline Results (Lossless Weights, Full Multimodal Vision + `json_schema` + Tool Calling + `presence_penalty`)

- **8× Spark (`TP=8 + DFlash-2 k=7`):** **`243.7 tok/s`** 16-prompt suite mean (**`240.3 tok/s` cold first pass**, **`16/16 PASS`**) — **`446.5 tok/s` JSON** (`463.8` peak), **`349.6 tok/s` Math**, **`346.6 tok/s` Code**, **`346.9 tok/s` Thinking-On** (`440.6` Math peak), **`1.053 s` cold ~8.5K TTFT**, **`89.37 s` cold `524K`-token (`512K`) TTFT** (`5,868 tok/s` prefill + **`273.5–289.1 tok/s` decode at `524K` depth** + `100%` needle pass), and **`14,629,877` `FP8` KV tokens (`13.95×` @ `1M` native context)**.
- **8× Spark (`4× TP=2` Zero-KV-Replication Scale-Out):** **`22,952,160` `FP8` KV tokens**, **`2,715.8 tok/s`** at `C=64` code (**`1,985.2 tok/s`** at `C=32`), and **`1,525.5 tok/s`** at `C=64` prose (**`1,046.8 tok/s`** at `C=32`) with **`0` errors**.
- **2× Spark (`TP=2 + DFlash-2 k=7`):** **`145.6 tok/s`** 16-prompt suite mean (**`16/16 PASS`**, Code `208.5`, Math `201.2`, JSON `258.3` / `268.4` peak) + **`5,738,040` `FP8` KV tokens** with Engram PLE in GPU RAM — beating even 1-Spark TensorFold's lossy MXFP8 `fast-plus` (`125.4 tok/s`) in every category while keeping lossless weights and native vision.
- **1× Spark (`TP=1 + DFlash-2 k=7`, Engram SSD):** **`92.0 tok/s`** cold 16-prompt suite mean (**`16/16 PASS`**, Code `130.7`, Math `130.2`, JSON `168.9` / `175.1` peak) and **`1.347 s` cold ~9K TTFT** — **+76.0% faster** than published 1-Spark vLLM NVFP4 + `MTP=1` (`52.3 tok/s`) while retaining full multimodal vision and `presence_penalty`.
- **Quality & Vision Gate (Lossless):** **`49/50` (`98%`) on `GSM8K-50` in `8.69 s`**, **`262/400`** on the 400-item one-shot arithmetic probe (vs `245` stock vLLM, `237` TF lossless, `206` TF `fast-plus`), **`17/17` functional checks**, **`12/12` long-context needle (`32K` to `524K`)**, and **`300.4 tok/s` native multimodal invoice OCR**.

---

## At-a-Glance Community Comparison (`Qwen 4 35B-A3B` on DGX Spark)

Community 1-Spark reference numbers from [`tonyd2wild/Qwen4-35B-A3B-DGX-Spark`](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark) and [`drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark`](https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark), evaluated with the **exact same frozen 16-prompt `suite.json`, `ab_bench.py`, `perf.py`, and `arith.py` harnesses**:

| Metric | 1× Spark vLLM NVFP4 (`MTP=1`) | 1× Spark SGLang (`DFlash2`) | 1× Spark TensorFold `lossless` | 1× Spark TensorFold `fast-plus` *(lossy MXFP8)* | **Ours: 1× Spark (`TP=1 + DFlash2`)** | **Ours: 2× Spark (`TP=2 + DFlash2`)** | **Ours: 8× Spark (`TP=8 + DFlash2`)** | **Ours: 8× Spark (`4× TP=2` Scale-Out)** |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Weights / Lossless?** | NVFP4 (Lossless) | NVFP4 (Lossless) | NVFP4 (Lossless) | NVFP4 + 563 MXFP8 *(Lossy)* | **NVFP4 (Lossless)** | **NVFP4 (Lossless)** | **NVFP4 (Lossless)** | **NVFP4 (Lossless)** |
| **Engram (`20.5 GB` PLE)** | SSD (`disk_offload`) | SSD (`file`) | Warm Page Cache | Warm Page Cache | **SSD (`disk_offload`)** | **GPU RAM (`TP=2` sharded)** | **GPU RAM (`TP=8` sharded)** | **GPU RAM (`TP=2` sharded)** |
| **Multimodal Vision (`image_url`)** | Yes | Yes | **No** (`vision: false`) | **No** (`vision: false`) | **Yes** | **Yes** | **Yes (`300.4 tok/s` OCR)** | **Yes** |
| **`presence_penalty` Support** | Yes | Yes | **No** (`HTTP 400`) | **No** (`HTTP 400`) | **Yes** | **Yes** | **Yes** | **Yes** |
| **16-Prompt Suite Mean (`greedy`)** | `52.3 tok/s` | — | `96.7 tok/s` | `125.4 tok/s` | **`92.0 tok/s`** | **`145.6 tok/s`** | **`243.7 tok/s`** *(240.3 cold)* | **`145.6 tok/s` / replica** |
| **16-Prompt Weighted Total** | — | — | `74.4 tok/s` | `99.9 tok/s` | **`65.2 tok/s`** | **`110.5 tok/s`** | **`175.4 tok/s`** | **`110.5 tok/s` / replica** |
| **16-Prompt Gate (`json_schema` ON)** | `16/16` | — | `16/16` | `16/16` | **`16/16`** | **`16/16`** | **`16/16` (x3)** | **`16/16`** |
| **Thinking-On (`effort=high`, 5 prompts)** | — | — | `143.0 tok/s` | `177.7 tok/s` | — | — | **`346.9 tok/s`** *(440.6 math)* | — |
| **`ab_bench.py` (`1` / `4` streams, tok/s)** | `48.1 / 140.9` | `49.1 / 115.6` | `59.7 / 146.6` | `78.2 / 166.4` | **`45.7 / 109.2`** | **`73.7 / 163.7`** | **`118.4 / 275.8`** | **`286.1` (`C=4` `perf.py`)** |
| **`ab_bench.py` Short / Cold ~9K TTFT** | `0.109s / 1.793s` | `0.116s / 2.151s` | `0.160s / 1.950s` | `0.073s / 2.341s` | **`0.113s / 1.347s`** | **`0.069s / 1.713s`** *(1.25s warm)* | **`0.047s / 1.552s`** *(1.05s `perf.py`)* | **`0.069s / 1.713s`** |
| **`perf.py` Multi-User (`C=8 / 32 / 64`)** | — | — | `188.1 / — / —` | `223.3 / — / —` | — | — | **`410.3 / 638.9 / —`** | **`437.5 / 1,046.8 / 1,525.5` (prose)**<br>**`— / 1,985.2 / 2,715.8` (code)** |
| **One-Shot Arithmetic (`arith400`, no-think)** | `245/400` | — | `237/400` | `206/400` *(-39 pts)* | **`262/400`** *(same weights)* | **`262/400`** *(same weights)* | **`262/400` (`65 s`)** | **`262/400`** |
| **`GSM8K-50` / Functional Checks** | — | — | — | — | — | — | **`49/50` (`8.69 s`) / `17/17`** | **`49/50` / `17/17`** |
| **Shared `FP8` KV Cache Capacity** | `3,577,711` | `858,816` | `8 × 262K` *(fixed)* | `8 × 262K` *(fixed)* | **`2,162,436`** *(`gmu=0.65`)* | **`5,738,040`** *(`21.9× @ 256K`)* | **`11,273,942`** *(`256K`, `0.78`)*<br>**`14,629,877`** *(`1M`, `0.82`)* | **`22,952,160`** *(`87.6× @ 256K`)* |
| **Weight Load Time** | `34–45 s` | `200–230 s` | `~30 s` | `~30 s` | **`14.0 s`** | **`13.5 s`** | **`12.4 s`** | **`13.5 s`** |

---

## Frozen 16-Prompt Suite Breakdown by Category (`tok/s`)

Exact same 16 frozen prompts (`scripts/qwen4_suite.json`), `reasoning_effort="none"`, `262,144` context, single stream, `--rf` (`response_format: json_schema` enforced on JSON prompts):

| Prompt Category | 1× Spark vLLM NVFP4 (`MTP=1`) | 1× Spark keys TF (`65K`) | 1× Spark TF `lossless` | 1× Spark TF `head` | 1× Spark TF `fast-plus` *(lossy)* | **Ours: 1× Spark (`TP=1`, Cold)** | **Ours: 2× Spark (`TP=2`, Cold)** | **Ours: 8× Spark (`TP=8`, Cold)** | **Ours: 8× Spark (`TP=8`, 3-Run Median)** | **Ours: 8× Spark (`TP=8`, Sampled `T=0.7`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Code** | `56.4` | `120.0` | `128.3` | `138.8` | `171.8` | **`130.7`** *(143.3 Py)* | **`208.5`** *(211.4 Py)* | **`327.2`** *(367.6 Rs)* | **`346.6`** *(363.6 Rs)* | **`364.5`** *(404.8 Rs)* |
| **Math** | `55.4` | `132.6` | `143.7` | `145.3` | `186.2` | **`130.2`** | **`201.2`** | **`349.8`** *(374.6)* | **`349.6`** *(373.3)* | **`343.8`** |
| **Prose** | `49.2` | `55.4` | `58.9` | `63.4` | `83.7` | **`49.4`** | **`85.6`** | **`138.8`** | **`136.6`** | **`126.2`** |
| **Structured** | `50.0` | `63.8` | `67.8` | `74.4` | `87.6` | **`57.6`** | **`94.8`** | **`151.7`** | **`148.8`** | **`147.4`** |
| **Narrative** | `45.7` | `51.0` | `52.8` | `55.1` | `70.7` | **`44.7`** | **`75.1`** | **`120.2`** | **`119.7`** | **`108.9`** |
| **JSON (`json_schema`)** | `57.2` | `148.2` | `157.2` | `148.1` | `185.5` | **`168.9`** *(175.1)* | **`258.3`** *(268.4)* | **`441.6`** *(458.6)* | **`446.5`** *(463.8)* | **`440.9`** *(459.0)* |
| **Chat** | `51.9` | `64.4` | `68.4` | `71.1` | `93.8` | **`62.7`** | **`95.8`** | **`152.9`** | **`158.3`** *(171.4)* | **`157.4`** |
| **Mean, `tok/s`** | `52.3` | `90.8` | `96.7` | `99.5` | `125.4` | **`92.03`** | **`145.59`** | **`240.32`** | **`243.72`** | **`241.30`** |
| **Weighted Total, `tok/s`** | — | `70.6` | `74.4` | `79.6` | `99.9` | **`65.20`** | **`110.45`** | **`175.36`** | **`175.42`** | **`168.05`** |
| **Suite Gate** | `16/16` | `16/16` | `16/16` | `16/16` | `16/16` | **`16/16`** | **`16/16`** | **`16/16`** | **`16/16`** | **`15/16`** |

---

## Controlled Cold Long-Context (`245` → `524,382` Tokens) & Needle Sweep (`TP=8 + DFlash-2 k=7`)

Host Linux page cache dropped (`sync; echo 3 > /proc/sys/vm/drop_caches`) and unique nonces prepended before every measurement so prefix caching cannot mask true cold prefill speed:

| Target Context | Actual Prompt Tokens | Cold TTFT (`s`) | Cold Prefill (`tok/s`) | Needle Retrieval | Decode Speed at Depth |
|---:|---:|---:|---:|---|---|
| `200` | `245` | **`0.096 s`** *(warm `0.033–0.047 s`)* | `2,552.1 tok/s` | — | `243.7 tok/s` suite mean |
| `2K` | `1,925` | **`0.346 s`** | `5,563.6 tok/s` | — | — |
| `9K` | `8,451` | **`1.053 s`** | **`8,025.6 tok/s`** | — | — |
| `32K` | `29,887` | **`3.674 s`** | **`8,130.4 tok/s`** | **`3/3 PASS`** | — |
| `128K` | `119,333` | **`15.194 s`** | **`7,852.8 tok/s`** | **`3/3 PASS`** | — |
| `230K` | `214,359` | **`29.810 s`** | **`7,191.3 tok/s`** | **`3/3 PASS`** | — |
| **`512K` (`1M` mode)** | **`524,382`** | **`89.369 s`** | **`5,867.6 tok/s`** | **`PASS` (`BLUE-OTTER-200B-91`, room `742`)** | **`273.5–289.1 tok/s` (code)** / **`116.7 tok/s` (prose)** |

---

## Multi-User Concurrency Scaling (`C=1` → `C=64`, `0` Errors)

| Concurrent Users | 1× Spark TF `lossless` *(prose)* | 1× Spark TF `fast-plus` *(prose)* | **Ours: 8× Spark `TP=8` *(prose, `perf.py`)*** | **Ours: 8× Spark `4× TP=2` *(prose, `perf.py`)*** | **Ours: 8× Spark `4× TP=2` *(code, `512` out)*** |
|---:|---:|---:|---:|---:|---:|
| **`1`** | `57.0` | `75.1` | **`122.5 tok/s`** | `~74 tok/s` | `~209 tok/s` |
| **`2`** | `89.4` | `111.6` | **`195.6 tok/s`** | — | — |
| **`4`** | `138.9` | `160.1` | **`293.3 tok/s`** | **`286.1 tok/s`** | — |
| **`8`** | `188.1` | `223.3` | **`410.3 tok/s`** | **`437.5 tok/s`** | — |
| **`16`** | — | — | **`535.8 tok/s`** | **`688.8 tok/s`** | **`1,155.9 tok/s`** *(`0.104s` TTFT)* |
| **`32`** | — | — | **`638.9 tok/s`** | **`1,046.8 tok/s`** | **`1,985.2 tok/s`** *(`0.172s` TTFT)* |
| **`64`** | — | — | — | **`1,525.5 tok/s`** *(`0` err)* | **`2,715.8 tok/s`** *(`0.235s` TTFT, `0` err)* |

---

## Quick Start (`1×`, `2×`, `4×`, or `8×` DGX Sparks)

### 1. Configure Nodes & Download Weights

```bash
git clone https://github.com/ericlewis/spark-qwen4.git
cd spark-qwen4

cp scripts/nodes.conf.example scripts/nodes.conf
# Edit scripts/nodes.conf with your SSH_USER, MODELS_HOST_DIR, and Spark RoCE IPs (1 to 8 entries)

# Downloads RadixArk/Qwen4-35B-A3B-NVFP4 (~43.7 GiB) + RadixArk/Qwen4-35B-A3B-Dflash2 (~0.74 GiB)
# and syncs across worker Sparks listed in scripts/nodes.conf
./scripts/download_weights.sh
```

### 2. Build Patched `SM 12.1` Container Image

```bash
# Builds spark-qwen4:sm121-v1 (including prebuilt -O3 -mcpu=native RoCEnante RDMA proxy)
# Pass node count as 2nd arg (e.g. `./scripts/build_all8.sh spark-qwen4:sm121-v1 1` for 1 Spark)
./scripts/build_all8.sh spark-qwen4:sm121-v1
```

### 3. Launch Your Preset

#### Preset A — `8×` DGX Spark Single-User Latency & Long-Context Champion (`TP=8`, `243.7 tok/s` mean / `463.8 tok/s` peak)
```bash
# Standard 256K mode (11.27M FP8 KV tokens):
./scripts/launch_qwen4.sh \
  --tp 8 --draft-tp 8 \
  --spec-method dflash --spec-k 7 --prob-draft \
  --engram ram --max-model-len 262144 --gmu 0.78 --max-num-seqs 32
./scripts/wait_ready.sh 600 8

# Native 1M context mode (14.63M FP8 KV tokens = 13.95x @ 1,048,576 tokens, 89.4s 512K prefill):
./scripts/launch_qwen4.sh \
  --tp 8 --draft-tp 8 \
  --spec-method dflash --spec-k 7 --prob-draft \
  --engram ram --max-model-len 1048576 --gmu 0.82 --max-num-seqs 16
./scripts/wait_ready.sh 600 8
```

#### Preset B — `8×` DGX Spark Multi-User Scale-Out & Max-KV Champion (`4× TP=2`, `22.95M` KV tokens, `2,716 tok/s` @ `C=64`)
```bash
./scripts/launch_qwen4.sh \
  --replicas 4 --tp 2 --draft-tp 2 \
  --spec-method dflash --spec-k 7 --prob-draft \
  --engram ram --max-model-len 262144 --gmu 0.80 --max-num-seqs 32
./scripts/wait_ready.sh 600 8
```

#### Preset C — `2×` DGX Spark Sweet-Spot (`TP=2`, `145.6 tok/s` mean, `5.74M` KV tokens, Engram in GPU RAM)
```bash
./scripts/launch_qwen4.sh \
  --tp 2 --draft-tp 2 \
  --spec-method dflash --spec-k 7 --prob-draft \
  --engram ram --max-model-len 262144 --gmu 0.80 --max-num-seqs 32
./scripts/wait_ready.sh 600 2
```

#### Preset D — `1×` DGX Spark Single-Node (`TP=1`, `92.0 tok/s` mean, `1.35s` cold ~9K TTFT, Engram on SSD)
```bash
./scripts/launch_qwen4.sh \
  --tp 1 --draft-tp 1 \
  --spec-method dflash --spec-k 7 --prob-draft \
  --engram disk --max-model-len 262144 --gmu 0.65 --max-num-seqs 16
./scripts/wait_ready.sh 420 1
```

---

## Reproducing Benchmarks

```bash
# 1. Frozen 16-prompt suite (greedy + json_schema enforced, 3-run median)
python3 scripts/run_suite.py http://127.0.0.1:8000 qwen4-35b-a3b-nvfp4 my_run greedy --runs 3 --effort none --rf

# 2. Thinking-on suite (5 prompts, effort=high)
python3 scripts/run_suite.py http://127.0.0.1:8000 qwen4-35b-a3b-nvfp4 my_think greedy --effort high --max-tokens 3072 \
  --ids code_py,math_shop,math_train,json_order,tool_weather --tag think

# 3. GSM8K-50 + 17 functional API checks
python3 scripts/eval_suite.py --url http://127.0.0.1:8000/v1/chat/completions --model qwen4-35b-a3b-nvfp4 --only gsm8k --out results/my_gsm8k.json
python3 scripts/eval_suite.py --url http://127.0.0.1:8000/v1/chat/completions --model qwen4-35b-a3b-nvfp4 --only functional --out results/my_func.json

# 4. Controlled ~512K-token cold prefill + needle + 512K-depth decode (requires --max-model-len 1048576)
python3 scripts/bench_512k.py http://127.0.0.1:8000 qwen4-35b-a3b-nvfp4 results/my_512k.json
```

See [`docs/SM121_QWEN4_PATCHES.md`](docs/SM121_QWEN4_PATCHES.md) for a deep dive into the `aux_hidden_state="hc_mix"` `DFlash-2` Hyper-Connection tap discovery, `RoCEnante` dual-rail 1-shot RDMA on Cortex-X925, batch-sharded local sampling (`compute_logits_local`), and GB10 unified-memory safety rails (`--memory=116g --memory-swap=116g`, `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6`).

---

## License & Attribution

Code, patches, and benchmark scripts in this repository are licensed under **Apache-2.0** ([`LICENSE`](LICENSE)). See [`NOTICE`](NOTICE) for full upstream attributions (`Qwen/Alibaba`, `vLLM`, `RadixArk`, `DFlash`/`Inco AI`, `FlashInfer`, `@tonyd2wild`, and `@u1tra_instinct`). No model weights are redistributed.
