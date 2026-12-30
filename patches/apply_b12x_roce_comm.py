#!/usr/bin/env python3
"""Wire b12x.comm.roce (RoCEnante dual-rail 200GbE 1-shot RDMA AllReduce + AllGather)
into vLLM CudaCommunicator behind B12X_ROCE_ENABLE=1, with GB10 Cortex-X925 core pinning."""
from pathlib import Path

SITE = Path("/usr/local/lib/python3.14/dist-packages/vllm")
FI_ROCE = Path("/usr/local/lib/python3.14/dist-packages/flashinfer/experimental/b12x/comm/roce")


def patch_path(p: Path, label: str, replacements: list[tuple[str, str]]) -> None:
    txt = p.read_text()
    for old, new in replacements:
        assert old in txt, f"Target not found in {label}:\n{old[:200]}"
        assert txt.count(old) == 1, f"Target matched {txt.count(old)} times in {label}:\n{old[:200]}"
        txt = txt.replace(old, new)
    p.write_text(txt)
    print(f"Patched {label} ({len(replacements)} hunks)")


# A. Compile _roce_proxy.c with -O3
patch_path(
    FI_ROCE / "_proxy.py",
    "b12x/comm/roce/_proxy.py",
    [
        ('        "-O2",', '        "-O3",'),
    ],
)

# B. Pin RDMA proxy thread to dedicated 3.90 GHz Cortex-X925 core (CPU 19 by default)
#    and keep proxy spinning across speculative draft windows (200M polls ~ 200 ms).
patch_path(
    FI_ROCE / "_roce_proxy.c",
    "b12x/comm/roce/_roce_proxy.c",
    [
        (
            "#define ROCE_IDLE_SPINS 20000000",
            "#define ROCE_IDLE_SPINS 200000000",
        ),
        (
            "static void* proxy_main(void* arg) {\n  roce_ctx_t* c = (roce_ctx_t*)arg;",
            """static void* proxy_main(void* arg) {
  roce_ctx_t* c = (roce_ctx_t*)arg;
  const char* env_cpu = getenv("B12X_ROCE_PROXY_CPU");
  int pin_cpu = (env_cpu && env_cpu[0]) ? atoi(env_cpu) : 19;
  if (pin_cpu >= 0) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(pin_cpu, &cpuset);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);
  }""",
        ),
    ],
)

# C. Wire RoCEnante into vLLM CudaCommunicator + pin Worker_TP* to X925 cores {5..9, 15..18}
patch_path(
    SITE / "distributed/device_communicators/cuda_communicator.py",
    "distributed/device_communicators/cuda_communicator.py",
    [
        (
            "import torch\n",
            "import os\nimport torch\n",
        ),
        (
            """        self.use_aiter_ag_rs: bool = False
        self.use_aiter_tp_all_gather: bool = False""",
            """        self.use_aiter_ag_rs: bool = False
        self.use_aiter_tp_all_gather: bool = False
        self.roce_ar_comm = None
        self.roce_prepared = None
        self.use_roce_allgather: bool = False
        if (
            unique_name.split(":")[0] == "tp"
            and self.world_size > 1
            and os.environ.get("B12X_ROCE_ENABLE", "0") == "1"
            and not envs.VLLM_BATCH_INVARIANT
        ):
            try:
                from flashinfer.experimental.b12x.comm.roce import _allgather_cute
                from flashinfer.experimental.b12x.comm.roce._oneshot_cute import (
                    get_launcher as _roce_get_launcher,
                )
                from flashinfer.experimental.b12x.comm.roce._preparation import (
                    _PreparedRoce,
                )
                from flashinfer.experimental.b12x.comm.roce.roce_oneshot import (
                    SUPPORTED_DTYPES as _ROCE_DTYPES,
                    RoceOneshotAllReduce,
                    is_supported as _roce_is_supported,
                )

                if _roce_is_supported(self.device):
                    worker_cpus_raw = os.environ.get("B12X_WORKER_CPUS", "5,6,7,8,9,15,16,17,18")
                    if worker_cpus_raw:
                        try:
                            os.sched_setaffinity(0, {int(x) for x in worker_cpus_raw.split(",") if x.strip()})
                        except OSError:
                            pass
                    max_ar = int(os.environ.get("B12X_ROCE_MAX_BYTES", str(2 * 1024 * 1024)))
                    max_ag = int(os.environ.get("B12X_ROCE_MAX_GATHER_BYTES", str(16 * 1024 * 1024)))
                    rt = RoceOneshotAllReduce(
                        exchange_group=self.cpu_group,
                        device=self.device,
                        max_size=max_ar,
                        max_gather_bytes=max_ag,
                    )
                    rt._prepare_resources(_ROCE_DTYPES, padded_gather=True)
                    self.roce_prepared = _PreparedRoce(
                        rt,
                        {dt: _roce_get_launcher(*rt._launcher_key(dt)) for dt in _ROCE_DTYPES},
                        _allgather_cute.get_launcher(*rt._gather_launcher_key()),
                    )
                    self.roce_ar_comm = rt
                    self.use_roce_allgather = os.environ.get("B12X_ROCE_ALLGATHER", "1") == "1"
                    logger.info(
                        "Enabled b12x RoCEnante 1-shot RoCE for %s (world=%d, rails=%d, hcas=%s, max_ar=%d, max_ag=%d, ag=%s, proxy_cpu=%s)",
                        unique_name,
                        rt.world_size,
                        rt.rail_count,
                        rt.hca_names,
                        max_ar,
                        max_ag,
                        self.use_roce_allgather,
                        os.environ.get("B12X_ROCE_PROXY_CPU", "19"),
                    )
            except Exception as exc:
                logger.warning("Failed to initialize b12x RoCEnante 1-shot RoCE: %s", exc)""",
        ),
        (
            """    def all_reduce(self, input_):
        fi_ar_comm = self.fi_ar_comm""",
            """    def all_reduce(self, input_):
        if (
            self.roce_ar_comm is not None
            and self.roce_prepared is not None
            and self.roce_ar_comm.should_allreduce(input_)
        ):
            return self.roce_ar_comm._run_prepared_all_reduce(
                input_, prepared=self.roce_prepared
            )
        fi_ar_comm = self.fi_ar_comm""",
        ),
        (
            """        if dim < 0:
            dim += input_.dim()
        if dim == 0 and should_nccl_symm_mem_ag_rs():""",
            """        if dim < 0:
            dim += input_.dim()
        if (
            self.use_roce_allgather
            and self.roce_ar_comm is not None
            and self.roce_prepared is not None
            and self.roce_ar_comm.should_all_gather(input_, dim)
        ):
            return self.roce_ar_comm._run_prepared_all_gather(
                input_, prepared=self.roce_prepared, dim=dim
            )
        if dim == 0 and should_nccl_symm_mem_ag_rs():""",
        ),
        (
            """    def destroy(self):
        if self.pynccl_comm is not None:""",
            """    def destroy(self):
        if getattr(self, "roce_ar_comm", None) is not None:
            self.roce_ar_comm.close()
            self.roce_ar_comm = None
            self.roce_prepared = None
        if self.pynccl_comm is not None:""",
        ),
    ],
)

patch_path(
    SITE / "distributed/parallel_state.py",
    "distributed/parallel_state.py",
    [
        (
            "        maybe_aiter_ar_context = nullcontext()",
            "        maybe_aiter_ar_context = nullcontext()\n        maybe_roce_ar_context: AbstractContextManager[Any] = nullcontext()",
        ),
        (
            """            aiter_ar_comm = getattr(self.device_communicator, "aiter_ar_comm", None)
            if aiter_ar_comm is not None:
                maybe_aiter_ar_context = aiter_ar_comm.capture()""",
            """            aiter_ar_comm = getattr(self.device_communicator, "aiter_ar_comm", None)
            if aiter_ar_comm is not None:
                maybe_aiter_ar_context = aiter_ar_comm.capture()
            roce_ar_comm = getattr(self.device_communicator, "roce_ar_comm", None)
            if roce_ar_comm is not None:
                maybe_roce_ar_context = roce_ar_comm.capture()""",
        ),
        (
            """        with (
            torch.cuda.stream(stream),
            maybe_ca_context,
            maybe_fi_pcie_ipc_context,
            maybe_aiter_ar_context,
        ):""",
            """        with (
            torch.cuda.stream(stream),
            maybe_ca_context,
            maybe_fi_pcie_ipc_context,
            maybe_aiter_ar_context,
            maybe_roce_ar_context,
        ):""",
        ),
    ],
)
print("ALL_B12X_ROCENANTE_PATCHES_APPLIED")
