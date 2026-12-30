#!/usr/bin/env python3
"""GB10 (SM 12.1) performance & multi-node patches for Qwen4-35B-A3B-NVFP4 + DFlash-2 on vLLM."""
from pathlib import Path

SITE = Path("/usr/local/lib/python3.14/dist-packages/vllm")


def patch_file(rel: str, replacements: list[tuple[str, str]]) -> None:
    p = SITE / rel
    txt = p.read_text()
    for old, new in replacements:
        assert old in txt, f"Target not found in {rel}:\n{old[:200]}"
        assert txt.count(old) == 1, f"Target matched {txt.count(old)} times in {rel}:\n{old[:200]}"
        txt = txt.replace(old, new)
    p.write_text(txt)
    print(f"Patched {rel} ({len(replacements)} hunks)")


# Q1. Qwen4ExpForCausalLM: implement compute_logits_local(skip_gather=True) for native TP batch-sharded sampling
patch_file(
    "models/qwen4_exp/nvidia/model.py",
    [
        (
            """    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)""",
            """    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.logits_processor(self.lm_head, hidden_states, skip_gather=True)
        assert logits is not None
        return logits""",
        ),
    ],
)
print("PATCH_Q1_QWEN4_LOCAL_LOGITS_APPLIED")

# Q3. prompt_logprob.py: lower CHUNK_SIZE 1024 -> 128 for GB10 unified-memory safety on 248k vocab
patch_file(
    "v1/worker/gpu/sample/prompt_logprob.py",
    [
        (
            "CHUNK_SIZE = 1024",
            "CHUNK_SIZE = 128",
        ),
    ],
)
print("PATCH_Q3_PROMPT_LOGPROB_CHUNK128_APPLIED")

# Q4. Upstream PR #79167: multi-node DP x TP headless & draft_parallel_config reconfiguration
patch_file(
    "config/vllm.py",
    [
        (
            """            draft.all2all_backend = self.parallel_config.all2all_backend""",
            """            draft.all2all_backend = self.parallel_config.all2all_backend

    def reconfigure_for_independent_dp_rank(self) -> None:
        self.parallel_config.reconfigure_for_independent_dp_rank()
        spec = self.speculative_config
        draft = spec.draft_parallel_config if spec is not None else None
        if draft is not None and draft is not self.parallel_config:
            draft.reconfigure_for_independent_dp_rank()""",
        ),
    ],
)

patch_file(
    "v1/engine/core.py",
    [
        (
            """                parallel_config.reconfigure_for_independent_dp_rank()
                engine_core = EngineCoreProc(*args, engine_index=dp_rank, **kwargs)""",
            """                vllm_config.reconfigure_for_independent_dp_rank()
                engine_core = EngineCoreProc(*args, engine_index=dp_rank, **kwargs)""",
        ),
        (
            """        vllm_config.parallel_config.reconfigure_for_independent_dp_rank()
        EngineCoreActorMixin.__init__(""",
            """        vllm_config.reconfigure_for_independent_dp_rank()
        EngineCoreActorMixin.__init__(""",
        ),
    ],
)

patch_file(
    "entrypoints/cli/serve.py",
    [
        (
            """    if parallel_config.node_rank_within_dp > 0:
        from vllm.version import __version__ as VLLM_VERSION

        # Run headless workers (for multi-node PP/TP).""",
            """    if parallel_config.node_rank_within_dp > 0:
        from vllm.version import __version__ as VLLM_VERSION

        if (
            vllm_config.model_config is not None
            and not vllm_config.model_config.is_moe
        ):
            vllm_config.reconfigure_for_independent_dp_rank()

        # Run headless workers (for multi-node PP/TP).""",
        ),
    ],
)
print("PATCH_Q4_MULTINODE_DP_TP_APPLIED")
