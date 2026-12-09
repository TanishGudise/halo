"""Job-wide settings every rank must agree on, and the COLLECTIVE check that refuses a divergence."""

import os
from datetime import timedelta

from halo.checkpoint.writing import (
    resolve_checkpoint_write_threads,
    resolve_checkpoint_writers_per_node,
    validate_checkpoint_write_threads,
    validate_checkpoint_writers_per_node,
)
from halo.distributed import host_sync
from halo.distributed.expert_parallel.deepep.capacity import GIN_MAX_TOKENS_PER_RANK
from halo.distributed.expert_parallel.deepep.settings import (
    DEEPEP_GPU_TIMEOUT_S,
    DEEPEP_NUM_QPS,
    DEEPEP_NUM_SMS,
    EP_CAPACITY_DEDUP,
)
from halo.distributed.expert_parallel.sync_free_ep2 import (
    EP2_SYNC_FREE_ENV,
    EP2_SYNC_FREE_TOKENS_ENV,
    ep2_sync_free_enabled,
    ep2_sync_free_tokens,
)
from halo.distributed.fsdp import (
    FSDP_BACKWARD_PREFETCH_ENV,
    LAYERS_PER_UNIT_ENV,
    fsdp_backward_prefetch_enabled,
    zero2_layers_per_unit,
)
from halo.distributed.grad_reduce import GRAD_BUCKET_MB
from halo.distributed.replicated_ddp import (
    REPLICATED_DDP_ENV,
    REPLICATED_DDP_LAYERS_PER_BUCKET_ENV,
    replicated_ddp_enabled,
    replicated_ddp_layers_per_bucket,
)
from halo.env import fs_probe_timeout, nccl_timeout, store_timeout, weight_sync_gather_ahead
from halo.kernels.gemma4_fused_ops import (
    GEMMA4_FAST_FLCE_ENV,
    GEMMA4_FUSED_QKV_ROPE_ENV,
    GEMMA4_GLOBAL_BACKEND_ENV,
    GEMMA4_GLOBAL_BWD_ACC_ENV,
    GEMMA4_MLP_OVERLAP_V2_ENV,
    GEMMA4_SLIDING_BACKEND_ENV,
    GEMMA4_SLIDING_TWO_TRI_ENV,
    gemma4_fast_flce_enabled,
    gemma4_fused_qkv_rope_enabled,
    gemma4_global_backend,
    gemma4_global_bwd_acc_mode,
    gemma4_mlp_overlap_v2_enabled,
    gemma4_sliding_backend,
    gemma4_sliding_two_tri_enabled,
)
from halo.kernels.lowp.mxfp8_blackwell import (
    GEMMA4_MXFP8_DENSE_ENV,
    GEMMA4_MXFP8_MOE_ENV,
    gemma4_mxfp8_dense_enabled,
    gemma4_mxfp8_moe_enabled,
)
from halo.model_loading.dtype import resolved_float32_matmul_precision
from halo.models.attention.sdpa_flex_sliding import flex_sliding_enabled
from halo.models.attention.selection import FLASH_ATTENTION_DETERMINISTIC_ENV, flash_attention_deterministic
from halo.models.families.gemma4_dense_graphs import (
    DENSE_GRAPHS_ENV,
    UNIFIED_GRAPH_CHUNKS_ENV,
    UNIFIED_GRAPH_ENV,
    UNIT_GRAPHS_ENV,
    dense_graphs_enabled,
    unified_graph_chunks,
    unified_graph_enabled,
    unit_graphs_enabled,
)
from halo.models.families.gemma4_full_step_graph import (
    FULL_STEP_GRAPH_ENV,
    FULL_STEP_GRAPH_MAX_TOKENS_ENV,
    full_step_graph_enabled,
    full_step_graph_max_tokens,
)
from halo.models.families.gemma4_sac import (
    GEMMA4_ADAPTIVE_GC_ENV,
    GEMMA4_GC_SAFETY_GIB_ENV,
    GEMMA4_SAC_ENV,
    gemma4_adaptive_gc_enabled,
    gemma4_gc_safety_gib,
    gemma4_sac_enabled,
)
from halo.runtime.consensus import reject_divergent_settings
from halo.runtime.ranks import has_process_group
from halo.weight_sync.parity_probe import resolve_parity_probe_mode

# Fixed by the launch or written identically on every rank (``full_determinism``), so one join per process is enough.
_env_uniformity_verified = False


def rank_uniform_settings() -> dict[str, object]:
    """Settings every rank of a collective path must agree on, as resolved values, so a launcher exporting a default on
    the head node only still passes. ``EP_DISABLE_GIN`` is DeepEP's raw string; unset or blank, the elastic backend
    derives it from topology identically on every rank of a group."""
    return {
        "HALO_EP_CAPACITY_DEDUP": EP_CAPACITY_DEDUP,
        "HALO_DEEPEP_GPU_TIMEOUT_SECONDS": DEEPEP_GPU_TIMEOUT_S,
        "HALO_DEEPEP_NUM_SMS": DEEPEP_NUM_SMS,
        "HALO_DEEPEP_NUM_QPS": DEEPEP_NUM_QPS,
        "HALO_DEEPEP_GIN_MAX_TOKENS_PER_RANK": GIN_MAX_TOKENS_PER_RANK,
        # In the operator's unit, so a divergence message names a value they can grep for.
        "HALO_GRAD_BUCKET_MB": GRAD_BUCKET_MB,
        "HALO_CHECKPOINT_WRITE_THREADS": resolve_checkpoint_write_threads(),
        "HALO_CHECKPOINT_WRITERS_PER_NODE": resolve_checkpoint_writers_per_node(),
        "DIST_NCCL_TIMEOUT_MINUTES": nccl_timeout() // timedelta(minutes=1),
        "DIST_STORE_TIMEOUT_HOURS": store_timeout() // timedelta(hours=1),
        "DIST_FS_PROBE_TIMEOUT_SECONDS": fs_probe_timeout() // timedelta(seconds=1),
        "EP_DISABLE_GIN": os.environ.get("EP_DISABLE_GIN", "").strip() or None,
        FLASH_ATTENTION_DETERMINISTIC_ENV: flash_attention_deterministic(),
        "HALO_FLEX_SLIDING": flex_sliding_enabled(),
        # Gloo on one rank and NCCL on its peers: the grad-presence agreement runs on different groups and hangs.
        "HALO_CACHED_TAIL_SYNC": host_sync.CACHED_TAIL_SYNC,
        # Ranks grouping layers differently run different all-gathers and reduce-scatters, which hang.
        LAYERS_PER_UNIT_ENV: zero2_layers_per_unit(),
        FSDP_BACKWARD_PREFETCH_ENV: fsdp_backward_prefetch_enabled(),
        REPLICATED_DDP_ENV: replicated_ddp_enabled(),
        REPLICATED_DDP_LAYERS_PER_BUCKET_ENV: replicated_ddp_layers_per_bucket(),
        # One rank on the static exchange and its peer on DeepEP enter different collectives and hang.
        EP2_SYNC_FREE_ENV: ep2_sync_free_enabled(),
        EP2_SYNC_FREE_TOKENS_ENV: ep2_sync_free_tokens(),
        DENSE_GRAPHS_ENV: dense_graphs_enabled(),
        UNIT_GRAPHS_ENV: unit_graphs_enabled(),
        UNIFIED_GRAPH_ENV: unified_graph_enabled(),
        UNIFIED_GRAPH_CHUNKS_ENV: unified_graph_chunks(),
        FULL_STEP_GRAPH_ENV: full_step_graph_enabled(),
        FULL_STEP_GRAPH_MAX_TOKENS_ENV: full_step_graph_max_tokens(),
        GEMMA4_SLIDING_BACKEND_ENV: gemma4_sliding_backend(),
        GEMMA4_SLIDING_TWO_TRI_ENV: gemma4_sliding_two_tri_enabled(),
        GEMMA4_GLOBAL_BACKEND_ENV: gemma4_global_backend(),
        GEMMA4_GLOBAL_BWD_ACC_ENV: gemma4_global_bwd_acc_mode(),
        GEMMA4_FUSED_QKV_ROPE_ENV: gemma4_fused_qkv_rope_enabled(),
        GEMMA4_MLP_OVERLAP_V2_ENV: gemma4_mlp_overlap_v2_enabled(),
        GEMMA4_FAST_FLCE_ENV: gemma4_fast_flce_enabled(),
        GEMMA4_ADAPTIVE_GC_ENV: gemma4_adaptive_gc_enabled(),
        GEMMA4_SAC_ENV: gemma4_sac_enabled(),
        GEMMA4_GC_SAFETY_GIB_ENV: gemma4_gc_safety_gib(),
        GEMMA4_MXFP8_MOE_ENV: gemma4_mxfp8_moe_enabled(),
        GEMMA4_MXFP8_DENSE_ENV: gemma4_mxfp8_dense_enabled(),
        "HALO_FP32_MATMUL_PRECISION": resolved_float32_matmul_precision(),
        "HALO_WEIGHT_SYNC_GATHER_AHEAD": weight_sync_gather_ahead(),
        "HALO_WEIGHT_SYNC_PARITY_PROBE": resolve_parity_probe_mode(),
    }


def agree_rank_uniform_env() -> None:
    """COLLECTIVE over the world, once per process: raise when ranks disagree on a setting, since a divergence hangs
    (with ``HALO_EP_CAPACITY_DEDUP`` off a rank runs the capacity all-reduce on every MoE layer, its peers once).
    Latches only once a process group exists. Also refuses a negative ``HALO_CHECKPOINT_WRITE_THREADS`` and a
    negative ``HALO_CHECKPOINT_WRITERS_PER_NODE``."""
    global _env_uniformity_verified
    if _env_uniformity_verified:
        return
    reject_divergent_settings(
        rank_uniform_settings(),
        "Rank-uniform toolkit environment",
        "Every rank of the job must agree on these — the check is world-wide, because "
        "HALO_EP_CAPACITY_DEDUP changes how many collectives a rank runs, HALO_GRAD_BUCKET_MB sets "
        "the chunk boundaries of the bucketed gradient reductions (EP, TP and QLoRA sweeps alike), "
        "HALO_CHECKPOINT_WRITE_THREADS whether a rank refuses a save its peers have entered, "
        "HALO_CHECKPOINT_WRITERS_PER_NODE which ranks retain which chunks of a gathered save, "
        "DIST_NCCL_TIMEOUT_MINUTES / DIST_STORE_TIMEOUT_HOURS decide which rank gives up on a join "
        "first, DIST_FS_PROBE_TIMEOUT_SECONDS how long every rank looks for the filesystem probe's file, "
        "FLASH_ATTENTION_DETERMINISTIC which attention backend a head_dim-256 model loads (FA4 or its "
        "fallback), HALO_FLEX_SLIDING which one an SDPA run of a sliding-window model loads, "
        "HALO_GEMMA4_SLIDING_BACKEND which fast kernel Gemma 4's D=256 sliding layers run (fa4_fa2, fa2 or stock), "
        "HALO_GEMMA4_SLIDING_TWO_TRI whether Gemma 4's D=256 sliding backward uses zero-copy diagonal + fused cross FA4, "
        "HALO_GEMMA4_GLOBAL_BACKEND which fast kernel Gemma 4's D=512 global layers run (block_mm or stock), "
        "HALO_GEMMA4_MXFP8_MOE whether Gemma 4 routed experts run Blackwell native MXFP8 grouped GEMM, "
        "HALO_GEMMA4_MXFP8_DENSE whether Gemma 4 dense MLP and Q/O projections run Blackwell native MXFP8, "
        "HALO_FSDP_BACKWARD_PREFETCH whether FSDP2 backward explicitly prefetches the previous shard unit, "
        "HALO_GEMMA4_FULL_STEP_GRAPH / HALO_GEMMA4_FULL_STEP_GRAPH_MAX_TOKENS whether small-batch Gemma 4 captures a "
        "single full-step CUDA graph with auto sync-free EP2, "
        "HALO_FP32_MATMUL_PRECISION whether a rank's fp32 matmuls round through TF32, "
        "HALO_WEIGHT_SYNC_GATHER_AHEAD the order in which the RL weight sync issues its expert gathers, "
        "HALO_WEIGHT_SYNC_PARITY_PROBE whether a rank runs the first push's probe forward, and the rest are wire "
        "parameters shared by both ends of the all-to-all.",
    )
    # Agreed by now, so a refused count raises on every rank before a save's first gather.
    validate_checkpoint_write_threads(resolve_checkpoint_write_threads())
    validate_checkpoint_writers_per_node(resolve_checkpoint_writers_per_node())
    _env_uniformity_verified = has_process_group()
