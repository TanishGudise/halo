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
from halo.distributed.expert_parallel.sync_free_ep import (
    NEMOTRON_SYNC_FREE_EP_CAP_FACTOR_ENV,
    NEMOTRON_SYNC_FREE_EP_ENV,
    NEMOTRON_SYNC_FREE_EP_MAX_TOKENS_ENV,
    nemotron_sync_free_ep_cap_factor,
    nemotron_sync_free_ep_enabled,
    nemotron_sync_free_ep_max_tokens,
)
from halo.distributed.fsdp import FSDP2_LAYERS_PER_UNIT_ENV, fsdp2_layers_per_unit_override
from halo.distributed.grad_reduce import GRAD_BUCKET_MB
from halo.distributed.replicated_ddp import (
    NEMOTRON_DDP_LAYERS_PER_BUCKET_ENV,
    NEMOTRON_REPLICATED_DDP_ENV,
    nemotron_ddp_layers_per_bucket,
    nemotron_replicated_ddp_enabled,
)
from halo.env import (
    OFFLINE_GRPO_PACKED_ENV,
    fs_probe_timeout,
    nccl_timeout,
    offline_grpo_packed_enabled,
    store_timeout,
    weight_sync_gather_ahead,
)
from halo.kernels.fused_residual_rms_norm import FUSED_RESIDUAL_RMS_NORM_ENV, fused_residual_rms_norm_enabled
from halo.kernels.grad_norm import fused_grad_norm_enabled
from halo.kernels.head_logprobs import FAST_HEAD_LOGPROBS_ENV, fast_head_logprobs_enabled
from halo.kernels.nemotron_fused_ops import (
    EP_SHARED_OVERLAP_BWD_ENV,
    NEMOTRON_FUSED_OPS_ENV,
    ep_shared_overlap_bwd_enabled,
    nemotron_fused_ops_enabled,
)
from halo.kernels.nemotron_ssd import (
    NEMOTRON_SSD_CACHE_FWD_ENV,
    NEMOTRON_SSD_PRECISION_ENV,
    NEMOTRON_TRITON_SSD_ENV,
    nemotron_ssd_cache_fwd_enabled,
    nemotron_ssd_precision,
    nemotron_triton_ssd_enabled,
)
from halo.model_loading.dtype import resolved_float32_matmul_precision
from halo.models.attention.sdpa_flex_sliding import flex_sliding_enabled
from halo.models.attention.selection import FLASH_ATTENTION_DETERMINISTIC_ENV, flash_attention_deterministic
from halo.models.families.nemotron_h_sac import (
    NEMOTRON_ADAPTIVE_GC_ENV,
    NEMOTRON_GC_SAFETY_GIB_ENV,
    NEMOTRON_SAC_ENV,
    nemotron_adaptive_gc_enabled,
    nemotron_gc_safety_gib,
    nemotron_sac_enabled,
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
        "HALO_CACHED_TAIL_SYNC": host_sync.CACHED_TAIL_SYNC,
        host_sync.DEFER_EXPERT_DIVIDE_ENV: host_sync.DEFER_EXPERT_DIVIDE,
        host_sync.ASYNC_GRAD_NORM_OVERLAP_ENV: host_sync.async_grad_norm_overlap_enabled(),
        FSDP2_LAYERS_PER_UNIT_ENV: fsdp2_layers_per_unit_override(),
        "HALO_CHECKPOINT_WRITE_THREADS": resolve_checkpoint_write_threads(),
        "HALO_CHECKPOINT_WRITERS_PER_NODE": resolve_checkpoint_writers_per_node(),
        "DIST_NCCL_TIMEOUT_MINUTES": nccl_timeout() // timedelta(minutes=1),
        "DIST_STORE_TIMEOUT_HOURS": store_timeout() // timedelta(hours=1),
        "DIST_FS_PROBE_TIMEOUT_SECONDS": fs_probe_timeout() // timedelta(seconds=1),
        "EP_DISABLE_GIN": os.environ.get("EP_DISABLE_GIN", "").strip() or None,
        FLASH_ATTENTION_DETERMINISTIC_ENV: flash_attention_deterministic(),
        "HALO_FLEX_SLIDING": flex_sliding_enabled(),
        "HALO_FUSED_GRAD_NORM": fused_grad_norm_enabled(),
        FAST_HEAD_LOGPROBS_ENV: fast_head_logprobs_enabled(),
        FUSED_RESIDUAL_RMS_NORM_ENV: fused_residual_rms_norm_enabled(),
        NEMOTRON_TRITON_SSD_ENV: nemotron_triton_ssd_enabled(),
        NEMOTRON_SSD_PRECISION_ENV: nemotron_ssd_precision(),
        NEMOTRON_SSD_CACHE_FWD_ENV: nemotron_ssd_cache_fwd_enabled(),
        NEMOTRON_FUSED_OPS_ENV: nemotron_fused_ops_enabled(),
        EP_SHARED_OVERLAP_BWD_ENV: ep_shared_overlap_bwd_enabled(),
        NEMOTRON_ADAPTIVE_GC_ENV: nemotron_adaptive_gc_enabled(),
        NEMOTRON_SAC_ENV: nemotron_sac_enabled(),
        NEMOTRON_GC_SAFETY_GIB_ENV: nemotron_gc_safety_gib(),
        NEMOTRON_SYNC_FREE_EP_ENV: nemotron_sync_free_ep_enabled(),
        NEMOTRON_SYNC_FREE_EP_MAX_TOKENS_ENV: nemotron_sync_free_ep_max_tokens(),
        NEMOTRON_SYNC_FREE_EP_CAP_FACTOR_ENV: nemotron_sync_free_ep_cap_factor(),
        NEMOTRON_REPLICATED_DDP_ENV: nemotron_replicated_ddp_enabled(),
        NEMOTRON_DDP_LAYERS_PER_BUCKET_ENV: nemotron_ddp_layers_per_bucket(),
        OFFLINE_GRPO_PACKED_ENV: offline_grpo_packed_enabled(),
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
        "HALO_FP32_MATMUL_PRECISION whether a rank's fp32 matmuls round through TF32, "
        "HALO_WEIGHT_SYNC_GATHER_AHEAD the order in which the RL weight sync issues its expert gathers, "
        "HALO_WEIGHT_SYNC_PARITY_PROBE whether a rank runs the first push's probe forward, and the rest are wire "
        "parameters shared by both ends of the all-to-all.",
    )
    # Agreed by now, so a refused count raises on every rank before a save's first gather.
    validate_checkpoint_write_threads(resolve_checkpoint_write_threads())
    validate_checkpoint_writers_per_node(resolve_checkpoint_writers_per_node())
    _env_uniformity_verified = has_process_group()
