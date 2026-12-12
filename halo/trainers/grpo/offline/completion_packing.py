"""Offline GRPO's multi-row batch scored as one packed row (``HALO_OFFLINE_GRPO_PACKING``, on by default): attended
tokens in transformers' unpadding order, each at its padded column's position, with the varlen lengths FlashAttention
reads; only completion-predicting positions reach the head. Mechanism and limits:
agent-docs/training-methods/grpo/offline.md#packed-scoring-and-the-checkpointing-budget."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from halo.env import env_flag
from halo.models.attention.selection import preferred_flash_impl

OFFLINE_GRPO_PACKING_ENV = "HALO_OFFLINE_GRPO_PACKING"
# The backends that take explicit varlen lengths (``cu_seq_lens_q`` and the rest); others would rebuild a mask.
VARLEN_ATTN_IMPLEMENTATIONS = frozenset({"flash_attention_2", "flash_attention_3", "flash_attention_4"})


def offline_grpo_packing_enabled() -> bool:
    return env_flag(OFFLINE_GRPO_PACKING_ENV, True)


def packed_scoring_attn_implementation(
    padded_default: str | None, *, pinned: str | None, chunked_logprobs: bool, parallelism_config
) -> str | None:
    """The attention an offline GRPO run requests: the loader's flash pick (``None``) in place of the padded
    workload's ``sdpa`` where the scorer packs, since only a varlen FlashAttention backend takes a packed row. The
    padded default stands where packing cannot apply (``HALO_OFFLINE_GRPO_PACKING=0``, chunked log-probs, CP, PP, TP
    or EP), on Blackwell, whose seam chose ``sdpa`` for the checkpoint, and under a pinned attention."""
    if pinned or padded_default != "sdpa" or not offline_grpo_packing_enabled() or chunked_logprobs:
        return padded_default
    pc = parallelism_config
    if pc is not None and (pc.is_cp_mode or pc.is_pp_mode or pc.tp_size > 1 or pc.ep_size > 1):
        return padded_default
    if preferred_flash_impl() == "flash_attention_4":
        return padded_default
    return None


@dataclass(frozen=True)
class PackedCompletionRows:
    """``input_ids`` and ``position_ids`` are ``[1, tokens]``; ``varlen`` the attention kwargs; ``scored_index`` the
    packed positions whose logits predict a completion token, in the order of ``targets`` (``[1, scored]``) and of
    ``window_index``, their flat index into the ``[rows, logits_to_keep]`` completion window."""

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    varlen: dict
    scored_index: torch.Tensor
    targets: torch.Tensor
    window_index: torch.Tensor
    tokens: int
    scored: int


def extract_host_pack_meta(
    prompt_attention_mask: torch.Tensor | None, completion_attention_mask: torch.Tensor | None
) -> tuple[list[int], list[int], int] | None:
    """Precompute ``(lengths, prompt_lengths, scored)`` on CPU before H2D transfer, eliminating per-step GPU sync."""
    if (
        not isinstance(prompt_attention_mask, torch.Tensor)
        or not isinstance(completion_attention_mask, torch.Tensor)
        or prompt_attention_mask.device.type != "cpu"
        or completion_attention_mask.device.type != "cpu"
        or prompt_attention_mask.ndim != 2
        or completion_attention_mask.ndim != 2
    ):
        return None
    prompt_lengths = prompt_attention_mask.sum(dim=1, dtype=torch.int32).tolist()
    comp_lengths = completion_attention_mask.sum(dim=1, dtype=torch.int32).tolist()
    lengths = [p + c for p, c in zip(prompt_lengths, comp_lengths, strict=True)]
    return lengths, prompt_lengths, sum(comp_lengths)


def pack_completion_rows(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    logits_to_keep: int,
    *,
    host_meta: tuple[list[int], list[int], int] | None = None,
) -> PackedCompletionRows | None:
    """Rows as ``OfflineGRPOTrainer._joined_rows`` lays them out: the prompt left-padded, the completion (the last
    ``logits_to_keep`` columns) right-padded. When ``host_meta`` is supplied from CPU before H2D transfer, performs zero
    GPU-to-CPU synchronization; otherwise falls back to one host read of the per-row lengths. ``None`` when a row has no
    prompt token (an all-padding row among them): packing would score its first completion token from the previous
    row's last, so the caller forwards the padded batch."""
    rows, width = attention_mask.shape
    prompt_width = width - logits_to_keep
    mask = attention_mask.reshape(-1).bool()
    window = attention_mask[:, prompt_width:].reshape(-1).bool()
    if host_meta is not None:
        lengths, prompt_lengths, scored = host_meta
        if min(prompt_lengths, default=1) < 1:
            return None
        offsets = [0]
        acc = 0
        for n in lengths:
            acc += n
            offsets.append(acc)
        tokens = acc
        cu_seq_lens = torch.tensor(offsets, dtype=torch.int32, device=attention_mask.device)
    else:
        lengths_on_device = attention_mask.sum(dim=1, dtype=torch.int32)
        host = torch.cat(
            [
                lengths_on_device,
                attention_mask[:, :prompt_width].sum(dim=1, dtype=torch.int32),
                window.sum(dtype=torch.int32).view(1),
            ]
        ).tolist()
        lengths, prompt_lengths, scored = host[:rows], host[rows : 2 * rows], int(host[-1])
        if min(prompt_lengths, default=1) < 1:
            return None
        tokens = sum(lengths)
        cu_seq_lens = F.pad(lengths_on_device.cumsum(0, dtype=torch.int32), (1, 0))
    # Row-major, as transformers' unpadding (``_get_unpad_data``) orders the same tokens.
    source = torch.nonzero_static(mask, size=tokens).squeeze(1)
    longest = max(lengths, default=0)
    packed_column = mask.cumsum(0) - 1
    window_index = torch.nonzero_static(window, size=scored).squeeze(1)
    target_flat = (window_index // logits_to_keep) * width + prompt_width + window_index % logits_to_keep
    return PackedCompletionRows(
        input_ids=input_ids.reshape(-1)[source].unsqueeze(0),
        position_ids=(source % width).unsqueeze(0),
        varlen={
            "cu_seq_lens_q": cu_seq_lens,
            "cu_seq_lens_k": cu_seq_lens,
            "max_length_q": longest,
            "max_length_k": longest,
        },
        scored_index=packed_column[target_flat - 1],
        targets=input_ids.reshape(-1)[target_flat].unsqueeze(0),
        window_index=window_index,
        tokens=tokens,
        scored=scored,
    )


# Lengths a packed row of one is padded to, so whole-layer / unified CUDA graphs capture once per length
# (``halo/models/decoder_layer_graphs.py``): 128-token spacing across the 384..1024 hot zone halves average padding
# waste while staying within MAX_GEOMETRIES (8) and covering the reference row's 512 + 1,083 cap.
ONE_ROW_BUCKETS = (384, 512, 640, 768, 896, 1024, 1280, 1600)
# Packed multi-row buckets (2 <= rows <= 8) on >= 120 GiB GPUs (H200/B200/B300), sharing one unified decoder pool
# and one shared linear dW buffer (256-token spacing across the 3584..6656 hot zone halves padding waste again).
MULTI_ROW_BUCKETS = (
    2048,
    2560,
    3072,
    3584,
    3840,
    4096,
    4352,
    4608,
    4864,
    5120,
    5376,
    5632,
    5888,
    6144,
    6400,
    6656,
    7168,
    7680,
    8192,
)
MULTI_ROW_MAX_ROWS = 8
# Fixed FA3 varlen max_seqlen cap for multi-row buckets when every real row and the tail padding segment fit <= 1,600
# tokens, preventing 3x-5x excess empty FlashAttention-3 backward CTA launches with zero extra CUDA graph keys.
MULTI_ROW_MAX_SEQLEN = 1600
MULTI_ROW_GRAPHS_ENV = "HALO_MULTI_ROW_GRAPHS"
_PAD_POSITIONS_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _pad_positions(tail: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    cached = _PAD_POSITIONS_CACHE.get(key)
    if cached is None or cached.numel() < tail:
        size = max(tail, 8192)
        cached = torch.arange(size, device=device, dtype=dtype)
        _PAD_POSITIONS_CACHE[key] = cached
    return cached[:tail]


def multi_row_graphs_enabled() -> bool:
    return env_flag(MULTI_ROW_GRAPHS_ENV, True)


def one_row_bucket(tokens: int) -> int | None:
    """The shortest bucket longer than ``tokens``: the padding is a segment of its own, of at least one token."""
    return next((bucket for bucket in ONE_ROW_BUCKETS if bucket > tokens), None)


def multi_row_bucket(tokens: int) -> int | None:
    """The shortest multi-row bucket strictly longer than ``tokens``, so the tail padding is a non-empty segment."""
    return next((bucket for bucket in MULTI_ROW_BUCKETS if bucket > tokens), None)


def pad_to_bucket(packed: PackedCompletionRows, bucket: int) -> PackedCompletionRows:
    """A packed batch with a trailing padding segment of token 0 up to ``bucket`` tokens, its positions from 0, and
    a tight varlen maximum (capped at :data:`MULTI_ROW_MAX_SEQLEN` on multi-row buckets when every segment fits).
    Attention keeps segments apart and the head reads only ``scored_index``, so log-probs and gradients never see the
    padding. Device ops only: no host copy."""
    tail = bucket - packed.tokens
    positions = _pad_positions(tail, packed.position_ids.device, packed.position_ids.dtype)
    cu_seq_lens = F.pad(packed.varlen["cu_seq_lens_q"], (0, 1), value=bucket)
    longest = int(packed.varlen.get("max_length_q", packed.tokens))
    max_len = (
        MULTI_ROW_MAX_SEQLEN
        if bucket > MULTI_ROW_MAX_SEQLEN and max(longest, tail) <= MULTI_ROW_MAX_SEQLEN
        else bucket
    )
    return PackedCompletionRows(
        input_ids=F.pad(packed.input_ids, (0, tail), value=0),
        position_ids=torch.cat([packed.position_ids, positions.unsqueeze(0)], dim=1),
        varlen={
            "cu_seq_lens_q": cu_seq_lens,
            "cu_seq_lens_k": cu_seq_lens,
            "max_length_q": max_len,
            "max_length_k": max_len,
        },
        scored_index=packed.scored_index,
        targets=packed.targets,
        window_index=packed.window_index,
        tokens=bucket,
        scored=packed.scored,
    )


def scatter_completion_window(values: torch.Tensor, packed: PackedCompletionRows, rows: int, width: int):
    """``[scored]`` per-token values back into the ``[rows, width]`` completion window, zero at the padding, which
    every consumer masks."""
    return values.new_zeros(rows * width).index_put((packed.window_index,), values).view(rows, width)
