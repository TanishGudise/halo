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


def pack_completion_rows(
    input_ids: torch.Tensor, attention_mask: torch.Tensor, logits_to_keep: int
) -> PackedCompletionRows | None:
    """Rows as ``OfflineGRPOTrainer._joined_rows`` lays them out: the prompt left-padded, the completion (the last
    ``logits_to_keep`` columns) right-padded. One host read, of the per-row lengths. ``None`` when a row has no
    prompt token (an all-padding row among them): packing would score its first completion token from the previous
    row's last, so the caller forwards the padded batch."""
    rows, width = attention_mask.shape
    prompt_width = width - logits_to_keep
    mask = attention_mask.reshape(-1).bool()
    window = attention_mask[:, prompt_width:].reshape(-1).bool()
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
    # Row-major, as transformers' unpadding (``_get_unpad_data``) orders the same tokens.
    source = torch.nonzero_static(mask, size=tokens).squeeze(1)
    cu_seq_lens = F.pad(lengths_on_device.cumsum(0, dtype=torch.int32), (1, 0))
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


# Lengths a packed row of one is padded to, so whole-layer CUDA graphs capture once per length
# (``halo/models/decoder_layer_graphs.py``): a row at the offline GRPO reference row's caps (a 512-token prompt and
# its data's 1,083-token longest completion) fits under the last.
ONE_ROW_BUCKETS = (512, 768, 1024, 1280, 1600)
# Packed multi-row buckets (2 <= rows <= 8) on >= 120 GiB GPUs (H200/B200/B300), sharing one unified decoder pool
# and one shared linear dW buffer (256-token spacing across the 3584..6656 hot zone halves padding waste again).
MULTI_ROW_BUCKETS = (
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
MULTI_ROW_GRAPHS_ENV = "HALO_MULTI_ROW_GRAPHS"


def multi_row_graphs_enabled() -> bool:
    return env_flag(MULTI_ROW_GRAPHS_ENV, True)


def one_row_bucket(tokens: int) -> int | None:
    """The shortest bucket longer than ``tokens``: the padding is a segment of its own, of at least one token."""
    return next((bucket for bucket in ONE_ROW_BUCKETS if bucket > tokens), None)


def multi_row_bucket(tokens: int) -> int | None:
    """The shortest multi-row bucket strictly longer than ``tokens``, so the tail padding is a non-empty segment."""
    return next((bucket for bucket in MULTI_ROW_BUCKETS if bucket > tokens), None)


def pad_to_bucket(packed: PackedCompletionRows, bucket: int) -> PackedCompletionRows:
    """A packed row of one with a second segment of token 0 up to ``bucket`` tokens, its positions from 0, and
    ``bucket`` as the varlen maximum. Attention keeps the segments apart and the head reads only ``scored_index``, so
    the row's log-probs and gradients do not see the padding. Device ops only: no host copy."""
    tail = bucket - packed.tokens
    positions = torch.arange(tail, device=packed.position_ids.device, dtype=packed.position_ids.dtype)
    cu_seq_lens = F.pad(packed.varlen["cu_seq_lens_q"], (0, 1), value=bucket)
    return PackedCompletionRows(
        input_ids=F.pad(packed.input_ids, (0, tail), value=0),
        position_ids=torch.cat([packed.position_ids, positions.unsqueeze(0)], dim=1),
        varlen={
            "cu_seq_lens_q": cu_seq_lens,
            "cu_seq_lens_k": cu_seq_lens,
            "max_length_q": bucket,
            "max_length_k": bucket,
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
