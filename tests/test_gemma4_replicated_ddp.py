"""Unit & 2-rank Gloo parity tests for Gemma 4 Replicated Non-Expert DDP (M1)."""

from __future__ import annotations

import os
import socket
import types

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from halo.distributed.fsdp import LAYERS_PER_UNIT_ENV
from halo.distributed.replicated_ddp import (
    REPLICATED_DDP_ENV,
    ReplicatedNonExpertDDP,
    install_replicated_non_expert_ddp,
    model_uses_replicated_non_expert_ddp,
    should_use_replicated_non_expert_ddp,
)
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.optimizers.param_groups import decay_groups


class _ToyLayer(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)
        self.norm_w = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))
        self.expert = nn.Parameter(torch.randn(dim, dim, dtype=torch.bfloat16) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x) * self.norm_w


class _ToyTextBackbone(nn.Module):
    def __init__(self, vocab: int, dim: int, n_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, dim, dtype=torch.bfloat16)
        self.layers = nn.ModuleList([_ToyLayer(dim) for _ in range(n_layers)])
        self.norm = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(ids)
        for layer in self.layers:
            h = layer(h)
        return h * self.norm


class _ToyGemma4VLM(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 16, n_layers: int = 6) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(model_type="gemma4")
        self.model = nn.Module()
        self.model.language_model = _ToyTextBackbone(vocab, dim, n_layers)
        self.model.vision_tower = nn.Linear(dim, dim, bias=False, dtype=torch.bfloat16)
        self.lm_head = nn.Linear(dim, vocab, bias=False, dtype=torch.bfloat16)
        # Tied embeddings matching Gemma 4 26B-A4B.
        self.lm_head.weight = self.model.language_model.embed_tokens.weight

    def expert_params(self) -> list[nn.Parameter]:
        return [layer.expert for layer in self.model.language_model.layers]

    def forward(self, ids: torch.Tensor, image: torch.Tensor | None = None) -> torch.Tensor:
        h = self.model.language_model(ids)
        if image is not None:
            h = h + self.model.vision_tower(image)
        return self.lm_head(h)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_should_use_replicated_ddp_gating(monkeypatch) -> None:
    model = _ToyGemma4VLM()
    base_kwargs = {
        "dp_size": 2,
        "dp_replicate_size": 1,
        "ep_size": 2,
        "reshard_after_forward": False,
        "fp32_non_ep_params": False,
        "experts_fsdp_managed": False,
        "is_deferred_dp": False,
        "is_tp_mode": False,
        "is_cp_mode": False,
        "is_pp_mode": False,
        "has_quantized_params": False,
        "has_peft": False,
    }
    monkeypatch.delenv(REPLICATED_DDP_ENV, raising=False)
    monkeypatch.delenv(LAYERS_PER_UNIT_ENV, raising=False)

    # High-VRAM GPU (B300) engages automatically with zero custom env vars.
    monkeypatch.setattr("halo.distributed.replicated_ddp.is_high_vram_device", lambda _dev=None: True)
    assert should_use_replicated_non_expert_ddp(model, **base_kwargs) is True

    # Low-VRAM / CPU stays on FSDP2 by default unless explicitly opted in.
    monkeypatch.setattr("halo.distributed.replicated_ddp.is_high_vram_device", lambda _dev=None: False)
    assert should_use_replicated_non_expert_ddp(model, **base_kwargs) is False

    # Explicit opt-in (=1) works on CPU/any device; explicit opt-out (=0) disables on high-VRAM.
    monkeypatch.setenv(REPLICATED_DDP_ENV, "1")
    assert should_use_replicated_non_expert_ddp(model, **base_kwargs) is True

    monkeypatch.setattr("halo.distributed.replicated_ddp.is_high_vram_device", lambda _dev=None: True)
    monkeypatch.setenv(REPLICATED_DDP_ENV, "0")
    assert should_use_replicated_non_expert_ddp(model, **base_kwargs) is False

    # Explicit HALO_FSDP_LAYERS_PER_UNIT keeps FSDP2 active.
    monkeypatch.delenv(REPLICATED_DDP_ENV, raising=False)
    monkeypatch.setenv(LAYERS_PER_UNIT_ENV, "10")
    assert should_use_replicated_non_expert_ddp(model, **base_kwargs) is False
    monkeypatch.delenv(LAYERS_PER_UNIT_ENV, raising=False)

    # Non-Gemma4, FULL_SHARD, dp_size!=2, PEFT, CP/TP/PP all decline.
    model.config.model_type = "qwen3_moe"
    assert should_use_replicated_non_expert_ddp(model, **base_kwargs) is False
    model.config.model_type = "gemma4"
    for key, bad_val in (
        ("dp_size", 4),
        ("ep_size", 4),
        ("reshard_after_forward", True),
        ("fp32_non_ep_params", True),
        ("is_cp_mode", True),
        ("is_tp_mode", True),
        ("has_peft", True),
    ):
        assert should_use_replicated_non_expert_ddp(model, **{**base_kwargs, key: bad_val}) is False


def test_bucket_partitioning_excludes_vision_tower_and_experts() -> None:
    model = _ToyGemma4VLM(n_layers=6)
    ddp = ReplicatedNonExpertDDP(model, ignored_params=model.expert_params(), layers_per_bucket=2)
    assert model_uses_replicated_non_expert_ddp(model)
    assert model_uses_replicated_non_expert_ddp(model.model.language_model)

    # 6 layers / 2 per bucket = 3 decoder buckets + 1 tail bucket (embed_tokens/lm_head + norm) = 4 buckets.
    assert len(ddp.buckets) == 4
    # Vision tower parameter is in optional_params, never in active backward buckets.
    vision_w = model.model.vision_tower.weight
    assert [id(p) for p in ddp.optional_params] == [id(vision_w)]
    bucket_param_ids = {id(p) for b in ddp.buckets for p in b.params}
    assert id(vision_w) not in bucket_param_ids
    for ep_p in model.expert_params():
        assert id(ep_p) not in bucket_param_ids
        assert id(ep_p) not in {id(p) for p in ddp.optional_params}


def _worker_parity_and_sr_invariance(rank: int, world_size: int, port: int, fp32_reduce: bool) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        # Deliberately initialize rank 1 differently to prove broadcast_initial_weights syncs replicas bit-identically.
        torch.manual_seed(100 + rank)
        model = _ToyGemma4VLM(vocab=24, dim=16, n_layers=6)
        ddp = install_replicated_non_expert_ddp(
            model,
            ignored_params=model.expert_params(),
            dp_group=None,
            fp32_reduce=fp32_reduce,
            layers_per_bucket=2,
        )

        # Reference copy of rank-0 weights to verify exact reduce parity against manual AVG.
        ref_model = _ToyGemma4VLM(vocab=24, dim=16, n_layers=6)
        with torch.no_grad():
            for p_ref, p in zip(ref_model.parameters(), model.parameters(), strict=True):
                p_ref.copy_(p)

        opt = AdamWBF16(
            decay_groups(model.named_parameters(), set(), 0.0), lr=1e-2, weight_decay=0.0, use_triton=False
        )

        # Run 4 text-only steps (vision tower untouched) + 1 asymmetric multimodal step (image on rank 0 only).
        for step in range(5):
            torch.manual_seed(1000 + step * 10 + rank)
            ids = torch.randint(0, 24, (2, 8))
            image = torch.randn(2, 8, 16, dtype=torch.bfloat16) if (step == 4 and rank == 0) else None

            opt.zero_grad(set_to_none=True)
            ref_model.zero_grad(set_to_none=True)

            out = model(ids, image=image)
            loss = out.float().square().mean()
            loss.backward()
            ddp.finish_backward()

            # Compute exact manual reference grads on ref_model.
            ref_out = ref_model(ids, image=image)
            ref_loss = ref_out.float().square().mean()
            ref_loss.backward()
            with torch.no_grad():
                for (name, p_ref), (_, p) in zip(ref_model.named_parameters(), model.named_parameters(), strict=True):
                    if "expert" in name:
                        continue
                    if step < 4 and "vision_tower" in name:
                        # Text-only steps: vision tower must stay grad=None with zero collectives.
                        assert p.grad is None, f"step={step}: vision_tower should stay None on text-only batch"
                        continue
                    g_ref = p_ref.grad if p_ref.grad is not None else torch.zeros_like(p_ref)
                    buf = g_ref.float() if fp32_reduce else g_ref.clone()
                    dist.all_reduce(buf, op=dist.ReduceOp.SUM)
                    buf.div_(world_size)
                    expected = buf.to(p.dtype)
                    assert p.grad is not None, f"step={step} missing grad on {name}"
                    assert torch.equal(p.grad, expected), (
                        f"step={step} grad mismatch on {name} (fp32_reduce={fp32_reduce}): "
                        f"max_diff={(p.grad.float() - expected.float()).abs().max().item()}"
                    )
                    p_ref.grad = expected.clone()

            # Step AdamWBF16 and verify bit-identical weights & moments across Rank 0 and Rank 1!
            opt.step()
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if "expert" in name:
                        continue
                    peer = p.detach().clone()
                    dist.broadcast(peer, src=0)
                    assert torch.equal(p.detach(), peer), (
                        f"step={step}: rank {rank} weight diverged from rank 0 on {name}!"
                    )
                    st = opt.state[p]
                    for state_key in ("exp_avg", "exp_avg_sq"):
                        peer_st = st[state_key].detach().clone()
                        dist.broadcast(peer_st, src=0)
                        assert torch.equal(st[state_key].detach(), peer_st), (
                            f"step={step}: rank {rank} {state_key} diverged from rank 0 on {name}!"
                        )
                # Keep ref_model weights synced to model for next step's grad parity check.
                for p_ref, p in zip(ref_model.parameters(), model.parameters(), strict=True):
                    p_ref.copy_(p)

        # Verify grad_accum=2: set_sync_enabled(False) accumulates locally, then True reduces once.
        opt.zero_grad(set_to_none=True)
        ddp.set_sync_enabled(False)
        ids_a = torch.randint(0, 24, (2, 8))
        model(ids_a).float().square().mean().backward()
        assert ddp.finish_backward() == 0
        ddp.set_sync_enabled(True)
        ids_b = torch.randint(0, 24, (2, 8))
        model(ids_b).float().square().mean().backward()
        assert ddp.finish_backward() >= 1
        # Verify rank 0 and rank 1 have bit-identical accumulated grads after sync.
        for name, p in model.named_parameters():
            if "expert" in name or "vision_tower" in name:
                continue
            assert p.grad is not None
            peer_g = p.grad.detach().clone()
            dist.broadcast(peer_g, src=0)
            assert torch.equal(p.grad.detach(), peer_g), f"grad_accum=2 mismatch on {name}"
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("fp32_reduce", [False, True])
def test_replicated_ddp_two_rank_parity_and_adamw_bf16_sr_invariance(fp32_reduce: bool) -> None:
    port = _free_port()
    mp.spawn(_worker_parity_and_sr_invariance, args=(2, port, fp32_reduce), nprocs=2, join=True)
