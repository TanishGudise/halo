"""CPU + 2-rank Gloo parity, Bucket #0 lm_head overlap, HBM guard, and AdamWBF16 SR-invariance tests for
Nemotron-H Replicated Non-Expert DDP (``halo/distributed/replicated_ddp.py``)."""

from __future__ import annotations

import os
import socket
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from halo.distributed.expert_parallel.sync_free_ep import estimated_sync_free_peak_gib, sync_free_ep_fits_hbm
from halo.distributed.fsdp import FSDP2_LAYERS_PER_UNIT_ENV
from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.distributed.replicated_ddp import (
    NEMOTRON_DDP_LAYERS_PER_BUCKET_ENV,
    NEMOTRON_REPLICATED_DDP_ENV,
    NEMOTRON_REPLICATED_DDP_EXTRA_STATIC_GIB,
    ReplicatedNonExpertDDP,
    install_replicated_non_expert_ddp,
    model_uses_replicated_non_expert_ddp,
    nemotron_ddp_layers_per_bucket,
    nemotron_replicated_ddp_enabled,
    should_use_replicated_non_expert_ddp,
)
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.optimizers.param_groups import decay_groups


class _ToyLayer(nn.Module):
    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
        self.norm_w = nn.Parameter(torch.ones(hidden, dtype=torch.float32))
        self.expert = nn.Parameter(torch.randn(hidden, hidden, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x) * self.norm_w.to(x.dtype)


class _ToyBackbone(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16, num_layers: int = 6) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden, dtype=torch.bfloat16)
        self.layers = nn.ModuleList([_ToyLayer(hidden) for _ in range(num_layers)])
        self.norm_f = nn.LayerNorm(hidden, elementwise_affine=True, dtype=torch.float32)


class _ToyNemotronModel(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16, num_layers: int = 6, *, tied: bool = False) -> None:
        super().__init__()
        self.config = SimpleNamespace(model_type="nemotron_h")
        self.backbone = _ToyBackbone(vocab, hidden, num_layers)
        self.lm_head = nn.Linear(hidden, vocab, bias=False, dtype=torch.bfloat16)
        if tied:
            self.lm_head.weight = self.backbone.embed_tokens.weight

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.backbone.embed_tokens(ids)
        for layer in self.backbone.layers:
            h = layer(h)
        h = self.backbone.norm_f(h.float()).to(h.dtype)
        return self.lm_head(h)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_nemotron_replicated_ddp_defaults_and_rank_uniform_registration(monkeypatch):
    monkeypatch.delenv(NEMOTRON_REPLICATED_DDP_ENV, raising=False)
    monkeypatch.delenv(NEMOTRON_DDP_LAYERS_PER_BUCKET_ENV, raising=False)
    assert nemotron_replicated_ddp_enabled() is True
    assert nemotron_ddp_layers_per_bucket() == 6
    settings = rank_uniform_settings()
    assert settings[NEMOTRON_REPLICATED_DDP_ENV] is True
    assert settings[NEMOTRON_DDP_LAYERS_PER_BUCKET_ENV] == 6


def test_nemotron_replicated_ddp_eligibility_and_hbm_guard(monkeypatch):
    model = _ToyNemotronModel()
    kwargs = {
        "dp_size": 8,
        "dp_replicate_size": 1,
        "ep_size": 8,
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
    monkeypatch.delenv(NEMOTRON_REPLICATED_DDP_ENV, raising=False)
    monkeypatch.delenv(FSDP2_LAYERS_PER_UNIT_ENV, raising=False)

    # High-VRAM H200 (141 GiB) qualifies automatically; 80 GiB H100 stays on FSDP2.
    monkeypatch.setattr(
        "halo.distributed.replicated_ddp.is_nemotron_replicated_vram_device",
        lambda _dev: True,
    )
    assert should_use_replicated_non_expert_ddp(model, **kwargs) is True

    monkeypatch.setattr(
        "halo.distributed.replicated_ddp.is_nemotron_replicated_vram_device",
        lambda _dev: False,
    )
    assert should_use_replicated_non_expert_ddp(model, **kwargs) is False

    # Explicit opt-out, FSDP2 LPU override, ZeRO-3, FP32 non-EP, or non-nemotron model all decline.
    monkeypatch.setattr(
        "halo.distributed.replicated_ddp.is_nemotron_replicated_vram_device",
        lambda _dev: True,
    )
    monkeypatch.setenv(NEMOTRON_REPLICATED_DDP_ENV, "0")
    assert should_use_replicated_non_expert_ddp(model, **kwargs) is False
    monkeypatch.delenv(NEMOTRON_REPLICATED_DDP_ENV, raising=False)

    monkeypatch.setenv(FSDP2_LAYERS_PER_UNIT_ENV, "4")
    assert should_use_replicated_non_expert_ddp(model, **kwargs) is False
    monkeypatch.delenv(FSDP2_LAYERS_PER_UNIT_ENV, raising=False)

    assert should_use_replicated_non_expert_ddp(model, **{**kwargs, "reshard_after_forward": True}) is False
    assert should_use_replicated_non_expert_ddp(model, **{**kwargs, "fp32_non_ep_params": True}) is False
    assert should_use_replicated_non_expert_ddp(model, **{**kwargs, "dp_size": 1, "ep_size": 1}) is False
    assert should_use_replicated_non_expert_ddp(model, **{**kwargs, "has_peft": True}) is False

    other_model = _ToyNemotronModel()
    other_model.config = SimpleNamespace(model_type="qwen3_moe")
    assert should_use_replicated_non_expert_ddp(other_model, **kwargs) is False

    # HBM safety with +9.5 GiB replicated static overhead on 141 GiB H200:
    # 8,192 tok stays <= 125 GiB (fits!); 12,976 tok cleanly falls back to DeepEP.
    peak_8k = estimated_sync_free_peak_gib(8192, extra_static_gib=NEMOTRON_REPLICATED_DDP_EXTRA_STATIC_GIB)
    assert peak_8k <= 125.0, f"8k peak {peak_8k:.1f} GiB exceeds 125 GiB H200 ceiling"
    assert sync_free_ep_fits_hbm(8192, 141.0, extra_static_gib=NEMOTRON_REPLICATED_DDP_EXTRA_STATIC_GIB) is True
    assert sync_free_ep_fits_hbm(12976, 141.0, extra_static_gib=NEMOTRON_REPLICATED_DDP_EXTRA_STATIC_GIB) is False


def test_untied_lm_head_is_bucket_zero_and_tied_stays_in_tail():
    model = _ToyNemotronModel(num_layers=6, tied=False)
    ignored = [layer.expert for layer in model.backbone.layers]
    ddp = ReplicatedNonExpertDDP(model, ignored_params=ignored, layers_per_bucket=3)
    assert model_uses_replicated_non_expert_ddp(model) is True
    assert model_uses_replicated_non_expert_ddp(model.backbone) is True

    # Bucket 0 holds untied lm_head (bf16); tail bucket holds embed_tokens (bf16), never mixed!
    lm_id = id(model.lm_head.weight)
    emb_id = id(model.backbone.embed_tokens.weight)
    bucket_param_ids = [{id(p) for p in b.params} for b in ddp.buckets]
    lm_bucket_idx = next(i for i, ids in enumerate(bucket_param_ids) if lm_id in ids)
    emb_bucket_idx = next(i for i, ids in enumerate(bucket_param_ids) if emb_id in ids)
    assert lm_bucket_idx < emb_bucket_idx, "Untied lm_head must launch before embed_tokens"
    assert lm_bucket_idx in (0, 1)
    assert emb_bucket_idx == len(ddp.buckets) - 1
    assert not any(id(p) in ids for p in ignored for ids in bucket_param_ids)

    # Tied lm_head stays with embed_tokens in the tail bucket.
    tied_model = _ToyNemotronModel(num_layers=4, tied=True)
    tied_ignored = [layer.expert for layer in tied_model.backbone.layers]
    tied_ddp = ReplicatedNonExpertDDP(tied_model, ignored_params=tied_ignored, layers_per_bucket=2)
    tied_ids = [{id(p) for p in b.params} for b in tied_ddp.buckets]
    assert id(tied_model.lm_head.weight) in tied_ids[-1]
    assert id(tied_model.lm_head.weight) not in tied_ids[0]


def _worker_parity_and_sr_invariance(rank: int, world_size: int, port: int, fp32_reduce: bool) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(123 + rank)
        model = _ToyNemotronModel(num_layers=6, tied=False)
        ignored = [layer.expert for layer in model.backbone.layers]
        ddp = install_replicated_non_expert_ddp(
            model, ignored_params=ignored, fp32_reduce=fp32_reduce, layers_per_bucket=2
        )

        ref_model = _ToyNemotronModel(num_layers=6, tied=False)
        with torch.no_grad():
            for p_ref, p in zip(ref_model.parameters(), model.parameters(), strict=True):
                p_ref.copy_(p)

        opt = AdamWBF16(
            decay_groups(model.named_parameters(), set(), 0.0), lr=1e-2, weight_decay=0.0, use_triton=False
        )

        # Simulate _warm_scorer backward + finish_backward + zero_grad before Step 1.
        warm_ids = torch.randint(0, 32, (2, 6))
        model(warm_ids).float().square().mean().backward()
        assert ddp.finish_backward() >= 1
        model.zero_grad(set_to_none=True)

        for step in range(3):
            torch.manual_seed(500 + step * 10 + rank)
            ids = torch.randint(0, 32, (2, 8))
            opt.zero_grad(set_to_none=True)
            ref_model.zero_grad(set_to_none=True)

            model(ids).float().square().mean().backward()
            ddp.finish_backward()

            ref_model(ids).float().square().mean().backward()
            with torch.no_grad():
                for (name, p_ref), (_, p) in zip(ref_model.named_parameters(), model.named_parameters(), strict=True):
                    if "expert" in name:
                        continue
                    g_ref = p_ref.grad
                    assert g_ref is not None and p.grad is not None
                    buf = g_ref.float() if (fp32_reduce and p.dtype != torch.float32) else g_ref.clone()
                    dist.all_reduce(buf, op=dist.ReduceOp.SUM)
                    buf.div_(world_size)
                    expected = buf.to(p.dtype)
                    assert torch.equal(p.grad, expected), f"step={step} grad mismatch on {name}"

            opt.step()
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if "expert" in name:
                        continue
                    peer = p.detach().clone()
                    dist.broadcast(peer, src=0)
                    assert torch.equal(p.detach(), peer), f"step={step} rank {rank} weight diverged on {name}"
                    st = opt.state[p]
                    for key in ("exp_avg", "exp_avg_sq"):
                        peer_st = st[key].detach().clone()
                        dist.broadcast(peer_st, src=0)
                        assert torch.equal(st[key].detach(), peer_st), f"step={step} {key} diverged on {name}"
                for p_ref, p in zip(ref_model.parameters(), model.parameters(), strict=True):
                    p_ref.copy_(p)

        # Verify grad_accum=2: disabled on microstep 1, enabled on microstep 2 -> bit-identical grads.
        opt.zero_grad(set_to_none=True)
        ddp.set_sync_enabled(False)
        model(torch.randint(0, 32, (2, 6))).float().square().mean().backward()
        assert ddp.finish_backward() == 0
        ddp.set_sync_enabled(True)
        model(torch.randint(0, 32, (2, 6))).float().square().mean().backward()
        assert ddp.finish_backward() >= 1
        for name, p in model.named_parameters():
            if "expert" in name:
                continue
            assert p.grad is not None
            peer_g = p.grad.detach().clone()
            dist.broadcast(peer_g, src=0)
            assert torch.equal(p.grad.detach(), peer_g), f"grad_accum=2 mismatch on {name}"
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("fp32_reduce", [False, True])
def test_nemotron_replicated_ddp_two_rank_parity_and_adamw_bf16_sr_invariance(fp32_reduce: bool) -> None:
    port = _free_port()
    mp.spawn(_worker_parity_and_sr_invariance, args=(2, port, fp32_reduce), nprocs=2, join=True)
