#!/usr/bin/env python
"""Dirty-only incremental weight sync skips untouched sub-towers bit-identically across live sessions and falls back
to 100% full pushes on first sync, session rotation, or failure."""

from __future__ import annotations

import datetime
import json
import os
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers import Qwen3Config, Qwen3ForCausalLM

import halo.trainers.grpo.rollout.weight_dirty_tracker as dirty_tracker
import halo.trainers.grpo.rollout.weight_push as weight_push
from halo.trainers.grpo.rollout.weight_dirty_tracker import clear_confirmed_sync_state
from halo.trainers.grpo.rollout.weight_push import sync_trainer_weights, sync_weights_to_client
from halo.weight_sync.clients.base import GroupMembershipLost
from halo.weight_sync.transport.packed_broadcast import packed_group_ends
from tests.common.gloo import run_gloo_ranks
from tests.common.models import TINY_QWEN3_CONFIG


class _FakeVLMBlock(nn.Module):
    def __init__(self, hidden: int = 8):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(hidden)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp.up_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp.down_proj = nn.Linear(hidden, hidden, bias=False)


class _FakeVisionBlock(nn.Module):
    def __init__(self, hidden: int = 8):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(hidden, hidden, bias=True)
        self.self_attn.k_proj = nn.Linear(hidden, hidden, bias=True)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(hidden, hidden, bias=True)
        self.mlp.fc2 = nn.Linear(hidden, hidden, bias=True)


class _FakeCompositeVLM(nn.Module):
    """Minimal composite VLM tree mirroring Muse Glimmer (vision_tower + projector + language_model + lm_head)."""

    def __init__(self, hidden: int = 8):
        super().__init__()
        self.model = nn.Module()
        self.model.vision_tower = nn.Module()
        self.model.vision_tower.layers = nn.ModuleList([_FakeVisionBlock(hidden)])
        self.model.multi_modal_projector = nn.Module()
        self.model.multi_modal_projector.linear_1 = nn.Linear(hidden, hidden, bias=False)
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Embedding(16, hidden)
        self.model.language_model.layers = nn.ModuleList([_FakeVLMBlock(hidden)])
        self.model.language_model.norm = nn.LayerNorm(hidden)
        self.lm_head = nn.Linear(hidden, 16, bias=False)


class _SessionSender:
    """In-memory engine state mirror tracking per-push sent names, session id, co-load groups, and restart/failure hooks."""

    REPORTS_INSTANCE_ID = True
    PROBES_GROUP_MEMBERSHIP = False

    def __init__(
        self,
        session_id: str | None = "sess-1",
        *,
        co_load_groups: tuple[tuple[str, ...], ...] = (),
        fail_on_finish: bool = False,
        rotate_on_first_param: str | None = None,
        raise_identity_lost: bool = False,
    ):
        self.sync_session_id = session_id
        self.CO_LOADED_PARAM_GROUPS = co_load_groups
        self._co_load_groups = co_load_groups
        self.fail_on_finish = fail_on_finish
        self.rotate_on_first_param = rotate_on_first_param
        self.raise_identity_lost = raise_identity_lost
        self.engine_weights: dict[str, torch.Tensor] = {}
        self.pushes: list[list[str]] = []
        self._current_push: list[str] = []
        self.finish_calls = 0
        self.abort_calls = 0
        self.verify_calls = 0

    def scope_co_load_groups(self, module_names) -> None:
        return None

    def verify_engine_identity(self) -> None:
        self.verify_calls += 1
        if self.raise_identity_lost:
            raise GroupMembershipLost("server restarted")

    def update_named_param(self, name: str, weights: torch.Tensor, *, owned: bool = False) -> None:
        if self.rotate_on_first_param is not None:
            self.sync_session_id = self.rotate_on_first_param
            self.rotate_on_first_param = None
        self._current_push.append(name)
        self.engine_weights[name] = weights.detach().clone()

    def finish_weight_update(self) -> None:
        self.finish_calls += 1
        if self.fail_on_finish:
            raise RuntimeError("simulated close failure")
        self.pushes.append(self._current_push)
        self._current_push = []

    def abort_weight_update(self) -> None:
        self.abort_calls += 1
        self._current_push = []


def _all_param_names(model: nn.Module) -> set[str]:
    return {name for name, _ in model.named_parameters()}


def _assert_engine_matches_model_bit_for_bit(model: nn.Module, sender: _SessionSender) -> None:
    expected = {name: param.detach() for name, param in model.named_parameters()}
    assert set(sender.engine_weights) == set(expected)
    for name, ref in expected.items():
        assert torch.equal(sender.engine_weights[name], ref), f"Mismatch for {name}"


def test_first_sync_pushes_all_then_incremental_skips_untouched_vision_tower_bit_identically():
    torch.manual_seed(0)
    model = _FakeCompositeVLM()
    sender = _SessionSender("sess-1")
    all_names = _all_param_names(model)
    vision_names = {n for n in all_names if "vision_tower" in n or "multi_modal_projector" in n}
    lang_names = all_names - vision_names

    # Step 1: initial sync MUST push 100% of parameters (vision + language).
    sync_weights_to_client(model, sender, is_main=True, is_tp_main=True, incremental=True)
    assert set(sender.pushes[0]) == all_names
    _assert_engine_matches_model_bit_for_bit(model, sender)

    # Step 2: mutate ONLY language-model weights (simulating text-only RL on Muse Glimmer).
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in lang_names:
                param.add_(0.05)

    sync_weights_to_client(model, sender, is_main=True, is_tp_main=True, incremental=True)
    assert set(sender.pushes[1]) == lang_names
    assert vision_names.isdisjoint(sender.pushes[1])
    _assert_engine_matches_model_bit_for_bit(model, sender)

    # Step 3: all-clean no-op step (0 params mutated) skips opening an engine update altogether.
    finishes_before = sender.finish_calls
    sync_weights_to_client(model, sender, is_main=True, is_tp_main=True, incremental=True)
    assert sender.finish_calls == finishes_before
    assert sender.verify_calls == 1
    _assert_engine_matches_model_bit_for_bit(model, sender)


def test_atomic_reload_group_pulls_siblings_for_vllm_layerwise_safety_while_skipping_other_blocks():
    torch.manual_seed(1)
    model = _FakeCompositeVLM()
    sender = _SessionSender("sess-atomic")

    sync_weights_to_client(model, sender, is_main=True, is_tp_main=True, incremental=True)
    # Mutate ONLY q_proj inside language_model.layers.0.self_attn.
    with torch.no_grad():
        model.model.language_model.layers[0].self_attn.q_proj.weight.add_(0.1)

    sync_weights_to_client(model, sender, is_main=True, is_tp_main=True, incremental=True)
    pushed = set(sender.pushes[1])
    expected_attn = {
        "model.language_model.layers.0.self_attn.q_proj.weight",
        "model.language_model.layers.0.self_attn.k_proj.weight",
        "model.language_model.layers.0.self_attn.v_proj.weight",
        "model.language_model.layers.0.self_attn.o_proj.weight",
    }
    assert pushed == expected_attn
    _assert_engine_matches_model_bit_for_bit(model, sender)


def test_co_load_group_partner_propagates_dirty_flag():
    torch.manual_seed(2)
    model = _FakeCompositeVLM()
    co_load = (("embed_tokens.weight", "norm.weight"),)
    sender = _SessionSender("sess-coload", co_load_groups=co_load)

    sync_weights_to_client(model, sender, is_main=True, is_tp_main=True, incremental=True)
    with torch.no_grad():
        model.model.language_model.embed_tokens.weight.add_(0.2)

    sync_weights_to_client(model, sender, is_main=True, is_tp_main=True, incremental=True)
    pushed = set(sender.pushes[1])
    assert "model.language_model.embed_tokens.weight" in pushed
    assert "model.language_model.norm.weight" in pushed
    assert "model.language_model.norm.bias" in pushed
    assert not any("vision_tower" in n for n in pushed)
    _assert_engine_matches_model_bit_for_bit(model, sender)


def test_peft_lora_mutation_marks_parent_base_and_atomic_group_dirty():
    torch.manual_seed(3)
    base = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG)).float()
    peft_model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=4, lora_alpha=8, target_modules=["q_proj"]))
    sender = _SessionSender("sess-peft")

    sync_weights_to_client(peft_model, sender, is_main=True, is_tp_main=True, incremental=True)
    full_count = len(sender.pushes[0])
    assert full_count > 10

    # Mutate ONLY layer 0's lora_B (base weight tensor itself is completely untouched!).
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "layers.0.self_attn.q_proj" in name and "lora_B" in name:
                param.add_(0.25)

    sync_weights_to_client(peft_model, sender, is_main=True, is_tp_main=True, incremental=True)
    pushed = set(sender.pushes[1])
    # Layer 0's self_attn projections are pushed (for vLLM qkv_proj safety), while layer 1 / MLP / embed are skipped.
    assert "model.layers.0.self_attn.q_proj.weight" in pushed
    assert "model.layers.0.self_attn.k_proj.weight" in pushed
    assert not any("layers.1." in name for name in pushed)
    assert not any("mlp." in name for name in pushed)
    assert len(pushed) < full_count


def test_session_rotation_and_mid_open_reconnect_force_full_push():
    torch.manual_seed(4)
    model = _FakeCompositeVLM()
    all_names = _all_param_names(model)
    sender = _SessionSender("sess-A")

    # Initial push on sess-A.
    sync_weights_to_client(model, sender, is_main=True, is_tp_main=True, incremental=True)
    assert set(sender.pushes[0]) == all_names

    # Explicit server restart / reconnect rotates session id before next sync -> MUST push 100%.
    sender.sync_session_id = "sess-B"
    sync_weights_to_client(model, sender, is_main=True, is_tp_main=True, incremental=True)
    assert set(sender.pushes[1]) == all_names

    # Mid-open silent server restart: session rotates during incremental push -> automatic full fallback push!
    with torch.no_grad():
        model.lm_head.weight.add_(0.3)
    sender.rotate_on_first_param = "sess-C"
    sync_weights_to_client(model, sender, is_main=True, is_tp_main=True, incremental=True)
    # pushes[2] was the incremental attempt during which the session rotated; pushes[3] is the automatic 100% fallback!
    assert set(sender.pushes[2]) == {"lm_head.weight"}
    assert set(sender.pushes[3]) == all_names
    _assert_engine_matches_model_bit_for_bit(model, sender)

    # Next sync on sess-C is already incremental again!
    with torch.no_grad():
        model.lm_head.weight.add_(0.1)
    sync_weights_to_client(model, sender, is_main=True, is_tp_main=True, incremental=True)
    assert set(sender.pushes[4]) == {"lm_head.weight"}


def test_failed_finish_and_default_non_incremental_mode_push_full():
    torch.manual_seed(5)
    model = _FakeCompositeVLM()
    all_names = _all_param_names(model)
    sender = _SessionSender("sess-fail")

    sync_weights_to_client(model, sender, is_main=True, is_tp_main=True, incremental=True)
    assert set(sender.pushes[0]) == all_names

    # Simulate a close failure -> confirmed state MUST be cleared so the next sync pushes 100%.
    with torch.no_grad():
        model.lm_head.weight.add_(0.05)
    sender.fail_on_finish = True
    with pytest.raises(RuntimeError, match="simulated close failure"):
        sync_weights_to_client(model, sender, is_main=True, is_tp_main=True, incremental=True)
    assert sender.abort_calls == 1

    sender.fail_on_finish = False
    sync_weights_to_client(model, sender, is_main=True, is_tp_main=True, incremental=True)
    assert set(sender.pushes[1]) == all_names

    # Default incremental=False (used by test_weight_push_exact.py) ALWAYS pushes 100% even with zero mutations.
    sync_weights_to_client(model, sender, is_main=True, is_tp_main=True)
    assert set(sender.pushes[2]) == all_names


class _IdentityRecordingSender(_SessionSender):
    """A sender logging when the sync starts and drops its engine identity read, and when it pushes."""

    def __init__(self, session_id: str):
        super().__init__(session_id)
        self.events: list[str] = []

    def prefetch_engine_identity(self) -> None:
        self.events.append("prefetch")

    def clear_prefetched_identity(self) -> None:
        self.events.append("clear")

    def update_named_param(self, name: str, weights: torch.Tensor, *, owned: bool = False) -> None:
        if not self.events or self.events[-1] != "send":
            self.events.append("send")
        super().update_named_param(name, weights, owned=owned)

    def finish_weight_update(self) -> None:
        self.events.append("finish")
        super().finish_weight_update()

    def abort_weight_update(self) -> None:
        self.events.append("abort")
        super().abort_weight_update()


def test_each_sync_reads_the_engine_identity_ahead_and_drops_the_read_once_the_update_closes():
    torch.manual_seed(7)
    model = _FakeCompositeVLM()
    sender = _IdentityRecordingSender("sess-identity")

    sync_weights_to_client(model, sender, is_main=True, is_tp_main=True, incremental=True)
    # Nothing changed: the all-clean push opens no update, and its unconsumed read is still dropped.
    sync_weights_to_client(model, sender, is_main=True, is_tp_main=True, incremental=True)
    assert sender.events == ["prefetch", "send", "finish", "clear", "prefetch", "clear"]

    sender.events.clear()
    sender.fail_on_finish = True
    with torch.no_grad():
        next(model.parameters()).add_(1.0)
    with pytest.raises(RuntimeError, match="simulated close failure"):
        sync_weights_to_client(model, sender, is_main=True, is_tp_main=True, incremental=True)
    assert sender.events == ["prefetch", "send", "finish", "abort", "clear"]


def test_noop_detects_silent_restart_via_identity_probe():
    torch.manual_seed(6)
    model = _FakeCompositeVLM()
    all_names = _all_param_names(model)
    sender = _SessionSender("sess-probe")

    sync_weights_to_client(model, sender, is_main=True, is_tp_main=True, incremental=True)
    assert set(sender.pushes[0]) == all_names

    # Zero local mutations, but identity probe detects restart -> refuses noop and pushes 100%.
    sender.raise_identity_lost = True
    sync_weights_to_client(model, sender, is_main=True, is_tp_main=True, incremental=True)
    assert set(sender.pushes[1]) == all_names


def _gloo_rank_dirty_consensus(rank: int, out_dir: str) -> None:
    torch.manual_seed(10)
    model = _FakeCompositeVLM()
    clear_confirmed_sync_state(model)
    sender = _SessionSender("sess-gloo") if rank == 0 else None
    trainer = SimpleNamespace(
        model=model,
        parallelism_config=SimpleNamespace(is_tp_mode=False, has_ep_group=False, is_expert_tp_mode=False),
        accelerator=SimpleNamespace(is_main_process=(rank == 0)),
        state=SimpleNamespace(global_step=1),
    )

    # Step 1: full sync across both ranks.
    sync_trainer_weights(trainer, sender)

    # Step 2: ONLY rank 1 mutates lm_head.weight (rank 0 does not touch anything!).
    if rank == 1:
        with torch.no_grad():
            model.lm_head.weight.add_(0.42)
    trainer.state.global_step = 2
    sync_trainer_weights(trainer, sender)

    if rank == 0:
        assert sender is not None
        with open(os.path.join(out_dir, "pushes.json"), "w") as handle:
            json.dump(sender.pushes, handle)


def test_multirank_gloo_dirty_consensus_catches_rank1_only_mutation(tmp_path):
    run_gloo_ranks(_gloo_rank_dirty_consensus, 2, str(tmp_path), pg_timeout=datetime.timedelta(seconds=20))
    pushes = json.loads((tmp_path / "pushes.json").read_text())
    assert len(pushes) == 2
    assert len(pushes[0]) > 10
    assert pushes[1] == ["lm_head.weight"]


def test_unread_group_instance_refuses_all_clean_noop():
    torch.manual_seed(7)
    model = _FakeCompositeVLM()
    all_names = _all_param_names(model)
    sender = _SessionSender("sess-unread")
    sender._group_instance = None

    sync_weights_to_client(model, sender, is_main=True, is_tp_main=True, incremental=True)
    assert set(sender.pushes[0]) == all_names
    # With _group_instance=None, verify_engine_identity cannot rule out a silent restart -> refuses noop, pushes 100%.
    sync_weights_to_client(model, sender, is_main=True, is_tp_main=True, incremental=True)
    assert set(sender.pushes[1]) == all_names


def test_static_sync_layout_cache_reuses_module_walk_across_steps(monkeypatch):
    model = _FakeCompositeVLM()
    sender = _SessionSender(session_id="sess-cache")
    walk_calls = 0
    orig_ancestors = dirty_tracker._module_list_ancestors

    def counting_ancestors(base):
        nonlocal walk_calls
        walk_calls += 1
        return orig_ancestors(base)

    monkeypatch.setattr(dirty_tracker, "_module_list_ancestors", counting_ancestors)
    # Step 1: full sync (no layout build needed).
    sync_weights_to_client(model, sender, is_main=True, is_tp_main=True, incremental=True)
    # Step 2: first incremental sync builds and caches the static layout once.
    with torch.no_grad():
        model.model.language_model.layers[0].self_attn.q_proj.weight.add_(0.01)
    sync_weights_to_client(model, sender, is_main=True, is_tp_main=True, incremental=True)
    # Step 3: second incremental sync reuses the cached static layout without re-walking modules.
    with torch.no_grad():
        model.model.language_model.layers[0].self_attn.q_proj.weight.add_(0.01)
    sync_weights_to_client(model, sender, is_main=True, is_tp_main=True, incremental=True)
    assert walk_calls == 1, f"expected 1 cached _module_list_ancestors walk, got {walk_calls}"


def test_the_packed_cuts_cover_only_the_dirty_params_a_skip_leaves(monkeypatch):
    """Dirty-skip picks the parameters first; the gathers' packed cuts, like the streamed manifest, are then taken
    over that subset alone, so the skip stacks with any HALO_WEIGHT_SYNC_PACKED_MB / _BUFFERS geometry."""
    torch.manual_seed(0)
    model = _FakeCompositeVLM()
    sender = _SessionSender("sess-1")
    calls: list[tuple[list[str], set[int] | None]] = []
    real = weight_push.iter_gathered_dense_weights

    def recording(items, *args, **kwargs):
        calls.append(([name for name, _ in items], kwargs.get("group_ends")))
        return real(items, *args, **kwargs)

    monkeypatch.setattr(weight_push, "iter_gathered_dense_weights", recording)
    sync_weights_to_client(model, sender, is_main=True, is_tp_main=True, incremental=True)
    lang = {n for n in _all_param_names(model) if "vision_tower" not in n and "multi_modal_projector" not in n}
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in lang:
                param.add_(0.05)
    sync_weights_to_client(model, sender, is_main=True, is_tp_main=True, incremental=True)

    (first_names, first_ends), (dirty_names, dirty_ends) = calls
    assert set(first_names) == _all_param_names(model) and set(dirty_names) == lang
    params = dict(model.named_parameters())
    for names, ends in ((first_names, first_ends), (dirty_names, dirty_ends)):
        assert ends == packed_group_ends([params[n].numel() * params[n].element_size() for n in names])
    _assert_engine_matches_model_bit_for_bit(model, sender)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
