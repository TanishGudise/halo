#!/usr/bin/env python
"""Varlen unpadded micro-batch scoring, concurrent TrlVLLMClient /tokenize, batched fast reasoning counts, and
host-padded step batch stacking."""

from __future__ import annotations

import threading
import types

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, PretrainedConfig

from halo.environments.episodes.messages import Message, Trajectory
from halo.environments.rollouts.episode_loop import RolloutResult
from halo.trainers.grpo.environmental.reasoning import batch_reasoning_token_counts, reasoning_token_counts
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from halo.trainers.grpo.environmental.trajectory_tokenize import TurnRow
from halo.trainers.grpo.logprob_scoring import (
    ChunkedGRPOLogprobsMixin,
    CompletionTerm,
    _packed_markers_for,
)
from halo.trainers.grpo.rollout.trl_vllm_client import TrlVLLMClient
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model
from tests.common.weight_sync import offline_client


class _JsonReply:
    def __init__(self, payload: dict):
        self._payload = payload

    def json(self) -> dict:
        return self._payload


class _ScoringHost(ChunkedGRPOLogprobsMixin):
    temperature = 1.0

    def __init__(self, model: torch.nn.Module, *, chunked: bool = False):
        self.model = model
        self.args = types.SimpleNamespace(per_device_train_batch_size=4, per_device_eval_batch_size=4)
        self._use_chunked_grpo_logprobs = chunked
        self.accelerator = types.SimpleNamespace(unwrap_model=lambda m: m, is_main_process=False)
        self.full_logits_calls = 0

    def _full_logits_logps(self, model, input_ids, attention_mask, logits_to_keep, **kwargs):
        self.full_logits_calls += 1
        return torch.zeros(input_ids.size(0), logits_to_keep), None, None


def _tiny_llama(attn_impl: str) -> LlamaForCausalLM:
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    model = LlamaForCausalLM(config).eval()
    model.config._attn_implementation = attn_impl
    model.model.config._attn_implementation = attn_impl
    return model


def test_packed_markers_adds_cu_seq_lens_for_flash_attention_only():
    llama_fa4 = _tiny_llama("flash_attention_4")
    llama_sdpa = _tiny_llama("sdpa")
    assert _packed_markers_for(llama_fa4).cu_seq_lens is True
    assert _packed_markers_for(llama_sdpa).cu_seq_lens is False


def test_varlen_microbatch_support_matches_packed_rules():
    host = _ScoringHost(_tiny_llama("sdpa"))

    gpt_oss_fa4 = tiny_family_model(TINY_MOE_FAMILIES["gpt_oss"])
    gpt_oss_fa4.config._attn_implementation = "flash_attention_4"
    assert host._supports_varlen_microbatch(gpt_oss_fa4) is True

    # Switching attn_implementation on the same model instance must invalidate the cache.
    gpt_oss_fa4.config._attn_implementation = "flash_attention_2"
    assert host._supports_varlen_microbatch(gpt_oss_fa4) is False, "live sinks require flash_attention_4"

    assert host._supports_varlen_microbatch(_tiny_llama("flash_attention_2")) is True
    assert host._supports_varlen_microbatch(_tiny_llama("sdpa")) is False

    # Unmeasured config (even on flash_attention_4) must be refused to prevent cross-document leakage.
    unmeasured = types.SimpleNamespace(config=PretrainedConfig())
    unmeasured.config._attn_implementation = "flash_attention_4"
    assert host._supports_varlen_microbatch(unmeasured) is False
    assert host._supports_varlen_microbatch(None) is False

    # Cross-node RDMA EP must disable unbudgeted multi-row flattening to respect GIN_MAX_TOKENS_PER_RANK.
    host.parallelism_config = types.SimpleNamespace(ep_size=8, requires_rdma=True)
    assert host._supports_varlen_microbatch(_tiny_llama("flash_attention_4")) is False


def test_dense_last_hidden_state_flattens_multi_row_varlen_and_passes_cu_seq_lens(monkeypatch):
    # Use eager math underneath while simulating a varlen-admitted model so the test runs on CPU without FA kernels.
    model = _tiny_llama("eager")
    host = _ScoringHost(model, chunked=True)
    input_ids = torch.tensor([[11, 12, 13, 21, 22, 23, 24], [0, 14, 15, 25, 26, 0, 0]])
    attention_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1], [0, 1, 1, 1, 1, 0, 0]])
    completion_mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool)
    ltk = 4

    with torch.no_grad():
        per_row_logps, _, _ = host._chunked_logps_impl(model, input_ids, attention_mask, ltk, 1, False)

    seen_calls: list[tuple[tuple[int, ...], list[int] | None]] = []
    orig_packed = host._packed_hidden_state

    def spy_packed(unwrapped, rows):
        seen_calls.append((tuple(rows.input_ids.shape), rows.kwargs.get("cu_seq_lens_q", None)))
        stripped = rows._replace(kwargs={})
        prev_attn = unwrapped.config._attn_implementation
        unwrapped.config._attn_implementation = "eager"
        unwrapped.model.config._attn_implementation = "eager"
        try:
            return orig_packed(unwrapped, stripped)
        finally:
            unwrapped.config._attn_implementation = prev_attn
            unwrapped.model.config._attn_implementation = prev_attn

    monkeypatch.setattr(host, "_supports_varlen_microbatch", lambda _m: True)
    monkeypatch.setattr(host, "_packed_hidden_state", spy_packed)
    model.config._attn_implementation = "flash_attention_4"
    try:
        with torch.no_grad():
            packed_logps, _, _ = host._chunked_logps_impl(model, input_ids, attention_mask, ltk, 4, False)
    finally:
        model.config._attn_implementation = "eager"

    assert len(seen_calls) == 1, f"expected 1 packed backbone call for 2 rows, got {len(seen_calls)}"
    shape, cu = seen_calls[0]
    assert shape == (1, 11)  # 7 + 4 real tokens
    assert cu is not None and cu.tolist() == [0, 7, 11]
    torch.testing.assert_close(packed_logps[completion_mask], per_row_logps[completion_mask], atol=1e-5, rtol=1e-5)
    assert torch.count_nonzero(packed_logps[~completion_mask]) == 0


def test_auto_varlen_routes_full_logits_text_batches_to_chunked_and_respects_guards(monkeypatch):
    model = _tiny_llama("eager")
    host = _ScoringHost(model, chunked=False)
    ids = torch.tensor([[11, 12, 13, 21, 22], [0, 14, 15, 25, 0]])
    mask = torch.tensor([[1, 1, 1, 1, 1], [0, 1, 1, 1, 0]])

    chunked_calls = 0

    def fake_chunked(m, input_ids, attention_mask, ltk, batch_size, compute_entropy):
        nonlocal chunked_calls
        chunked_calls += 1
        return torch.zeros(input_ids.size(0), ltk), None

    monkeypatch.setattr(host, "_chunked_completion_logps", fake_chunked)
    monkeypatch.setattr(host, "_supports_varlen_microbatch", lambda _m: True)

    # 1. Text-only varlen-safe model routes automatically even with use_chunked_grpo_logprobs=False.
    assert host._trains_rows_densely is True
    host._get_per_token_logps_and_entropies(model, ids, mask, 2)
    assert chunked_calls == 1 and host.full_logits_calls == 0

    # 2. Armed completion term keeps the full-logits path (which captures full [B, C, V] logits).
    term = CompletionTerm(torch.ones(2, 2, dtype=torch.bool), lambda h, x, p: torch.zeros(len(p)))
    with host._scoring_with_completion_term(term):
        host._get_per_token_logps_and_entropies(model, ids, mask, 2)
    assert chunked_calls == 1 and host.full_logits_calls == 1

    # 3. Modality inputs (pixel_values) keep the full-logits path.
    host._get_per_token_logps_and_entropies(model, ids, mask, 2, pixel_values=torch.zeros(2, 3))
    assert chunked_calls == 1 and host.full_logits_calls == 2

    # 4. Active entropy bonus must keep TRL's differentiable full-logits path.
    host.args.entropy_coef = 0.01
    assert host._trains_rows_densely is False
    host._get_per_token_logps_and_entropies(model, ids, mask, 2, compute_entropy=True)
    assert chunked_calls == 1 and host.full_logits_calls == 3


def test_trl_vllm_client_overlaps_tokenize_with_completions_and_deduplicates():
    # A 2-party barrier proves /tokenize and /v1/completions execute concurrently (sequential code would timeout).
    barrier = threading.Barrier(2, timeout=5.0)
    tokenize_calls: list[str] = []

    def request(method, path, *, retry, json, **_):
        if path == "/tokenize":
            assert (method, retry) == ("POST", True)
            if not tokenize_calls:
                barrier.wait()
            tokenize_calls.append(json["prompt"])
            return _JsonReply({"tokens": [ord(c) for c in json["prompt"]]})
        assert (method, path, retry) == ("POST", "/v1/completions", False)
        barrier.wait()
        return _JsonReply(
            {
                "choices": [
                    {"index": i, "token_ids": [99], "logprobs": {"token_logprobs": [-0.5]}}
                    for i in range(len(json["prompt"]))
                ]
            }
        )

    client = offline_client(TrlVLLMClient)
    client.request = request
    out = client.generate(["ab", "ab", "cd", [1, 2]])

    assert tokenize_calls == ["ab", "cd"], "duplicate string prompts must be tokenized once"
    assert out["prompt_ids"] == [[97, 98], [97, 98], [99, 100], [1, 2]]
    assert out["completion_ids"] == [[99]] * 4


def test_trl_vllm_client_joins_and_cancels_tokenize_thread_on_completion_error():
    started = threading.Event()
    finished = threading.Event()
    tok_threads: list[threading.Thread] = []
    seen_prompts: list[str] = []

    def request(method, path, **kwargs):
        if path == "/tokenize":
            tok_threads.append(threading.current_thread())
            seen_prompts.append(kwargs["json"]["prompt"])
            started.set()
            finished.wait(timeout=5.0)
            return _JsonReply({"tokens": [1, 2]})
        started.wait(timeout=5.0)
        finished.set()
        raise RuntimeError("completions failed")

    client = offline_client(TrlVLLMClient)
    client.request = request
    with pytest.raises(RuntimeError, match="completions failed"):
        client.generate(["hello", "world"])
    assert len(tok_threads) == 1 and not tok_threads[0].is_alive()
    assert seen_prompts == ["hello"], "remaining prompts must be cancelled once /v1/completions fails"


def test_batch_reasoning_token_counts_batches_on_fast_tokenizer_and_matches_single():
    class _FastTokenizer:
        is_fast = True

        def __init__(self):
            self.calls = 0

        def __call__(self, text, *, add_special_tokens=False):
            assert add_special_tokens is False
            self.calls += 1
            if isinstance(text, list):
                return {"input_ids": [[1] * len(item) for item in text]}
            return {"input_ids": [1] * len(text)}

    class _SlowTokenizer(_FastTokenizer):
        is_fast = False

    trajs = [
        Trajectory(messages=[Message.user("q"), Message.assistant("a", thinking="abc"), Message.assistant("b")]),
        None,
        Trajectory(messages=[Message.assistant("c", thinking="defgh")]),
    ]
    fast, slow = _FastTokenizer(), _SlowTokenizer()

    fast_counts = batch_reasoning_token_counts(fast, trajs)
    slow_counts = batch_reasoning_token_counts(slow, trajs)
    single_counts = [reasoning_token_counts(_SlowTokenizer(), t) for t in trajs]

    assert fast_counts == slow_counts == single_counts == [[3, 0], [], [5]]
    assert fast.calls == 1, "fast tokenizer must encode all thinking traces in one batch call"
    assert slow.calls == 2, "non-fast tokenizer must preserve per-trace calls"

    # No thinking traces -> zero tokenizer calls.
    empty_tok = _FastTokenizer()
    empty_res = [RolloutResult(prompt="q", trajectory=Trajectory(messages=[Message.assistant("a")]))]
    assert batch_reasoning_token_counts(empty_tok, [r.trajectory for r in empty_res]) == [[0]]
    assert empty_tok.calls == 0


def test_host_padded_stack_rows_matches_device_pad_with_zero_tensor_bool_reads(monkeypatch):
    rows = [
        TurnRow(
            prompt_ids=torch.tensor([1, 2]),
            completion_ids=torch.tensor([10, 11, 12]),
            loss_mask=torch.tensor([1, 0, 1], dtype=torch.bool),
            sampling_logps=torch.tensor([-0.1, -0.2, -0.3]),
            turn_routing=None,
            negative_only=False,
        ),
        TurnRow(
            prompt_ids=torch.tensor([3]),
            completion_ids=torch.tensor([20, 21]),
            loss_mask=torch.tensor([0, 0], dtype=torch.bool),
            sampling_logps=None,
            turn_routing=None,
            negative_only=True,
        ),
        TurnRow(
            prompt_ids=torch.tensor([4, 5, 6]),
            completion_ids=torch.tensor([30, 31, 32, 33, 34]),
            loss_mask=torch.tensor([0, 1, 0, 0, 1], dtype=torch.bool),
            sampling_logps=torch.tensor([-0.4, -0.5, -0.6, -0.7, -0.8]),
            turn_routing=None,
            negative_only=False,
        ),
    ]
    host = types.SimpleNamespace(
        pad_token_id=99, _is_correction=True, async_config=types.SimpleNamespace(score_centering_top_k=None)
    )

    reads = []
    real_bool = torch.Tensor.__bool__
    monkeypatch.setattr(torch.Tensor, "__bool__", lambda t: reads.append(tuple(t.shape)) or real_bool(t))
    step = DistributedAsyncEnvironmentalGRPOTrainer._stack_rows(host, rows, torch.device("cpu"))
    monkeypatch.undo()

    assert not reads
    assert step.prompt_ids.tolist() == [[99, 1, 2], [99, 99, 3], [4, 5, 6]]
    assert step.prompt_mask.tolist() == [[False, True, True], [False, False, True], [True, True, True]]
    assert step.completion_ids.tolist() == [[10, 11, 12, 99, 99], [20, 21, 99, 99, 99], [30, 31, 32, 33, 34]]
    assert step.tool_mask.tolist() == [
        [True, False, True, False, False],
        [False, False, False, False, False],
        [False, True, False, False, True],
    ]
    assert step.completion_mask.tolist() == [
        [True, True, True, False, False],
        [False, False, False, False, False],
        [True, True, True, True, True],
    ]
    assert step.has_sampling.tolist() == [True, False, True]
    assert step.negative_only.tolist() == [False, True, False]
    assert step.logits_to_keep == 5
    torch.testing.assert_close(
        step.sampling_logps,
        torch.tensor([[-0.1, -0.2, -0.3, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0], [-0.4, -0.5, -0.6, -0.7, -0.8]]),
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
