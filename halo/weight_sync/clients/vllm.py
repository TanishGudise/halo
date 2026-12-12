"""Weight sync to a vLLM server: the trainer joins as rank 0 over the vendored pynccl bootstrap and streams
packed broadcasts into a layerwise reload. The vllm package is never imported."""

import contextlib
import json
import logging
import math
import queue
import re
import sys
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from functools import partial
from typing import NamedTuple, NoReturn

import requests
import torch
from torch.distributed.tensor import DTensor

from halo.env import parse_flag
from halo.models.moe.family_specs import INKLING2, INKLING2_ATTENTION_LINEARS, MUSE_SPARK
from halo.weight_sync.chunking import WEIGHT_SYNC_CHUNK_BYTES, describe_chunk
from halo.weight_sync.clients.base import (
    CLEANUP_TIMEOUT_S,
    GENERATION_PROBE_TIMEOUT_S,
    GROUP_FORMATION_TIMEOUT_S,
    HTTP_PROBE_TIMEOUT_S,
    RESCORE_TIMEOUT_S,
    RUNTIME_ADAPTER_ROUTES_FACT,
    SERVER_ERROR_GRACE_S,
    EngineImage,
    ServedBase,
    ServerFlags,
    WeightSyncClientBase,
    pick_launch_facts,
    unservable_bailing_model_types,
)
from halo.weight_sync.clients.server_calls import AsyncCall, announced_wait
from halo.weight_sync.staging import PackedChunkStager, StagedChunk
from halo.weight_sync.transport.bounded_waits import CHUNK_SYNC_TIMEOUT_S
from halo.weight_sync.transport.packed_broadcast import (
    PACKED_BUFFER_BYTES,
    PACKED_NUM_BUFFERS,
    STREAM_SLICE_BYTES,
    broadcast_packed,
    broadcast_packed_buffer,
    clear_packed_ring,
    hold_for_stream,
    materialize_packed_group,
    packed_group_ends,
)
from halo.weight_sync.transport.pynccl import PyNcclCommunicator, UniqueIdStore
from halo.weight_sync.transport.rendezvous import RendezvousListener

logger = logging.getLogger(__name__)

# Cap per streaming /update_weights declaration so even 400B+ pushes stay well below CHUNK_SYNC_TIMEOUT_S while
# medium models (<=64 GiB) ride one single RPC with full double-buffered overlap.
_STREAM_MAX_DECLARED_BYTES = STREAM_SLICE_BYTES
# Packed buffers the producer may queue ahead of the broadcast worker: at least one per packed stream, more while the
# sync GPU affords them, so gathering runs on through the engine's identity read, pause and session open.
_STREAM_QUEUE_MAX_BUFFERS = 16
_STREAM_QUEUE_FREE_FRACTION = 0.25
# A slice's declare and finish and the closing sentinel share the queue with the buffers.
_STREAM_QUEUE_CONTROL_SLOTS = 3

# The oldest wire this client speaks; the packed geometry rides /init_weight_transfer_engine, never an update.
_MIN_SERVER_VERSION = (0, 32, 0)
# The route's first call collects the host's environment, once.
_SERVER_INFO_TIMEOUT_S = 60.0
# docker/vllm/patches/vllm_image_identity_patch.py declares it, as ``<engine build>|<patch>,<patch>,...``; a test pins
# the two together.
_IDENTITY_KEY = "VLLM_HALO_PATCHES"
# Listed on /server_info as the server reads it; this client never reads its own environment for it.
_STRICT_TOOL_CALLING_KEY = "VLLM_ENFORCE_STRICT_TOOL_CALLING"
# Without it the server registers no runtime adapter route, and a load answers 404.
_RUNTIME_LORA_KEY = "VLLM_ALLOW_RUNTIME_LORA_UPDATING"
_TOKEN_ID_PREFIX = "token_id:"
# Short GIL switch quantum during streaming pushes so Python's default 5 ms quantum never stalls the broadcast worker.
_STREAM_SWITCH_INTERVAL_S = 0.0005


class StreamWaits(NamedTuple):
    """Seconds each side of a streamed sync spent waiting on the other, and the queue between them."""

    producer: float  # the trainer, on a full queue: the sender (the engine) was behind
    sender: float  # the broadcast worker, on an empty queue: the trainer was behind
    open: float  # the broadcast worker, on the engine's identity read, pause and session open
    queue_buffers: int
    pre_opened: bool = False


def log_stream_phases(
    started: float, produced: float, drained: float, closed: float, resumed: float, waits: StreamWaits
) -> None:
    """One INFO line per streamed sync, from ``time.perf_counter`` stamps: ``produce`` gathers and packs (the trainer,
    including its waits on a full queue), ``drain`` waits for the last broadcasts and the engine's ``load_weights``
    reply, ``close`` is the engine's ``/finish_weight_update`` (the layerwise reload's end), ``resume`` lifts the
    pause. Then the waits: ``producer_wait`` large means the engine side sets the pace, ``sender_wait`` large means the
    trainer does."""
    logger.info(
        "vLLM weight sync phases: produce %.1f ms, drain %.1f ms, close %.1f ms, resume %.1f ms; "
        "producer_wait %.1f ms, sender_wait %.1f ms, open_wait %.1f ms%s, queue %d buffers",
        (produced - started) * 1e3,
        (drained - produced) * 1e3,
        (closed - drained) * 1e3,
        (resumed - closed) * 1e3,
        waits.producer * 1e3,
        waits.sender * 1e3,
        waits.open * 1e3,
        " (pre-opened)" if waits.pre_opened else "",
        waits.queue_buffers,
    )


class VLLMWeightSyncClient(WeightSyncClientBase):
    BACKEND_KEY = "vllm"
    BACKEND_NAME = "vLLM"
    ENGINE_RELEASE = "vLLM 0.32.0"
    # The two tags Dockerfile.vllm builds, with the engine build each one's build asserts (docker/vllm/verify_image.py).
    # Inkling 2 is served from vLLM's Inkling 2 build alone, and no other family is.
    IMAGE = EngineImage(tag="halo:vllm-0.32.0", build="0.32.0", make_target="make build-vllm")
    INKLING2_IMAGE = EngineImage(
        tag="halo:vllm-0.1.dev25249", build="0.1.dev25249+gb974b306f", make_target="make build-vllm-inkling2"
    )
    FAMILY_IMAGES = dict.fromkeys(INKLING2.model_types, INKLING2_IMAGE)
    GROUP_HOST_ENV = "VLLM_GROUP_HOST"
    REPORTS_INSTANCE_ID = True
    CHUNK_STAGER = PackedChunkStager
    PAUSE_ENDPOINT = "/pause"
    # mode=keep resumes in-flight generations under the new weights (the staleness the IS ratio corrects);
    # vLLM's default abort returns each as a fragment with an ordinary stop reason.
    PAUSE_REQUEST = {"params": {"mode": "keep"}}
    RESUME_ENDPOINT = "/resume"
    SESSION_OPEN_ENDPOINT = "/start_weight_update"
    SESSION_CLOSE_ENDPOINT = "/finish_weight_update"
    # Layerwise reload: a failed chunk also ends the engine's session, so no close can restore the model after it.
    SESSION_OPEN_UNLOADS_MODEL = True
    EARLY_OPENS = True
    IMAGE_REMEDY = (
        "Serve from the toolkit's vLLM image (make build-vllm), and keep its PYTHONPATH, which loads the patches."
    )
    MOE_BACKEND_FLAG = "--moe-backend triton (VLLM_MOE_BACKEND)"
    CONTEXT_WINDOW_FLAG = "--max-model-len"
    REASONING_PARSER_FLAG = "--reasoning-parser (VLLM_REASONING_PARSER)"
    ADAPTER_LOADED_LIMIT_FLAG = "--max-cpu-loras"
    ADAPTER_BATCH_LIMIT_FLAG = "--max-loras"
    ADAPTER_FLAGS_REMEDY = (
        "Serve with --enable-lora, --max-lora-rank, --max-loras and --max-cpu-loras (VLLM_EXTRA_ARGS of the vLLM compose "
        "service)"
    )
    TOOL_PARSER_FLAG = "--enable-auto-tool-choice --tool-call-parser (VLLM_TOOL_PARSER)"
    CHAT_TEMPLATE_FLAG = "--chat-template (VLLM_CHAT_TEMPLATE)"
    # Lifted for a family whose spec lists this backend in ``adapter_sync_backends``.
    ADAPTER_SYNC_REFUSAL = (
        f"{ENGINE_RELEASE}'s decode with an adapter served ran over 5% slower than the merged weights on the model "
        f"measured, so it serves as an adapter only a family with no merged alternative that an engine run validated"
    )
    ADAPTER_NEEDS_DIRECTORY = True
    # The runtime routes, which the server takes with VLLM_ALLOW_RUNTIME_LORA_UPDATING=True.
    ADAPTER_DIRECTORY_LOAD_ROUTE = "/v1/load_lora_adapter"
    ADAPTER_UNLOAD_ROUTE = "/v1/unload_lora_adapter"
    # The executor raises at the first worker's refusal and leaves the other workers' replies queued for the next call.
    ADAPTER_REFUSED_LOAD_REMEDY = (
        ". At a tensor-parallel size above 1, restart the server before the next load, which its workers would "
        "answer with this refusal"
    )
    # The adapted names the engine's packed LoRA layers take. Inkling 2's attention projections are the linears of its
    # projection modules (transformers 5.24), and the engine packs q/k/v/r into qkvr itself.
    ADAPTER_SERVABLE_MODULES = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        *INKLING2_ATTENTION_LINEARS,
    )
    # Inkling 2's quantized experts take an adapter with Halo's source patch (docker/vllm/patches/patch_vllm_inkling2.py).
    ADAPTER_EXPERT_MODEL_TYPES = frozenset(INKLING2.model_types)
    UNSERVABLE_MODEL_TYPES = {
        "zaya": f"{ENGINE_RELEASE} ships no Zaya implementation (agent-docs/models/zaya.md)",
        "mistral4": (
            f"{ENGINE_RELEASE} registers no Mistral4ForCausalLM and maps no mistral4 model_type, so the "
            "composite loader has no class for the text tower a toolkit export writes "
            "(agent-docs/models/mistral4.md#serving)"
        ),
        "deepseek_v4": (
            f"{ENGINE_RELEASE}'s deepseek_v4 loader maps per-expert w1/w2/w3 names where the gather emits the fused pair"
        ),
        **unservable_bailing_model_types(ENGINE_RELEASE),
        **dict.fromkeys(
            MUSE_SPARK.model_types,
            f"{ENGINE_RELEASE} registers no Muse Spark class, and its transformers maps no muse_spark model_type; "
            "train it with offline GRPO, which needs no server (agent-docs/models/muse-spark.md#serving)",
        ),
    }
    # The Laguna loader registers the bias under an internal name and skips the exported hub key.
    DROPPED_BALANCING_BIAS_MODEL_TYPES = frozenset({"laguna"})
    UNENFORCEABLE_THINKING_BUDGET_MODEL_TYPES = {
        "mistral4": (
            f"{ENGINE_RELEASE} serves it with its mistral_common tokenizer, which encodes the [THINK] and [/THINK] "
            "markers as plain text while the model writes them as control tokens"
        ),
    }
    INTERRUPTED_UPDATE_STATE = (
        "a model that is part old weights and part new, with any layer that straddled the last chunk "
        "boundary materialized from UNINITIALIZED storage by the layerwise reload"
    )
    LAUNCH_FACTS = {
        "tensor_parallel_size": ("parallel_config", "tensor_parallel_size"),
        "data_parallel_size": ("parallel_config", "data_parallel_size"),
        "pipeline_parallel_size": ("parallel_config", "pipeline_parallel_size"),
        "expert_parallel": ("parallel_config", "enable_expert_parallel"),
        "max_num_seqs": ("scheduler_config", "max_num_seqs"),
        "max_num_batched_tokens": ("scheduler_config", "max_num_batched_tokens"),
        "attention_backend": ("attention_config", "backend"),
        "compilation_mode": ("compilation_config", "mode"),
        "cudagraph_mode": ("compilation_config", "cudagraph_mode"),
        "max_lora_rank": ("lora_config", "max_lora_rank"),
        "max_loras_per_batch": ("lora_config", "max_loras"),
        "max_loaded_loras": ("lora_config", "max_cpu_loras"),
    }
    _INIT_LOG = "NCCL init: inference_ws={engine_ws}, master={master}:{port}, listening on {bind}"
    _READY_LOG = "NCCL weight transfer initialized"
    FORMATION_STEP = "NCCL group formation"
    _FORMATION_FAILURE = (
        "Weight-transfer group formation failed (advertised master {master}:{port}; vLLM server {url}). If the "
        "vLLM node cannot reach that address, set {env} to an interface routable from the vLLM server (and "
        "NCCL_SOCKET_IFNAME for the data plane on multi-homed hosts)."
    )

    @classmethod
    def image_remedy(cls, model_types: Iterable[str]) -> str:
        image = cls.image_for(model_types)
        return f"Serve from {image.tag} ({image.make_target}), and keep its PYTHONPATH, which loads the patches."

    @classmethod
    def adapter_request_model(cls, base_model: str, adapter: str) -> str:
        """vLLM serves a loaded adapter under its own name."""
        return adapter

    def served_base(self) -> ServedBase:
        info = self.request(
            "GET", "/server_info", retry=True, timeout=_SERVER_INFO_TIMEOUT_S, params={"config_format": "json"}
        ).json()
        model = (info.get("vllm_config") or {}).get("model_config", {})
        return ServedBase(
            model_id=self.served_model_id(),
            path=(model.get("model") or "").rstrip("/") or None,
            revision=model.get("revision") or None,
        )

    @classmethod
    def is_adapter_missing(cls, error: str, adapter: str) -> bool:
        """Matches the engine's 404 for a request naming an adapter it does not hold."""
        return re.search(rf"The model `{re.escape(adapter)}` does not exist", error) is not None

    def read_server_flags(self) -> ServerFlags:
        info = self.request(
            "GET", "/server_info", retry=False, timeout=_SERVER_INFO_TIMEOUT_S, params={"config_format": "json"}
        ).json()
        env, config = info.get("vllm_env", {}), info.get("vllm_config")
        config = config if isinstance(config, dict) else {}
        model = config.get("model_config", {})
        build, separator, patches = str(env.get(_IDENTITY_KEY) or "").partition("|")
        engine_build = build if separator and build and patches else None
        return ServerFlags(
            # A row that names no build, or a build neither tag pins, is not an image this client's wire is checked on.
            toolkit_image=engine_build in {image.build for image in (self.IMAGE, *self.FAMILY_IMAGES.values())},
            engine_build=engine_build,
            moe_backend=config.get("kernel_config", {}).get("moe_backend"),
            reasoning_parser=config.get("structured_outputs_config", {}).get("reasoning_parser"),
            strict_tool_calling=env.get(_STRICT_TOOL_CALLING_KEY),
            captures_routing=config.get("aux_output_config", {}).get("enable_return_routed_experts"),
            dtype=model.get("dtype"),
            quantization=(model["quantization"] or "") if "quantization" in model else None,
            instance_id=config.get("instance_id"),
            pipeline_stages=config.get("parallel_config", {}).get("pipeline_parallel_size"),
            # The scale is read off config.llama_4_scaling, which only the params.json (Mistral-format) config sets.
            # The reply names the launch flag, not the format ``auto`` resolved to, so only ``mistral`` is known scaled.
            scales_llama_4_queries=model["config_format"] == "mistral" if "config_format" in model else None,
            extras={
                **pick_launch_facts(config, self.LAUNCH_FACTS),
                "enable_lora": bool(config.get("lora_config")),
                **(
                    {RUNTIME_ADAPTER_ROUTES_FACT: parse_flag(str(env[_RUNTIME_LORA_KEY])) is True}
                    if _RUNTIME_LORA_KEY in env
                    else {}
                ),
            },
        )

    def reports_sampled_token_ids(self) -> bool | None:
        """``--return-tokens-as-token-ids`` shows on no reply field but the logprobs themselves."""
        reply = self.request(
            "POST",
            "/v1/chat/completions",
            retry=True,
            timeout=GENERATION_PROBE_TIMEOUT_S,
            json={
                "model": self.served_model_id(),
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 1,
                "logprobs": True,
            },
        ).json()
        return reply["choices"][0]["logprobs"]["content"][0]["token"].startswith(_TOKEN_ID_PREFIX)

    def accepts_tool_requests(self) -> bool | None:
        """Without a parser the renderer answers a tool-bearing request with a 400 naming it; ``tools`` needs no
        ``tool_choice``, which defaults to ``auto`` as on every rollout. Any other 400 is another fault's."""
        reply = self.request(
            "POST",
            "/v1/chat/completions",
            retry=True,
            timeout=GENERATION_PROBE_TIMEOUT_S,
            check=False,
            json={
                "model": self.served_model_id(),
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 1,
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "probe",
                            "description": "Probe.",
                            "parameters": {"type": "object", "properties": {}},
                        },
                    }
                ],
            },
        )
        return not (reply.status_code == 400 and "--tool-call-parser" in reply.text)

    def read_engine_layout(self, *, require: bool) -> tuple[int, int]:
        # An engine off this wire, off this image, paused or generation-wedged is reported before the group forms.
        try:
            flags = self.read_server_flags()
        except (requests.exceptions.RequestException, ValueError) as e:
            # As in the preflights, a report that cannot be read refuses nothing; a group needs the launch id, though.
            logger.warning(f"Could not read {self.base_url}/server_info, so its image goes unchecked: {e}")
            flags = None
        if require and (flags is None or flags.engine_build is None):
            # No identity row read: upstream vLLM or an unreadable report, which shows the wire it speaks by its version.
            self._check_server_version()
        if require and flags is not None:
            self._require_toolkit_image(flags)
            self._group_instance = flags.instance_id
        if require:
            self.probe_generation()
        reply = self.request("GET", "/get_world_size", retry=False, timeout=HTTP_PROBE_TIMEOUT_S).json()
        return reply["world_size"], (flags.pipeline_stages if flags else None) or 1

    def request_engine_join(
        self, master_address: str, port: int, world_size: int, rank_offset: int, group_name: str | None
    ) -> AsyncCall:
        """The engine keeps one group, so ``group_name`` has nothing to name."""
        # Told before the store is built, as the master blocks until every worker joined.
        return self._start_collective_rpc(
            "/init_weight_transfer_engine",
            timeout=GROUP_FORMATION_TIMEOUT_S,
            json={
                "init_info": {
                    "master_address": master_address,
                    "master_port": port,
                    "rank_offset": rank_offset,
                    "world_size": world_size,
                    # Read once per connection; unset, the engine receives tensor by tensor.
                    "packed": True,
                    "packed_buffer_size_bytes": PACKED_BUFFER_BYTES,
                    "packed_num_buffers": PACKED_NUM_BUFFERS,
                }
            },
        )

    def prepare_local_formation(
        self, master_address: str, listener: RendezvousListener, world_size: int
    ) -> Callable[[], PyNcclCommunicator]:
        self._unique_id_store = UniqueIdStore.create(host=master_address, listener=listener, world_size=world_size)
        # ncclCommInitRank blocks with no deadline, so it runs beside the engine's join, not ahead of it.
        return partial(PyNcclCommunicator, self._unique_id_store, device=self._sync_device)

    def _release_transport(self, *, at_exit: bool, peer_gone: bool = False) -> None:
        pending = getattr(self, "_stream_pending_open", None)
        if pending is not None:
            pending.join(SERVER_ERROR_GRACE_S)
            self._stream_pending_open = None
        if self._transport is not None:
            clear_packed_ring(self._transport)
            # With no __del__, a dropped communicator's ncclComm and pinned memory outlive every retired client.
            self._transport.abort()
        self._packed_streams = None
        if self._unique_id_store is not None:
            # Frees group_port; a comm thread parked in ncclCommInitRank still holds the store.
            self._unique_id_store.close()
            self._unique_id_store = None

    def _reset_transport_state(self) -> None:
        self._unique_id_store: UniqueIdStore | None = None
        # Created once on the communicator's device; flushes are serialized.
        self._packed_streams: list[torch.cuda.Stream] | None = None
        # One ``(entries, encoded /update_weights body)`` per slice of the last streamed manifest; dirty-skip repeats it.
        self._declare_cache: list[tuple[tuple[tuple[str, torch.dtype, tuple[int, ...]], ...], bytes]] = []
        self._pre_open_ms = 0.0
        # Only a client whose last push streamed pre-opens: the next push of the same model streams and adopts it.
        self._last_push_streamed = False
        self._reset_streaming_state()

    def _reset_streaming_state(self) -> None:
        prev_interval = getattr(self, "_stream_prev_switch_interval", None)
        if prev_interval is not None:
            sys.setswitchinterval(prev_interval)
        self._stream_prev_switch_interval: float | None = None
        self._stream_active = False
        self._stream_pending_open: AsyncCall | None = None
        self._stream_pre_opened = False
        self._stream_slices: list[list[tuple[str, torch.dtype, tuple[int, ...]]]] = []
        self._stream_slice_index = 0
        self._stream_slice_pos = 0
        self._stream_declared: AsyncCall | None = None
        self._stream_group: list[torch.Tensor] = []
        self._stream_group_bytes = 0
        self._stream_buf_index = 0
        self._stream_queue: queue.Queue | None = None
        self._stream_worker: threading.Thread | None = None
        self._stream_worker_error: BaseException | None = None
        self._stream_stop_event: threading.Event | None = None
        self._stream_queued_declare = False
        self._stream_started_at: float | None = None
        self._stream_producer_wait_s = 0.0
        self._stream_sender_wait_s = 0.0
        self._stream_open_wait_s = 0.0
        self._stream_queue_buffers = 0

    def _stream_waits(self) -> StreamWaits:
        return StreamWaits(
            self._stream_producer_wait_s,
            self._stream_sender_wait_s,
            self._stream_open_wait_s,
            self._stream_queue_buffers,
            self._stream_pre_opened,
        )

    def start_early_open(self) -> bool:
        """Never launch a duplicate in-push early open when :meth:`pre_open_update` already started opening the update."""
        if self._stream_active or self._stream_pending_open is not None:
            return False
        return super().start_early_open()

    def supports_streaming_manifest(self) -> bool:
        """Whether this client can stream a pre-declared tensor manifest over multi-buffer packed RPCs."""
        return (
            WEIGHT_SYNC_CHUNK_BYTES >= PACKED_BUFFER_BYTES
            and self._unusable_reason is None
            and self._transport is not None
            and not self._transport.aborted
        )

    @staticmethod
    def _split_manifest_slices(
        manifest: Sequence[tuple[str, torch.dtype, tuple[int, ...]]],
    ) -> list[list[tuple[str, torch.dtype, tuple[int, ...]]]]:
        """Partition ``manifest`` into super-chunks capped at :data:`_STREAM_MAX_DECLARED_BYTES`."""
        slices: list[list[tuple[str, torch.dtype, tuple[int, ...]]]] = []
        current: list[tuple[str, torch.dtype, tuple[int, ...]]] = []
        current_bytes = 0
        for name, dtype, shape in manifest:
            numel = 1
            for dim in shape:
                numel *= dim
            nbytes = numel * dtype.itemsize
            if current and current_bytes + nbytes > _STREAM_MAX_DECLARED_BYTES:
                slices.append(current)
                current, current_bytes = [], 0
            current.append((name, dtype, shape))
            current_bytes += nbytes
        if current:
            slices.append(current)
        return slices

    @staticmethod
    def _encode_declare(entries: Sequence[tuple[str, torch.dtype, tuple[int, ...]]]) -> bytes:
        """The ``/update_weights`` body declaring ``entries``, as compact JSON."""
        update_info = {
            "names": [name for name, _, _ in entries],
            "dtype_names": [str(dtype).split(".")[-1] for _, dtype, _ in entries],
            "shapes": [list(shape) for _, _, shape in entries],
        }
        return json.dumps({"update_info": update_info}, separators=(",", ":")).encode()

    def _cached_declare(self, entries: Sequence[tuple[str, torch.dtype, tuple[int, ...]]]) -> bytes:
        key = tuple(entries)
        for cached_key, body in self._declare_cache:
            if cached_key == key:
                return body
        return self._encode_declare(key)

    def _warm_declare_cache(self) -> None:
        """Encode each slice's declaration while the engine's update opens, reusing the last manifest's bodies; a
        dirty-skip push declares the same entries every step."""
        cache = []
        for entries in self._stream_slices:
            key = tuple(entries)
            cache.append((key, self._cached_declare(key)))
        self._declare_cache = cache

    def _declare_manifest_slice(self, entries: Sequence[tuple[str, torch.dtype, tuple[int, ...]]]) -> AsyncCall:
        return self._start_collective_rpc(
            "/update_weights", timeout=CHUNK_SYNC_TIMEOUT_S, body=self._cached_declare(entries)
        )

    def _stream_queue_depth(self, manifest: Sequence[tuple[str, torch.dtype, tuple[int, ...]]]) -> int:
        """Packed buffers to queue ahead of the broadcast worker: :data:`_STREAM_QUEUE_FREE_FRACTION` of what the sync
        GPU has free (the driver's free memory plus the allocator's unused cache) over the manifest's mean packed
        buffer, within one per packed stream and :data:`_STREAM_QUEUE_MAX_BUFFERS`. Only this rank's producer waits on
        it, so ranks may differ."""
        device = self._sync_device
        if device is None or torch.device(device).type != "cuda":
            return PACKED_NUM_BUFFERS
        sizes = [math.prod(shape) * dtype.itemsize for _, dtype, shape in manifest]
        buffers = len(packed_group_ends(sizes, PACKED_BUFFER_BYTES, _STREAM_MAX_DECLARED_BYTES))
        mean_buffer = max(1, -(-sum(sizes) // max(1, buffers)))
        free, _ = torch.cuda.mem_get_info(device)
        free += torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        affordable = int(free * _STREAM_QUEUE_FREE_FRACTION) // mean_buffer
        return max(PACKED_NUM_BUFFERS, min(_STREAM_QUEUE_MAX_BUFFERS, affordable))

    def begin_streaming_update(self, manifest: Sequence[tuple[str, torch.dtype, tuple[int, ...]]]) -> None:
        """Start opening the engine update (or adopt a :meth:`pre_open_update`) and a bounded async broadcast worker
        concurrently with gathering."""
        if not manifest:
            return
        if self._unusable_reason is not None:
            raise RuntimeError(self._unusable_reason)
        self.verify_transport()
        pre_opened = self._stream_pending_open if not self._stream_active else None
        self._reset_streaming_state()
        self._stream_slices = self._split_manifest_slices(manifest)
        self._stream_active = True
        self._stream_started_at = time.perf_counter()
        if pre_opened is not None and pre_opened.is_done() and pre_opened.error is not None:
            # Its open unwound itself (pause lifted, session closed), so the push opens again, as without a pre-open.
            logger.warning(
                f"The pre-opened weight update failed ({pre_opened.error}); opening it in the push instead."
            )
            pre_opened = None
        self._stream_pre_opened = pre_opened is not None
        self._stream_pending_open = (
            pre_opened if pre_opened is not None else AsyncCall(self._open_update, name="open weight update")
        )
        self._warm_declare_cache()
        self._stream_queue_buffers = self._stream_queue_depth(manifest)
        self._stream_queue = queue.Queue(maxsize=self._stream_queue_buffers + _STREAM_QUEUE_CONTROL_SLOTS)
        self._stream_stop_event = threading.Event()
        prev_interval = sys.getswitchinterval()
        if prev_interval > _STREAM_SWITCH_INTERVAL_S:
            self._stream_prev_switch_interval = prev_interval
            sys.setswitchinterval(_STREAM_SWITCH_INTERVAL_S)
        self._stream_worker = threading.Thread(
            target=self._run_stream_worker, name="vllm-weight-stream-broadcast", daemon=True
        )
        self._stream_worker.start()

    def _ensure_packed_streams(self) -> None:
        communicator = self._require_communicator()
        device = communicator.device
        if self._packed_streams is None and torch.device(device).type == "cuda":
            with torch.cuda.device(device):
                # High-priority streams keep trainer->vLLM NCCL broadcasts ahead of local gather/pack copies.
                self._packed_streams = [torch.cuda.Stream(priority=-1) for _ in range(PACKED_NUM_BUFFERS)]

    def _join_pending_open(self) -> None:
        if self._stream_pending_open is None:
            return
        pending, self._stream_pending_open = self._stream_pending_open, None
        pending.wait(timeout=GROUP_FORMATION_TIMEOUT_S)

    @property
    def has_pending_pre_open(self) -> bool:
        """Whether an update :meth:`pre_open_update` started waits for a push to adopt it."""
        return not self._stream_active and self._stream_pending_open is not None

    def pre_open_update(self) -> bool:
        """Start opening the engine's next update now, off the next push's critical path, for a caller that knows the
        engine serves nothing until that push. The open is HTTP alone (the identity read, ``/pause`` and
        ``/start_weight_update``): it reads no tensor and launches no CUDA work, so it cannot race the optimizer still
        writing the weights the push will gather. :meth:`begin_streaming_update` adopts it; :meth:`cancel_pre_open` and
        :meth:`abort_weight_update` close it and resume the engine. Returns whether an open started."""
        if (
            self._stream_active
            or self._stream_pending_open is not None
            or getattr(self, "_early_open", None) is not None
            or self._update_open
            or not self._last_push_streamed
            or not self.supports_streaming_manifest()
        ):
            return False

        def _timed_pre_open() -> None:
            t0 = time.perf_counter()
            self._open_update()
            self._pre_open_ms = (time.perf_counter() - t0) * 1000.0

        self._pre_open_ms = 0.0
        self._stream_pending_open = AsyncCall(_timed_pre_open, name="pre-open weight update")
        return True

    def cancel_pre_open(self) -> None:
        """Close a pre-opened update no push adopted and resume the engine; never raises."""
        if self.has_pending_pre_open:
            self.abort_weight_update()

    def join_pre_open(self) -> None:
        """Let a push that does not stream adopt a pending pre-open: wait for it, so the push's first chunk finds the
        update open. A failed pre-open unwound itself, and the push opens its own."""
        if not self.has_pending_pre_open:
            return
        pending, self._stream_pending_open = self._stream_pending_open, None
        pending.join(GROUP_FORMATION_TIMEOUT_S)
        if pending.is_alive():
            raise TimeoutError(f"{pending.name} still blocked after {GROUP_FORMATION_TIMEOUT_S:.0f}s — server wedged?")
        if pending.error is not None:
            logger.warning(f"The pre-opened weight update failed ({pending.error}); the push opens its own.")

    def _drain_stream_queue(self) -> None:
        work_queue = self._stream_queue
        if work_queue is None:
            return
        while True:
            try:
                work_queue.get_nowait()
            except queue.Empty:
                return

    def _run_stream_worker(self) -> None:
        """Consume pre-packed buffers on a dedicated thread so Rank 0 never blocks gathering inside
        ``_join_pending_open()`` or ``bounded_stream_sync()``."""
        work_queue = self._stream_queue
        stop_event = self._stream_stop_event
        if work_queue is None or stop_event is None:
            return
        if self._sync_device is not None and self._sync_device.type == "cuda":
            torch.cuda.set_device(self._sync_device)
        try:
            while True:
                waited = time.perf_counter()
                item = work_queue.get()
                self._stream_sender_wait_s += time.perf_counter() - waited
                if item is None or stop_event.is_set():
                    return
                op = item[0]
                if op == "declare":
                    _, slice_index, slice_entries = item
                    if slice_index == 0:
                        waited = time.perf_counter()
                        self._join_pending_open()
                        self._stream_open_wait_s += time.perf_counter() - waited
                        if not self._update_open:
                            self._open_update()
                    self._ensure_packed_streams()
                    if stop_event.is_set():
                        return
                    self._chunks_sent += 1
                    self._stream_declared = self._declare_manifest_slice(slice_entries)
                elif op == "broadcast":
                    _, buffer, buf_index, ready = item
                    declared = self._stream_declared
                    if declared is not None and declared.error is not None:
                        raise declared.error
                    broadcast_packed_buffer(
                        buffer,
                        buf_index,
                        group=self._transport,
                        streams=self._packed_streams,
                        ready=ready,
                        cancel=(
                            lambda call=declared: stop_event.is_set() or (call is not None and call.error is not None)
                        ),
                    )
                    del buffer
                elif op == "finish_slice":
                    declared, self._stream_declared = self._stream_declared, None
                    if declared is not None:
                        declared.wait(timeout=CHUNK_SYNC_TIMEOUT_S)
                    clear_packed_ring(self._transport)
        except BaseException as exc:
            self._stream_worker_error = exc
            stop_event.set()
            declared, self._stream_declared = self._stream_declared, None
            if declared is not None or self._chunks_sent:
                self.abort_transport()
                self._mark_unusable()
                if declared is not None:
                    try:
                        self._fail_chunk(exc, declared)
                    except BaseException as enriched:
                        self._stream_worker_error = enriched
            self._drain_stream_queue()

    def _enqueue_stream_work(self, item: tuple | None) -> None:
        work_queue = self._stream_queue
        stop_event = self._stream_stop_event
        if work_queue is None:
            return
        blocked_since: float | None = None
        while True:
            if self._stream_worker_error is not None:
                raise self._stream_worker_error
            if stop_event is not None and stop_event.is_set():
                raise RuntimeError("Weight-sync stream worker stopped unexpectedly.")
            try:
                if blocked_since is None:
                    work_queue.put_nowait(item)
                else:
                    work_queue.put(item, timeout=0.05)
            except queue.Full:
                if blocked_since is None:
                    blocked_since = time.perf_counter()
                continue
            if blocked_since is not None:
                self._stream_producer_wait_s += time.perf_counter() - blocked_since
            return

    def _join_stream_worker(self, *, stop: bool) -> None:
        worker = self._stream_worker
        work_queue = self._stream_queue
        stop_event = self._stream_stop_event
        if worker is None:
            return
        if stop:
            if stop_event is not None:
                stop_event.set()
            self._drain_stream_queue()
            if work_queue is not None:
                try:
                    work_queue.put_nowait(None)
                except queue.Full:
                    self._drain_stream_queue()
                    with contextlib.suppress(queue.Full):
                        work_queue.put_nowait(None)
            worker.join(timeout=CLEANUP_TIMEOUT_S)
        else:
            self._enqueue_stream_work(None)
            worker.join(timeout=CHUNK_SYNC_TIMEOUT_S)
            if worker.is_alive():
                if stop_event is not None:
                    stop_event.set()
                self.abort_transport()
                self._mark_unusable()
                worker.join(timeout=CLEANUP_TIMEOUT_S)
                raise TimeoutError("Weight-sync stream broadcast worker did not finish before CHUNK_SYNC_TIMEOUT_S.")
        self._stream_worker = None

    def _flush_stream_group(self) -> None:
        if not self._stream_group:
            return
        if self._stream_worker_error is not None:
            raise self._stream_worker_error
        group = self._stream_group
        self._stream_group = []
        self._stream_group_bytes = 0
        device = group[0].device
        if device.type == "cuda":
            torch.cuda.set_device(device)
        stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
        if stream is not None:
            for tensor in group:
                hold_for_stream(tensor, stream)
        buffer = materialize_packed_group(group)
        ready = None
        if stream is not None:
            ready = torch.cuda.Event()
            ready.record(stream)
        self._enqueue_stream_work(("broadcast", buffer, self._stream_buf_index, ready))
        self._stream_buf_index += 1

    def _finish_current_slice(self) -> None:
        self._flush_stream_group()
        self._enqueue_stream_work(("finish_slice",))
        self._stream_slice_index += 1
        self._stream_slice_pos = 0
        self._stream_buf_index = 0

    def stream_named_param(self, name: str, weights: torch.Tensor, *, owned: bool = False) -> None:
        """Stream one gathered tensor into the active multi-buffer vLLM update, offloading HTTP open and
        NCCL broadcasts to the bounded worker thread so Rank 0 never stalls gathering."""
        if not self._stream_active:
            self.update_named_param(name, weights, owned=owned)
            return
        if self._stream_worker_error is not None:
            raise self._stream_worker_error
        if isinstance(weights, DTensor):
            raise TypeError(f"Parameter {name!r} is a DTensor; materialize it before streaming.")
        if weights.ndim == 0:
            raise ValueError(f"Parameter {name!r} is 0-dimensional; give it an explicit shape.")
        if self._stream_slice_index >= len(self._stream_slices):
            raise RuntimeError(f"Weight-sync stream received unexpected extra parameter {name!r}.")
        current_slice = self._stream_slices[self._stream_slice_index]
        expected = current_slice[self._stream_slice_pos]
        actual = (name, weights.dtype, tuple(weights.shape))
        if actual != expected:
            raise RuntimeError(
                f"Weight-sync stream manifest mismatch at index {self._stream_slice_pos}: "
                f"expected {expected!r}, got {actual!r}."
            )
        device = self._sync_device
        if device is not None and weights.device != device:
            raise RuntimeError(f"Weight-sync tensor {name!r} is on {weights.device}, expected sync device {device}.")
        if self._stream_slice_pos == 0:
            self._stream_buf_index = 0
            self._stream_queued_declare = True
            self._enqueue_stream_work(("declare", self._stream_slice_index, current_slice))
        if owned and weights.is_contiguous():
            flat = weights.detach().view(torch.uint8).view(-1)
        else:
            copy = torch.empty_like(weights, memory_format=torch.contiguous_format, device=device)
            copy.copy_(weights.detach(), non_blocking=True)
            flat = copy.view(torch.uint8).view(-1)
        self._stream_group.append(flat)
        self._stream_group_bytes += flat.numel()
        self._stream_slice_pos += 1
        if self._stream_group_bytes > PACKED_BUFFER_BYTES:
            self._flush_stream_group()
        if self._stream_slice_pos == len(current_slice):
            self._finish_current_slice()

    def finish_weight_update(self) -> None:
        if not self._stream_active:
            self._last_push_streamed = False
            super().finish_weight_update()
            return
        try:
            incomplete = self._stream_slice_index != len(self._stream_slices) or self._stream_slice_pos != 0
            if incomplete:
                self._join_stream_worker(stop=True)
                self._join_pending_open()
                if self._stream_worker_error is not None:
                    raise self._stream_worker_error
                raise RuntimeError(
                    f"Weight-sync stream ended early at slice {self._stream_slice_index}/{len(self._stream_slices)} "
                    f"(position {self._stream_slice_pos})."
                )
            produced = time.perf_counter()
            self._join_stream_worker(stop=False)
            self._join_pending_open()
            if self._stream_worker_error is not None:
                raise self._stream_worker_error
            drained = time.perf_counter()
            self.release_send_buffers()
            self.end_engine_update(flushed=True)
            self._last_push_streamed = True
            closed = time.perf_counter()
        except BaseException:
            self._join_stream_worker(stop=True)
            if self._stream_declared is not None:
                self.abort_transport()
                self._stream_declared.join(SERVER_ERROR_GRACE_S)
                self._mark_unusable()
            elif self._chunks_sent or (self._stream_queued_declare and self._stream_worker_error is None):
                self.abort_transport()
                self._mark_unusable()
            elif self._update_open:
                self.abandon_update_session()
            raise
        finally:
            started = self._stream_started_at
            waits = self._stream_waits()
            self._reset_streaming_state()
            self._update_open = False
            self.resume_engine()
        resumed = time.perf_counter()
        self._chunks_sent = 0
        self.require_resumed()
        if started is not None:
            log_stream_phases(started, produced, drained, closed, resumed, waits)

    def abort_weight_update(self) -> None:
        self._drop_early_open(CLEANUP_TIMEOUT_S)
        if self._stream_active:
            self._join_stream_worker(stop=True)
            if self._stream_pending_open is not None:
                self._stream_pending_open.join(CLEANUP_TIMEOUT_S)
                self._stream_pending_open = None
            declared = self._stream_declared
            chunks_sent = self._chunks_sent
            queued_declare = self._stream_queued_declare
            worker_error = self._stream_worker_error
            self._reset_streaming_state()
            if declared is not None or chunks_sent or (queued_declare and worker_error is None):
                self.abort_transport()
                if declared is not None:
                    declared.join(SERVER_ERROR_GRACE_S)
                self._update_open = False
                self._mark_unusable()
                return
        elif self._stream_pending_open is not None:
            self._stream_pending_open.join(CLEANUP_TIMEOUT_S)
            self._stream_pending_open = None
        super().abort_weight_update()

    def verify_transport(self) -> None:
        self._require_communicator()

    def destroy_remote_group(self) -> None:
        try:
            with announced_wait(self.base_url, "its weight-transfer engine to shut down", CLEANUP_TIMEOUT_S):
                self.request("POST", "/shutdown_weight_transfer_engine", retry=False, timeout=CLEANUP_TIMEOUT_S)
        except Exception as e:
            logger.debug(f"Could not shut down the weight-transfer engine of {self.base_url}: {e}")

    def abort_transport(self) -> None:
        if self._transport is not None:
            self._transport.abort()

    def prepare_chunk_send(self, chunk: list[tuple[str, torch.Tensor]]) -> None:
        """Everything that can refuse the chunk runs first, as the RPC holds the engine in its collective."""
        communicator = self._require_communicator()
        device = communicator.device
        if self._packed_streams is None and torch.device(device).type == "cuda":
            with torch.cuda.device(device):
                self._packed_streams = [torch.cuda.Stream(priority=-1) for _ in range(PACKED_NUM_BUFFERS)]
        # A copy made on a pack stream would stay in that stream's pool, so the producer copies nothing.
        misplaced = [name for name, param in chunk if param.device != device]
        if misplaced:
            raise RuntimeError(
                f"Weight-sync snapshots {misplaced} are not on the sync device {device}: every snapshot is "
                f"taken there once init_communicator ran."
            )

    def declare_chunk(self, chunk: list[tuple[str, torch.Tensor]], final: bool) -> AsyncCall:
        """``final`` is unused, as this engine closes with its own ``/finish_weight_update``. vLLM replies once it has
        received the chunk, so the RPC is bounded by the chunk's own deadline."""
        names, dtype_names, shapes = describe_chunk(chunk)
        return self._start_collective_rpc(
            "/update_weights",
            timeout=CHUNK_SYNC_TIMEOUT_S,
            json={"update_info": {"names": names, "dtype_names": dtype_names, "shapes": shapes}},
        )

    def send_staged(self, staged: StagedChunk) -> None:
        broadcast_packed(staged.wire, group=self._transport, streams=self._packed_streams, ready=staged.ready)
        logger.debug(f"Streamed {len(staged.wire)} packed buffers to vLLM")

    def _fail_chunk(self, error: Exception, declared: AsyncCall) -> NoReturn:
        self._raise_if_server_failed(error, declared)
        raise error

    def score_completion_logprobs(
        self, prompt_ids: list[int], completion_ids: list[int], timeout: float = RESCORE_TIMEOUT_S
    ) -> list[float]:
        """One prefill through the completions ``prompt_logprobs`` echo, the raw (pre-sampler) distribution."""
        adapter = self.adapter_source() if self.adapter_source is not None else None
        body = {
            "model": adapter or self.served_model_id(),
            "prompt": list(prompt_ids) + list(completion_ids),
            "max_tokens": 1,
            "prompt_logprobs": 0,
            "temperature": 0.0,
        }
        resp = self.request("POST", "/v1/completions", retry=True, timeout=timeout, json=body)
        entries = resp.json()["choices"][0]["prompt_logprobs"]
        expected = len(prompt_ids) + len(completion_ids)
        if entries is None or len(entries) != expected:
            raise ValueError(
                f"{self.BACKEND_NAME} returned {None if entries is None else len(entries)} prompt log-probs "
                f"for a {expected}-token sequence"
            )
        # Keyed by the token id (as a string); the actual token is always present at prompt_logprobs=0.
        return [
            float(entry[str(tok)]["logprob"])
            for tok, entry in zip(completion_ids, entries[len(prompt_ids) :], strict=True)
        ]

    def _require_toolkit_image(self, flags: ServerFlags) -> None:
        """A group forms only for a family whose full weights push, and each of those is served from :attr:`IMAGE`: a
        family in :attr:`FAMILY_IMAGES` is served as an adapter over a base no push carries."""
        if flags.engine_build is not None and flags.engine_build != self.IMAGE.build:
            raise RuntimeError(
                f"vLLM server {self.base_url} reports the toolkit image of engine build {flags.engine_build!r}, and a "
                f"weight-sync group forms only with {self.IMAGE.tag}, whose engine build {self.IMAGE.build!r} this "
                f"client's wire is checked against. {self.IMAGE_REMEDY}"
            )
        super()._require_toolkit_image(flags)

    def _check_server_version(self) -> None:
        body = self.request("GET", "/version", retry=False, timeout=HTTP_PROBE_TIMEOUT_S).json()
        reported = body.get("version") if isinstance(body, dict) else None
        match = re.match(r"(\d+)\.(\d+)\.(\d+)", str(reported)) if reported is not None else None
        if match is None or tuple(int(part) for part in match.groups()) < _MIN_SERVER_VERSION:
            minimum = ".".join(map(str, _MIN_SERVER_VERSION))
            raise RuntimeError(
                f"vLLM server {self.base_url} runs vLLM {reported!r}; this client speaks the weight-transfer "
                f"protocol of vLLM >= {minimum}, which carries the packed geometry on "
                f"/init_weight_transfer_engine. Serve from the toolkit's vLLM image (make build-vllm)."
            )

    def _read_paused(self) -> bool:
        try:
            resp = self.request("GET", "/is_paused", retry=False, timeout=HTTP_PROBE_TIMEOUT_S, check=False)
            return resp.status_code == 200 and bool(resp.json()["is_paused"])
        except (requests.exceptions.RequestException, ValueError, KeyError) as e:
            logger.debug(f"Could not read pause state from {self.base_url}: {e}")
            return False

    def _require_communicator(self) -> PyNcclCommunicator:
        if self._transport is None:
            raise RuntimeError("Call init_communicator() first")
        if self._transport.aborted:
            raise RuntimeError(
                f"The weight-sync NCCL communicator for {self.base_url} was aborted by a failed "
                f"collective and cannot be reused — reconnect the client before syncing again."
            )
        return self._transport
