"""TRL's ``VLLMClient`` contract over the vLLM weight-sync client, installed in its place by online GRPO since
TRL's own client imports vLLM, which the training image does not carry."""

import logging
import threading
import time
from functools import partial

from halo.env import env_positive_float, nccl_timeout, watchdog_bounded_seconds
from halo.weight_sync.clients.base import POST_TIMEOUT_S
from halo.weight_sync.clients.server_calls import AsyncCall
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient

logger = logging.getLogger(__name__)

_TEXT_ONLY = (
    "This client's /v1/completions path is text-only — VLM online GRPO with images is unsupported "
    "(generations would silently be image-blind)."
)


class TrlVLLMClient(VLLMWeightSyncClient):
    def __init__(self, *args, **kwargs):
        # Under the collective watchdog: a generation blocks every peer at the next collective.
        self._generation_timeout = env_positive_float(
            "HALO_VLLM_GENERATION_TIMEOUT_SECONDS", watchdog_bounded_seconds()
        )
        watchdog = nccl_timeout().total_seconds()
        if self._generation_timeout >= watchdog:
            logger.warning(
                f"HALO_VLLM_GENERATION_TIMEOUT_SECONDS={self._generation_timeout:.0f}s is at or above the "
                f"NCCL collective watchdog ({watchdog:.0f}s): a slow generation holds every peer at the "
                f"next collective until the watchdog aborts the run instead. Lower it, or raise "
                f"DIST_NCCL_TIMEOUT_MINUTES."
            )
        super().__init__(*args, **kwargs)

    def image_features(
        self, images: list[list | None], max_concurrent_requests: int | None = None
    ) -> list[dict | None]:
        """TRL's server-side image processing: refused for any image."""
        if any(images):
            raise NotImplementedError(_TEXT_ONLY)
        return [None] * len(images)

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        features: list[dict | None] | None = None,
        n: int = 1,
        repetition_penalty: float = 1.0,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        max_tokens: int = 16,
        logprobs: int | None = 0,
        structured_outputs_regex: str | None = None,
        generation_kwargs: dict | None = None,
    ) -> dict[str, list]:
        """Over ``/v1/completions``, with the sampled token's logprob only."""
        if features is not None and any(feature is not None for feature in features):
            raise NotImplementedError(_TEXT_ONLY)
        if self.has_pending_pre_open:
            # The trainer pre-opens only ahead of a push; a generation reaching the engine first must not meet its pause.
            logger.warning("A generation reached a pre-opened weight update no push adopted: closing it first.")
            self.cancel_pre_open()
        prompt_list = list(prompts)
        if not prompt_list:
            return {"prompt_ids": [], "completion_ids": [], "logprobs": [], "logprob_token_ids": []}
        # Every filter is stated, since the server fills an omitted one from generation_config.json; the route
        # fills token_logprobs only from logprobs 1, where GRPO asks for 0.
        sampling = {
            "n": n,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "repetition_penalty": repetition_penalty,
            "max_tokens": max_tokens,
            "logprobs": max(int(logprobs or 0), 1),
            **(generation_kwargs or {}),
            "return_token_ids": True,
        }
        if structured_outputs_regex:
            sampling["structured_outputs"] = {"regex": structured_outputs_regex}

        deadline = time.monotonic() + self._generation_timeout
        has_text_prompts = any(not isinstance(prompt, (list, tuple)) for prompt in prompt_list)
        cancel = threading.Event()
        tokenize_call: AsyncCall | None = (
            AsyncCall(partial(self._prompt_ids, prompt_list, cancel=cancel), name="vLLM /tokenize")
            if has_text_prompts
            else None
        )
        waited = False
        try:
            # One batched, single-shot request: a session retry would re-queue a full generation server-side.
            data = self.request(
                "POST",
                "/v1/completions",
                retry=False,
                timeout=self._generation_timeout,
                json={"prompt": prompt_list, **sampling},
            ).json()
            parsed = self._parse_choices(data["choices"])
            if tokenize_call is not None:
                waited = True
                tokenize_call.wait(max(0.0, deadline - time.monotonic()))
                prompt_ids = tokenize_call.result
            else:
                prompt_ids = [list(prompt) for prompt in prompt_list]
        finally:
            cancel.set()
            if tokenize_call is not None and not waited and tokenize_call.is_alive():
                tokenize_call.join(min(POST_TIMEOUT_S, max(0.0, deadline - time.monotonic())))
        return {"prompt_ids": prompt_ids, **parsed}

    def _prompt_ids(
        self, prompts: list[str] | list[list[int]], *, cancel: threading.Event | None = None
    ) -> list[list[int]]:
        """Tokenize string prompts via ``/tokenize`` in first-appearance order, deduplicating identical strings."""
        cached: dict[str, list[int]] = {}
        prompt_ids: list[list[int]] = []
        for prompt in prompts:
            if isinstance(prompt, (list, tuple)):
                prompt_ids.append(list(prompt))
                continue
            tokens = cached.get(prompt)
            if tokens is None:
                if cancel is not None and cancel.is_set():
                    return prompt_ids
                reply = self.request("POST", "/tokenize", retry=True, timeout=POST_TIMEOUT_S, json={"prompt": prompt})
                tokens = reply.json()["tokens"]
                cached[prompt] = tokens
            prompt_ids.append(list(tokens))
        return prompt_ids

    def _parse_choices(self, choices: list[dict]) -> dict[str, list]:
        all_completion_ids: list[list[int]] = []
        all_logprobs: list[list[list[float]]] = []
        all_logprob_token_ids: list[list[list[int]]] = []
        for choice in sorted(choices, key=lambda c: c.get("index", 0)):
            token_logprobs = (choice.get("logprobs") or {}).get("token_logprobs") or []
            completion_ids = choice.get("token_ids")
            if completion_ids is None:
                raise RuntimeError(
                    f"vLLM server {self.base_url} returned a completion without `token_ids` even though "
                    f"the request set `return_token_ids`. Recovering the ids by re-tokenizing the text "
                    f"would silently desync the GRPO importance-sampling ratio, so the rollout is "
                    f"refused — serve from the toolkit's vLLM image (make build-vllm, {self.ENGINE_RELEASE}), "
                    f"which honors the flag."
                )
            completion_ids = list(completion_ids)
            all_completion_ids.append(completion_ids)
            all_logprobs.append([[v] for v in token_logprobs])
            all_logprob_token_ids.append([[tid] for tid in completion_ids[: len(token_logprobs)]])
        return {
            "completion_ids": all_completion_ids,
            "logprobs": all_logprobs,
            "logprob_token_ids": all_logprob_token_ids,
        }
