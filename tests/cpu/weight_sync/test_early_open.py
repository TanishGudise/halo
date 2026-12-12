"""A vLLM update opened ahead of the push's first chunk (``start_early_open``): one pause and one session open, waited
for by the first chunk, the finish and the abort, so the engine is never left paused; a push that sends nothing closes
the session empty and resumes; a restart the prefetched identity read saw fails the open before the engine is touched."""

import threading
import time
from types import SimpleNamespace

import pytest
import requests

from halo.weight_sync.clients.base import ServerFlags
from halo.weight_sync.clients.sglang import SGLangWeightSyncClient
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from tests.common.weight_sync import offline_client

PAUSE = VLLMWeightSyncClient.PAUSE_ENDPOINT
OPEN = VLLMWeightSyncClient.SESSION_OPEN_ENDPOINT
CLOSE = VLLMWeightSyncClient.SESSION_CLOSE_ENDPOINT
RESUME = VLLMWeightSyncClient.RESUME_ENDPOINT


def _recording_client(monkeypatch, *, pause_s: float = 0.0, refuses=()):
    """A vLLM client whose server calls are recorded in order; the pause takes ``pause_s``."""
    client = offline_client(VLLMWeightSyncClient)
    client._transport = SimpleNamespace(aborted=False, abort=lambda: None)
    posts: list[str] = []
    lock = threading.Lock()

    def request(method, path, **kwargs):
        if path == PAUSE and pause_s:
            time.sleep(pause_s)
        with lock:
            posts.append(path)
        if path in refuses:
            raise requests.exceptions.HTTPError(f"500 on {path}")
        return SimpleNamespace(status_code=200, json=lambda: {})

    monkeypatch.setattr(client, "request", request)
    return client, posts


def test_an_early_open_pauses_and_opens_once_and_the_first_chunk_waits_for_it(monkeypatch):
    client, posts = _recording_client(monkeypatch, pause_s=0.1)

    assert client.start_early_open() is True
    assert client.start_early_open() is False, "a second open never starts beside the first"
    # The first chunk's open: it waits for the early one and opens nothing more.
    client._open_update()

    assert posts == [PAUSE, OPEN]
    assert client._update_open and client._paused and client._early_open is None


def test_a_push_that_sends_nothing_closes_an_early_open_empty_and_resumes(monkeypatch):
    client, posts = _recording_client(monkeypatch, pause_s=0.05)

    client.start_early_open()
    client.finish_weight_update()

    # vLLM 0.32.0 places every layer's own tensors back at a close that loaded nothing, so the engine keeps its weights.
    assert posts == [PAUSE, OPEN, CLOSE, RESUME]
    assert not client._update_open and not client._paused and not client._update_session_open
    assert client._unusable_reason is None and client.can_replay_sync


def test_an_abort_waits_for_an_early_open_still_in_flight_and_closes_it(monkeypatch):
    client, posts = _recording_client(monkeypatch, pause_s=0.1)

    client.start_early_open()
    client.abort_weight_update()

    assert posts == [PAUSE, OPEN, CLOSE, RESUME]
    assert not client._update_open and not client._paused and client._unusable_reason is None


def test_a_teardown_waits_for_an_early_open_and_leaves_the_engine_resumed(monkeypatch):
    client, posts = _recording_client(monkeypatch, pause_s=0.1)

    client.start_early_open()
    client.close_communicator()

    assert posts[:4] == [PAUSE, OPEN, CLOSE, RESUME]
    assert not client._paused and client._transport is None


def test_a_restart_the_prefetched_read_saw_fails_the_early_open_before_the_engine_is_touched(monkeypatch):
    client, posts = _recording_client(monkeypatch)
    client._group_instance = "first"
    monkeypatch.setattr(client, "read_server_flags", lambda: ServerFlags(toolkit_image=True, instance_id="second"))

    client.prefetch_engine_identity()
    assert client.start_early_open() is True
    with pytest.raises(RuntimeError, match="restarted after this client's group formed"):
        client.finish_weight_update()
    client.abort_weight_update()

    assert posts == []
    assert client.can_replay_sync, "the pool reconnects and replays only a sync that sent nothing"
    assert not client._paused and not client._update_open


def test_a_failed_session_open_lifts_the_early_pause_and_surfaces_at_the_first_chunk(monkeypatch):
    client, posts = _recording_client(monkeypatch, refuses=(OPEN,))

    client.start_early_open()
    with pytest.raises(requests.exceptions.HTTPError, match="start_weight_update"):
        client._open_update()

    assert posts[:2] == [PAUSE, OPEN] and RESUME in posts[2:]
    assert not client._paused and not client._update_open and client.can_replay_sync


def test_only_a_usable_vllm_client_opens_early(monkeypatch):
    sglang = offline_client(SGLangWeightSyncClient)
    sglang._transport = (object(), None)
    assert sglang.start_early_open() is False

    unformed, posts = _recording_client(monkeypatch)
    unformed._transport = None
    assert unformed.start_early_open() is False

    unusable, _ = _recording_client(monkeypatch)
    unusable._unusable_reason = "an earlier sync failed mid-update"
    assert unusable.start_early_open() is False
    assert posts == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
