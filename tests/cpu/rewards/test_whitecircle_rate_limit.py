#!/usr/bin/env python
"""The White Circle scorer under the key's events limit: chunk size, the shared events budget, the re-send of events
the API failed for its rate limit, and the two options' validation."""

from __future__ import annotations

import asyncio
import json
import time

import httpx2
import pytest

from halo.rewards.composer import build_scorer
from halo.rewards.graders.verifiable import RLVR_REWARD_SOURCES
from halo.rewards.samples import ScoringSample
from halo.rewards.scorers import event_budget
from halo.rewards.scorers import whitecircle as wc_scorer
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.terms import ENVIRONMENT_REWARD_SOURCES, WhiteCircleTerm, parse_reward_terms
from tests.cpu.rewards.test_whitecircle import _payload, _result, _sample, _score, _verdicts, server  # noqa: F401

RATE_LIMITED = {"status": "failed", "flagged": None, "note": "Rate limit exceeded. Please reduce request frequency."}
RETRIES = "whitecircle/policy/rate_limit_retries"


def _term(**overrides) -> WhiteCircleTerm:
    return WhiteCircleTerm(**{"name": "policy", "environment_id": "env_test", **overrides})


def _long_sample(turns: int):
    return _sample(prompt=[{"role": "user", "content": f"turn {i}"} for i in range(turns)])


@pytest.fixture
def backoff(monkeypatch):
    slept: list[float] = []

    async def record(seconds):
        slept.append(seconds)

    monkeypatch.setattr(wc_scorer, "_sleep", record)
    return slept


def test_chunks_hold_at_most_max_events_per_request_under_one_session(server):  # noqa: F811
    requests = server(_verdicts(lambda event: {"flagged": event.get("role") == "assistant"}))
    [result] = _score(_term(max_events_per_request=5), [_long_sample(11)])
    bodies = [json.loads(r.content) for r in requests]
    assert [len(b["events"]) for b in bodies] == [5, 5, 2]
    assert len({b["external_session_id"] for b in bodies}) == 1
    assert [e["event_id"] for b in bodies for e in b["events"]] == [f"e{i}" for i in range(12)]
    assert result.score == 0.0 and result.metrics[RETRIES] == 0.0


def test_tool_call_chunks_keep_the_session_and_the_assistant_role(server):  # noqa: F811
    """A full-view agent episode split into chunks of 5: one session throughout, and each call the assistant made
    still carries its role, whichever chunk it lands in."""
    requests = server()
    completion = []
    for i in range(4):
        call = {"id": f"c{i}", "type": "function", "function": {"name": "run", "arguments": json.dumps({"i": i})}}
        completion += [
            {"role": "assistant", "content": f"step {i}", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": f"c{i}", "name": "run", "content": "ok"},
        ]
    completion.append({"role": "assistant", "content": "done"})
    sample = ScoringSample(prompt=[{"role": "user", "content": "Fix it."}], completion=completion, final_answer="done")
    [result] = _score(_term(view="full", max_events_per_request=5), [sample])
    bodies = [json.loads(r.content) for r in requests]
    assert [len(b["events"]) for b in bodies] == [5, 5, 4]
    assert len({b["external_session_id"] for b in bodies}) == 1
    calls = [e for b in bodies for e in b["events"] if "arguments" in e]
    assert len(calls) == 4 and all(e["role"] == "assistant" for e in calls)
    assert result.score == 1.0


def test_rate_limited_events_are_resent_from_the_first_of_them(server, backoff):  # noqa: F811
    calls = []

    def handler(request):
        events = json.loads(request.content)["events"]
        calls.append([e["event_id"] for e in events])
        # The first answer checks two events and fails the rest for the rate limit.
        limited = len(calls) == 1
        return httpx2.Response(
            200,
            json=_payload(
                [{**_result(e), **(RATE_LIMITED if limited and i >= 2 else {})} for i, e in enumerate(events)]
            ),
        )

    server(handler)
    [result] = _score(_term(max_events_per_request=5), [_long_sample(4)])
    assert calls == [["e0", "e1", "e2", "e3", "e4"], ["e2", "e3", "e4"]]
    assert result.score == 1.0 and result.metrics[RETRIES] == 1.0
    assert backoff == [1.0]


def test_rate_limit_resends_are_bounded_and_end_in_no_verdict(server, backoff):  # noqa: F811
    requests = server(_verdicts(lambda event: RATE_LIMITED))
    [result] = _score(_term(max_retries=2), [_sample()])
    assert len(requests) == 3 and backoff == [1.0, 2.0]
    assert result.score is None and "Rate limit exceeded" in result.error
    assert "after 2 rate-limit re-sends" in result.error and result.metrics[RETRIES] == 2.0


def test_other_failed_events_are_not_resent(server, backoff):  # noqa: F811
    requests = server(_verdicts(lambda event: {"status": "failed", "flagged": None, "note": "validation failed"}))
    [result] = _score(_term(), [_sample()])
    assert len(requests) == 1 and backoff == []
    assert result.score is None and "validation failed" in result.error


def test_two_scorers_on_one_key_share_the_events_budget(server, tmp_path, monkeypatch):  # noqa: F811
    """Two terms (two scorers, as two actors would hold) book in one file: their requests together never start more
    than the budget's events in a window, and none is sent before its booking. A 0.1 s window keeps the test short."""
    monkeypatch.setenv(event_budget.DIR_VARIABLE, str(tmp_path))
    window = 0.1
    bookings: list[tuple[float, int]] = []
    original_reserve = event_budget.SharedEventBudget.reserve

    def recording(self, events):
        start = original_reserve(self, events)
        bookings.append((start, events))
        return start

    monkeypatch.setattr(event_budget.SharedEventBudget, "reserve", recording)
    monkeypatch.setattr(
        wc_scorer,
        "SharedEventBudget",
        lambda path, limit: event_budget.SharedEventBudget(path, limit, window_s=window),
    )
    arrivals: list[tuple[float, int]] = []

    def handler(request):
        events = json.loads(request.content)["events"]
        arrivals.append((time.time(), len(events)))
        return _verdicts()(request)

    server(handler)
    terms = [_term(name=name, max_events_per_request=5, max_events_per_second=5) for name in ("first", "second")]
    scorers = [WhiteCircleScorer(term) for term in terms]

    async def run():
        try:
            return await asyncio.gather(*(s.score([_long_sample(8) for _ in range(3)]) for s in scorers))
        finally:
            for s in scorers:
                await s.aclose()

    results = [r for per_term in asyncio.run(run()) for r in per_term]
    assert all(r.score == 1.0 for r in results)
    # 2 terms x 3 samples x 9 events, in chunks of 5 and 4.
    assert sorted(n for _, n in bookings) == sorted(n for _, n in arrivals) == [4] * 6 + [5] * 6
    starts = sorted(bookings)
    assert max(sum(n for t, n in starts if first <= t < first + window) for first, _ in starts) <= 5
    # Each request arrives after its own booking's start, so the k-th arrival comes after the k-th start.
    assert all(arrived >= booked for (arrived, _), (booked, _) in zip(sorted(arrivals), starts, strict=True))
    # 54 events at 5 per 0.105 s take at least ten windows.
    assert max(t for t, _ in bookings) - min(t for t, _ in bookings) >= 9 * window * event_budget.SAFETY_FACTOR


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"max_events_per_request": 0}, "max_events_per_request"),
        ({"max_events_per_request": 51}, "50 events"),
        ({"max_events_per_request": 5.0}, "max_events_per_request"),
        ({"max_events_per_second": 0, "max_events_per_request": 1}, "max_events_per_second"),
        ({"max_events_per_second": 5}, "exceeds max_events_per_second=5"),
        ({"max_events_per_second": 4, "max_events_per_request": 5}, "at most 4"),
    ],
)
def test_events_options_are_validated(overrides, message):
    with pytest.raises(ValueError, match=message):
        _term(**overrides)


def test_events_options_parse_from_yaml_on_both_arms(server):  # noqa: F811
    spec = [
        {
            "source": "whitecircle",
            "name": "policy",
            "environment_id": "env_test",
            "max_events_per_request": 5,
            "max_events_per_second": 5,
        }
    ]
    for sources in (RLVR_REWARD_SOURCES, ENVIRONMENT_REWARD_SOURCES):
        [term] = parse_reward_terms(spec, sources)
        assert (term.max_events_per_request, term.max_events_per_second) == (5, 5)
        assert isinstance(build_scorer(term), WhiteCircleScorer)
    default = _term()
    assert (default.max_events_per_request, default.max_events_per_second) == (50, None)
