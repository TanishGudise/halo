#!/usr/bin/env python
"""The shared checked-events budget: the booking rule under a fake clock, and two processes booking in one file."""

from __future__ import annotations

import asyncio
import multiprocessing
import random

import pytest

from halo.rewards.scorers.event_budget import SAFETY_FACTOR, SharedEventBudget, book, budget_path

LIMIT = 5
SPAN = 1.0 * SAFETY_FACTOR


def _busiest_second(bookings: list[tuple[float, int]]) -> int:
    """The most events whose requests start in any window of one second."""
    starts = sorted(bookings)
    return max(sum(n for t, n in starts if first <= t < first + 1.0) for first, _ in starts)


def test_book_never_exceeds_the_budget_in_any_second_and_keeps_order():
    rng = random.Random(0)
    log: list[list[float]] = []
    now, bookings = 0.0, []
    for _ in range(400):
        now += rng.choice([0.0, 0.0, 0.01, 0.3, 2.0])
        events = rng.randint(1, LIMIT)
        start, log = book(log, now, events, LIMIT, SPAN)
        assert start >= now
        assert not bookings or start >= bookings[-1][0]
        bookings.append((start, events))
    assert _busiest_second(bookings) <= LIMIT
    # Full chunks at the limit go one window apart: the budget holds about LIMIT / SAFETY_FACTOR events per second.
    log, starts = [], []
    for _ in range(10):
        start, log = book(log, 0.0, LIMIT, LIMIT, SPAN)
        starts.append(start)
    assert starts == pytest.approx([i * SPAN for i in range(10)])


def test_small_chunks_share_a_window():
    log: list[list[float]] = []
    starts = []
    for events in (2, 3, 1):
        start, log = book(log, 10.0, events, LIMIT, SPAN)
        starts.append(start)
    assert starts == [10.0, 10.0, pytest.approx(10.0 + SPAN)]


def test_a_chunk_over_the_budget_and_a_stale_log_are_handled():
    with pytest.raises(ValueError, match="never fit"):
        book([], 0.0, LIMIT + 1, LIMIT, SPAN)
    # A last booking an hour ahead could not come from this log's own queue: a clock that jumped back.
    start, log = book([[3600.0, 5]], 0.0, 5, LIMIT, SPAN)
    assert start == 0.0 and log == [[0.0, 5]]


def test_the_file_is_named_by_a_hash_of_the_key(tmp_path, monkeypatch):
    monkeypatch.setenv("HALO_WHITECIRCLE_BUDGET_DIR", str(tmp_path / "budget"))
    path = budget_path("wc-secret")
    assert path.parent == tmp_path / "budget" and "secret" not in path.name
    assert budget_path("wc-secret") == path != budget_path("wc-other")


def test_acquire_waits_for_its_booking(tmp_path):
    now = [100.0]
    slept: list[float] = []

    async def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds

    budget = SharedEventBudget(tmp_path / "key.json", LIMIT, clock=lambda: now[0], sleep=sleep)

    async def run():
        for _ in range(3):
            await budget.acquire(LIMIT)

    asyncio.run(run())
    assert slept == pytest.approx([SPAN, SPAN])


def _book_many(path: str, seed: int, count: int, barrier, out) -> None:
    budget = SharedEventBudget(path, LIMIT)
    rng = random.Random(seed)
    barrier.wait()
    out.put([(budget.reserve(events), events) for events in (rng.randint(1, LIMIT) for _ in range(count))])


def test_two_processes_share_one_budget(tmp_path):
    """Both book as fast as they can in the same file: their bookings together still fit the budget in every second."""
    context = multiprocessing.get_context("fork")
    barrier, out = context.Barrier(2), context.Queue()
    path = str(tmp_path / "key.json")
    workers = [context.Process(target=_book_many, args=(path, seed, 40, barrier, out)) for seed in (1, 2)]
    for worker in workers:
        worker.start()
    bookings = [booking for _ in workers for booking in out.get(timeout=60)]
    for worker in workers:
        worker.join(timeout=60)
        assert worker.exitcode == 0
    assert len(bookings) == 80
    assert _busiest_second(bookings) <= LIMIT
