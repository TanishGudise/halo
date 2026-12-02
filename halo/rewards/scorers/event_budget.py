"""A checked-events budget per API key, shared by every process on the host through a locked file.

White Circle limits the events it checks per key and second, not the requests: an event past the limit comes back
``failed`` inside an HTTP 200. Each ``POST /api/events`` books its events here before it is sent. The booking is a
sliding-window log: a request starts at the earliest time, no earlier than the last booking's, at which the events
booked in the window before it plus its own fit the budget; the window is stretched by :data:`SAFETY_FACTOR`. So the
events whose requests start in any window of one second never exceed the budget, and bookings are served in the order
they were made.

The log lives in one small JSON file per key (named by a hash of the key, never the key) under
:data:`DIR_VARIABLE`, else the system temp directory, and every booking holds an exclusive ``flock`` on it for the
read-modify-write. A file lock, not a Ray actor: every process on the host shares it whatever started it (each rollout
rank's own local Ray instance, its environment actors, a trainer rank on the online arm, the offline scorer), and it
needs no lifecycle. Hosts do not share it unless :data:`DIR_VARIABLE` names a filesystem they all lock through.
"""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import os
import tempfile
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

from halo.env import env_str

DIR_VARIABLE = "HALO_WHITECIRCLE_BUDGET_DIR"
# The window stretched by this factor, so a request delayed in transit still lands outside its predecessor's window.
SAFETY_FACTOR = 1.05
WINDOW_S = 1.0


def budget_path(api_key: str, directory: str | os.PathLike | None = None) -> Path:
    """The key's log file. The name is a hash of the key: the key itself never reaches the filesystem."""
    root = Path(directory or env_str(DIR_VARIABLE) or Path(tempfile.gettempdir()) / "halo-whitecircle-budget")
    root.mkdir(parents=True, exist_ok=True)
    return root / f"{hashlib.sha256(api_key.encode()).hexdigest()[:16]}.json"


def book(log: list[list[float]], now: float, events: int, limit: int, span: float) -> tuple[float, list[list[float]]]:
    """The start time for ``events`` and the log with it booked. ``log`` holds ``[start, events]`` in start order; a
    booking never starts before the last one, so the log stays sorted and the requests keep the order they booked."""
    if events > limit:
        raise ValueError(f"{events} events never fit a budget of {limit} per window")
    # ``start + span > t`` throughout, never ``start > t - span``: a start set to ``entry + span`` must compare as
    # outside that entry's window exactly, or the search below would never leave it.
    kept = [entry for entry in log if entry[0] + span > now]
    # A booking starts at most one span after the later of its booking time and the previous start, so the last start
    # lies at most one span per kept booking ahead. A log further ahead is from a clock that jumped back (or a stale
    # file); it would hold every request, so it is dropped.
    if kept and kept[-1][0] > now + span * (len(kept) + 1):
        kept = []
    start = max(now, kept[-1][0]) if kept else now
    while True:
        inside = [entry for entry in kept if entry[0] + span > start]
        if sum(n for _, n in inside) + events <= limit:
            break
        # The earliest time the oldest booking in the window has left it.
        start = inside[0][0] + span
    kept.append([start, events])
    return start, kept


class SharedEventBudget:
    """At most ``limit`` events in any window of ``window_s`` × :data:`SAFETY_FACTOR` seconds, across every process
    that books in ``path``. ``clock`` is wall time, which every process on a host reads alike."""

    def __init__(
        self,
        path: Path,
        limit: int,
        *,
        window_s: float = WINDOW_S,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], Awaitable[object]] | None = None,
    ):
        self.path = path
        self.limit = limit
        self.span = window_s * SAFETY_FACTOR
        self._clock = clock
        self._sleep = sleep

    def reserve(self, events: int) -> float:
        """Book ``events`` and return the time the request may start. The lock is held for the file's read and write
        only, never across a wait."""
        with open(self.path, "a+", encoding="utf-8") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                fh.seek(0)
                try:
                    log = json.loads(fh.read() or "[]")
                except json.JSONDecodeError:
                    log = []  # a write torn by a killed process; the next booking rewrites it whole
                if not isinstance(log, list):
                    log = []
                start, log = book(log, self._clock(), events, self.limit, self.span)
                fh.seek(0)
                fh.truncate()
                fh.write(json.dumps(log))
                fh.flush()
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)
        return start

    async def acquire(self, events: int) -> None:
        """Wait until ``events`` fit the budget. The booking runs off the loop, as another process may hold the lock."""
        start = await asyncio.to_thread(self.reserve, events)
        wait = start - self._clock()
        if wait > 0:
            await (self._sleep or asyncio.sleep)(wait)
