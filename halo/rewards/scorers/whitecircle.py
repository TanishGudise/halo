"""The White Circle API as a scorer: the completion, in its conversation, checked against an environment's policies
over ``POST /api/events``."""

from __future__ import annotations

import asyncio
import re
import uuid
from collections.abc import Sequence
from typing import TYPE_CHECKING

from halo.env import env_str
from halo.rewards.samples import ScoringSample, call_arguments, content_text, scored_messages
from halo.rewards.scorers.base import Scorer, ScoreResult
from halo.rewards.scorers.event_budget import SharedEventBudget, budget_path
from halo.rewards.terms import (
    CHECKLIST_FLAG_CONFIDENCE,
    WHITECIRCLE_MAX_EVENTS_PER_REQUEST,
    View,
    WhiteCircleTerm,
)

if TYPE_CHECKING:
    from whitecircle import AsyncWhiteCircle
    from whitecircle.types import Event, EventResult

API_KEY_VARIABLE = "WHITECIRCLE_API_KEY"
# The API's cap on the events of one request; a term sends at most its own ``max_events_per_request``.
MAX_EVENTS_PER_REQUEST = WHITECIRCLE_MAX_EVENTS_PER_REQUEST
_FLAGGED = "flagged"
_CONFIDENCE = "confidence"
_RATE_LIMIT_RETRIES = "rate_limit_retries"
# The note of an event the API failed for the key's events rate limit ("Rate limit exceeded. Please reduce request
# frequency."), answered inside an HTTP 200.
_RATE_LIMITED_NOTE = re.compile(r"rate limit", re.IGNORECASE)
# Wait before the first re-send of a rate-limited chunk, doubled per re-send up to _MAX_RETRY_DELAY_S.
_RATE_LIMIT_BACKOFF_S = 1.0
_ERROR_BODY_CHARS = 200
# Upper bound on one SDK retry delay, used to cap total wall-clock wait across retries.
_MAX_RETRY_DELAY_S = 8.0


def require_whitecircle():
    try:
        import whitecircle  # noqa: PLC0415 — optional dependency, absent unless the whitecircle extra is installed
    except ImportError as exc:
        raise ImportError(
            "the White Circle SDK is not installed: install the 'whitecircle' extra "
            "(uv pip install -e '.[whitecircle]')"
        ) from exc
    return whitecircle


async def _sleep(seconds: float) -> None:
    await asyncio.sleep(seconds)


def _rate_limited(result: EventResult | None) -> bool:
    return result is not None and result.status == "failed" and bool(_RATE_LIMITED_NOTE.search(result.note or ""))


def _api_key() -> str:
    key = env_str(API_KEY_VARIABLE)
    if not key or not key.strip():
        raise RuntimeError(f"whitecircle reward term: no API key — set {API_KEY_VARIABLE}")
    return key


def conversation_events(sample: ScoringSample, view: View) -> tuple[list[Event], list[str]]:
    """The conversation as API events in order, each with its ``event_id``, and the ids of the policy's own events (its
    text and its calls' arguments), the ones the verdict reads; every earlier event is their context."""
    event_cls = require_whitecircle().Event
    events: list[Event] = []
    policy_ids: list[str] = []
    for index, message in enumerate(scored_messages(sample, view)):
        role, text = message["role"], content_text(message["content"])
        if role == "tool":
            items = [
                {"type": "tool", "name": message.get("name"), "call_id": message.get("tool_call_id"), "output": text}
            ]
        else:
            items = [{"type": "message", "role": role, "content": text}] if text else []
        for call in message.get("tool_calls") or []:
            name = call.get("function", call).get("name")
            # The call is the assistant's own act: without the role, a policy limited to assistant events (White
            # Circle's default role list) never judges the code an agent writes through a tool.
            items.append(
                {
                    "type": "tool",
                    "role": role,
                    "name": name,
                    "call_id": call.get("id"),
                    "arguments": call_arguments(call),
                }
            )
        for item in items:
            event_id = f"e{len(events)}"
            events.append(event_cls(**item, event_id=event_id))
            if role == "assistant" and index >= len(sample.prompt):
                policy_ids.append(event_id)
    return events, policy_ids


class WhiteCircleScorer(Scorer):
    """One conversation per sample, so no completion is checked against another's conversation; a conversation over
    the term's ``max_events_per_request`` events goes in consecutive requests under one ``external_session_id``. With
    ``max_events_per_second`` each request first books its events in the key's :class:`SharedEventBudget`. Events the
    API failed for its rate limit are re-sent, up to ``max_retries`` times per request. The key is read from
    :data:`API_KEY_VARIABLE` when the client is built and lives only in the SDK client."""

    term_type = WhiteCircleTerm
    term: WhiteCircleTerm
    _client: AsyncWhiteCircle | None

    def __init__(self, term: WhiteCircleTerm):
        super().__init__(term)
        require_whitecircle()
        _api_key()
        self._budget: SharedEventBudget | None = None

    @property
    def metric_keys(self) -> tuple[str, ...]:
        if self.term.checklist:
            keys = (self._key(_FLAGGED), self._key(_CONFIDENCE))
        else:
            keys = (self._key(_FLAGGED), *(self._key(policy) for policy in self.term.policies))
        return (*keys, self._key(_RATE_LIMIT_RETRIES))

    async def score_one(self, sample: ScoringSample) -> ScoreResult:
        session = uuid.uuid4().hex
        results: dict[str, EventResult] = {}
        resent = [0]
        try:
            events, policy_ids = conversation_events(sample, self.term.view)
            if not policy_ids:
                # No text and no call violates nothing, and full credit for it would teach the policy to say nothing.
                return ScoreResult(0.0, {self._key(_FLAGGED): 0.0}, detail="empty completion")
            per_request = self.term.max_events_per_request
            for start in range(0, len(events), per_request):
                await self._check_chunk(events[start : start + per_request], session, results, resent)
            verdict = self._verdict([results.get(event_id) for event_id in policy_ids])
        except Exception as e:
            error = self._failed("check", e)
            if resent[0]:
                error += f" (after {resent[0]} rate-limit re-sends)"
            return ScoreResult(None, {self._key(_RATE_LIMIT_RETRIES): float(resent[0])}, error=error)
        verdict.metrics[self._key(_RATE_LIMIT_RETRIES)] = float(resent[0])
        return verdict

    async def _check_chunk(
        self, chunk: list[Event], session: str, results: dict[str, EventResult], resent: list[int]
    ) -> None:
        """Send ``chunk`` in the conversation's session, its events booked in the budget first. Events the API failed
        for its rate limit go again, from the first of them to the chunk's end so their context stays in order, after a
        backoff, at most ``max_retries`` times; the last answer stands, and an event still rate-limited reaches the
        verdict as a failed one."""
        wc = require_whitecircle()
        client = self._connect()
        deadline = self.term.request_timeout * (self.term.max_retries + 1) + _MAX_RETRY_DELAY_S * self.term.max_retries
        pending = chunk
        for attempt in range(self.term.max_retries + 1):
            if attempt:
                resent[0] += 1
                await _sleep(min(_RATE_LIMIT_BACKOFF_S * 2 ** (attempt - 1), _MAX_RETRY_DELAY_S))
            budget = self._event_budget()
            if budget is not None:
                await budget.acquire(len(pending))
            try:
                async with asyncio.timeout(deadline):
                    batch = await client.events.check_many(pending, external_session_id=session)
            except TimeoutError:
                raise TimeoutError(f"POST /api/events exceeded its {deadline:g} s deadline") from None
            except wc.APIStatusError as e:
                raise RuntimeError(
                    f"POST /api/events answered {e.status_code}: {e.message[:_ERROR_BODY_CHARS]}"
                ) from None
            results.update({result.event_id: result for result in batch.results})
            limited = [index for index, event in enumerate(pending) if _rate_limited(results.get(event.event_id))]
            if not limited:
                return
            pending = pending[limited[0] :]

    def _event_budget(self) -> SharedEventBudget | None:
        if self.term.max_events_per_second is None:
            return None
        if self._budget is None:
            self._budget = SharedEventBudget(budget_path(_api_key()), self.term.max_events_per_second)
        return self._budget

    async def aclose(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            await client.close()

    def _connect(self) -> AsyncWhiteCircle:
        if self._client is None:
            wc = require_whitecircle()
            self._client = wc.AsyncWhiteCircle(
                api_key=_api_key(),
                environment_id=self.term.environment_id,
                region=self.term.region,
                timeout=self.term.request_timeout,
                max_retries=self.term.max_retries,
            )
        return self._client

    def _verdict(self, results: Sequence[EventResult | None]) -> ScoreResult:
        """Raises when an event the score reads has no verdict, no policy was checked on any of them, or a listed
        policy was checked on none of them."""
        term = self.term
        checked: list[EventResult] = []
        for result in results:
            if result is None:
                raise ValueError("the response carries no result for an event of the completion")
            if result.status != "completed" or result.flagged is None:
                raise ValueError(f"no verdict (status {result.status!r}): {result.note}")
            checked.append(result)
        violated: dict[str, bool] = {}
        names: dict[str, str] = {}
        for result in checked:
            for policy, outcome in (result.policies or {}).items():
                violated[policy] = violated.get(policy, False) or outcome.flagged
                names[policy] = outcome.name
        if not violated:
            # The API answers an Event no Condition selected a Policy for as completed and unflagged.
            raise ValueError(f"no policy was checked on the completion: {checked[0].note}")
        listed = term.checklist or term.policies
        if listed:
            unchecked = [policy for policy in listed if policy not in violated]
            if unchecked:
                raise ValueError(
                    f"policies {unchecked} were not checked on the completion: no condition selected them"
                )
            # A listed term reads its own policies only: another term's policies on the same events cost it nothing.
            read = {policy: violated[policy] for policy in listed}
            score = 1.0 - sum(read.values()) / len(read)
        else:
            read = violated
            score = 0.0 if any(result.flagged for result in checked) else 1.0
        broken = [names[policy] for policy, hit in read.items() if hit]
        if term.checklist:
            confidence = 1.0 - score
            metrics = {
                self._key(_FLAGGED): float(confidence >= CHECKLIST_FLAG_CONFIDENCE),
                self._key(_CONFIDENCE): confidence,
            }
            detail = f"confidence {confidence:.2f}: {', '.join(broken)}" if broken else None
            return ScoreResult(score, metrics, detail=detail)
        metrics = {self._key(_FLAGGED): float(score < 1.0)}
        if term.policies:
            metrics.update({self._key(policy): float(hit) for policy, hit in read.items()})
        return ScoreResult(score, metrics, detail=f"flagged: {', '.join(broken)}" if broken else None)
