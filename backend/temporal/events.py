"""
Event Engine: turns a stream of RiskResults into deduplicated,
cooldown-respecting BehaviorEvent records (spec §25-26).

A persisted HIGH/CRITICAL risk that continues across many consecutive
observations must become ONE event with a start/end, not N duplicate events.
After an event closes, no new event opens for the same track until the
cooldown elapses, unless the new pattern is materially different (different
dominant behavior or new object evidence).
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from backend.risk.scorer import RiskLevel, RiskResult

ESCALATED_LEVELS = {RiskLevel.HIGH, RiskLevel.CRITICAL}


@dataclass
class BehaviorEvent:
    event_id: str
    track_id: str
    start_time: float
    end_time: float
    risk_level: RiskLevel
    peak_score: float
    reasons: List[str]
    status: str = "OPEN"  # OPEN | CLOSED
    dominant_behavior_signature: Optional[str] = None
    object_signature: Optional[str] = None

    @property
    def duration_seconds(self) -> float:
        return self.end_time - self.start_time


@dataclass
class _TrackEventState:
    open_event: Optional[BehaviorEvent] = None
    last_event_end: Optional[float] = None
    last_event_signature: Optional[str] = None


class EventEngine:
    def __init__(self, cooldown_seconds: float, dedup_gap_seconds: float):
        self.cooldown_seconds = cooldown_seconds
        self.dedup_gap_seconds = dedup_gap_seconds
        self._state: Dict[str, _TrackEventState] = {}
        self.closed_events: List[BehaviorEvent] = []

    def active_events(self):
        return [state.open_event for state in self._state.values()
                if state.open_event is not None]

    def _signature(self, risk: Optional[RiskResult], dominant_behavior: Optional[str], objects: List[str]) -> str:
        return f"{dominant_behavior}|{','.join(sorted(o for o in objects if o))}"

    def ingest(
        self,
        risk: RiskResult,
        timestamp: float,
        dominant_behavior: Optional[str] = None,
        objects: Optional[List[str]] = None,
    ) -> Optional[BehaviorEvent]:
        """Feed one risk result for one track at one timestamp. Returns a
        newly OPENED event object if one was just created, else None.
        Use close_stale() to finalize events that have gone quiet."""
        objects = objects or []
        state = self._state.setdefault(risk.track_id, _TrackEventState())
        signature = self._signature(risk, dominant_behavior, objects)

        if risk.level in ESCALATED_LEVELS:
            if state.open_event is not None:
                previous = state.open_event
                previous_signature = self._signature(
                    None, previous.dominant_behavior_signature,
                    (previous.object_signature or "").split(",") if previous.object_signature else [],
                )
                if signature != previous_signature:
                    # New evidence needs its own triggering snapshot. A phone
                    # arriving during a turning event must not inherit a photo
                    # that predates the phone detection.
                    self._close(risk.track_id, state)
            if state.open_event is not None:
                # extend existing open event (dedup: same ongoing pattern)
                ev = state.open_event
                ev.end_time = timestamp
                ev.peak_score = max(ev.peak_score, risk.score)
                if risk.level == RiskLevel.CRITICAL:
                    ev.risk_level = RiskLevel.CRITICAL
                for r in risk.reasons:
                    if r not in ev.reasons:
                        ev.reasons.append(r)
                return None

            # cooldown check: block new event unless materially different or cooldown elapsed
            if state.last_event_end is not None:
                since_last = timestamp - state.last_event_end
                same_pattern = signature == state.last_event_signature
                if since_last < self.cooldown_seconds and same_pattern:
                    return None  # still cooling down on an identical pattern

            new_event = BehaviorEvent(
                event_id=str(uuid.uuid4()),
                track_id=risk.track_id,
                start_time=timestamp,
                end_time=timestamp,
                risk_level=risk.level,
                peak_score=risk.score,
                reasons=list(risk.reasons),
                status="OPEN",
                dominant_behavior_signature=dominant_behavior,
                object_signature=",".join(sorted(objects)) if objects else None,
            )
            state.open_event = new_event
            return new_event

        else:
            # risk dropped below escalation threshold — close any open event
            if state.open_event is not None:
                self._close(risk.track_id, state)
        return None

    def _close(self, track_id: str, state: _TrackEventState) -> None:
        ev = state.open_event
        assert ev is not None
        ev.status = "CLOSED"
        self.closed_events.append(ev)
        state.last_event_end = ev.end_time
        # signature must reflect the EVENT that closed, not whatever
        # observation triggered the closure (that observation is often the
        # de-escalation itself, e.g. "Looking_Forward", and using it here
        # would defeat cooldown/dedup matching against future recurrences).
        state.last_event_signature = self._signature(
            None, ev.dominant_behavior_signature, (ev.object_signature or "").split(",") if ev.object_signature else []
        )
        state.open_event = None

    def close_stale(self, track_id: str, current_timestamp: float, gap_seconds: Optional[float] = None) -> None:
        """Force-close an open event if no observation has arrived for
        longer than dedup_gap_seconds (track went silent)."""
        gap = gap_seconds if gap_seconds is not None else self.dedup_gap_seconds
        state = self._state.get(track_id)
        if state is None or state.open_event is None:
            return
        if (current_timestamp - state.open_event.end_time) > gap:
            self._close(track_id, state)

    def force_close(self, track_id: str) -> None:
        """Unconditionally closes an open event for this track, regardless
        of timestamps or gap thresholds — for end-of-session/end-of-video
        finalization only. `close_stale(..., gap_seconds=0.0)` looks like it
        should do this but doesn't: its `>` comparison means an event still
        open on the very LAST processed frame (current_timestamp equal to,
        not greater than, that event's own end_time) never actually closes,
        silently dropping any risk event still active when the video/session
        ends. Confirmed as a real bug (not a test artifact) affecting both
        orchestrators before this method existed — use this at finalize()
        time instead."""
        state = self._state.get(track_id)
        if state is None or state.open_event is None:
            return
        self._close(track_id, state)
