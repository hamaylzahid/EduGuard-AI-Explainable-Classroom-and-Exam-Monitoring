"""
Temporal analyzer: converts a raw observation window into a scored pattern.

Implements the mandatory rules from spec:
- §16 single-brief-behavior rule: an isolated brief deviation must NOT
  automatically escalate.
- §17 persistent-pattern rule: repeated + persistent + corroborated
  deviation MAY raise risk, but never produces a guilt label here — this
  module only produces a BehaviorPattern with a persistence score; the
  Risk Engine (backend/risk/) is what turns that into LOW/MEDIUM/HIGH.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from backend.inference.schemas import BehaviorLabel, Observation
from backend.temporal.buffer import ObservationWindow

# Behaviors treated as "attention deviation" signals for exam-mode reasoning.
# PROPOSED classification — not an IUB policy statement, purely a project
# grouping of the 7 CBA classes for temporal scoring purposes.
DEVIATION_BEHAVIORS = {BehaviorLabel.TURNING_AROUND, BehaviorLabel.SLEEPING}
NEUTRAL_BEHAVIORS = {
    BehaviorLabel.LOOKING_FORWARD,
    BehaviorLabel.WRITING,
    BehaviorLabel.READING,
    BehaviorLabel.RAISING_HAND,
    BehaviorLabel.STANDING,
}


@dataclass
class BehaviorPattern:
    track_id: str
    dominant_behavior: Optional[BehaviorLabel]
    occurrences: int
    total_persistence_seconds: float
    longest_run_seconds: float
    has_object_evidence: bool
    object_classes_seen: List[str]
    window_start: Optional[float]
    window_end: Optional[float]
    is_isolated_brief: bool  # True => single-brief-behavior rule applies, must not escalate alone


def _runs_of(observations: List[Observation], behaviors: set[BehaviorLabel]) -> List[float]:
    """Return the duration (seconds) of each contiguous run where behavior is in `behaviors`."""
    runs: List[float] = []
    run_start: Optional[float] = None
    prev_ts: Optional[float] = None
    for obs in observations:
        in_run = obs.behavior in behaviors
        if in_run and run_start is None:
            run_start = obs.timestamp
        if not in_run and run_start is not None:
            runs.append((prev_ts or run_start) - run_start)
            run_start = None
        prev_ts = obs.timestamp
    if run_start is not None and prev_ts is not None:
        runs.append(prev_ts - run_start)
    return runs


def analyze_window(
    window: ObservationWindow,
    min_persistence_seconds: float,
    min_occurrences: int,
) -> BehaviorPattern:
    obs_list = window.as_list()
    if not obs_list:
        return BehaviorPattern(
            track_id=window.track_id,
            dominant_behavior=None,
            occurrences=0,
            total_persistence_seconds=0.0,
            longest_run_seconds=0.0,
            has_object_evidence=False,
            object_classes_seen=[],
            window_start=None,
            window_end=None,
            is_isolated_brief=True,
        )

    deviation_runs = _runs_of(obs_list, DEVIATION_BEHAVIORS)
    total_persistence = sum(deviation_runs)
    longest_run = max(deviation_runs) if deviation_runs else 0.0
    occurrences = len(deviation_runs)

    object_classes = sorted({
        det.object_class for obs in obs_list for det in obs.detected_objects
    })

    # dominant behavior = most frequent label in window
    counts: dict[BehaviorLabel, int] = {}
    for obs in obs_list:
        counts[obs.behavior] = counts.get(obs.behavior, 0) + 1
    dominant = max(counts, key=counts.get) if counts else None

    # Single-brief-behavior rule (spec §16): a pattern only clears "isolated
    # brief" status if it has EITHER a single run long enough to be
    # sustained on its own, OR enough repeated occurrences to be a pattern.
    is_isolated_brief = not (longest_run >= min_persistence_seconds or occurrences >= min_occurrences)

    return BehaviorPattern(
        track_id=window.track_id,
        dominant_behavior=dominant,
        occurrences=occurrences,
        total_persistence_seconds=total_persistence,
        longest_run_seconds=longest_run,
        has_object_evidence=len(object_classes) > 0,
        object_classes_seen=object_classes,
        window_start=obs_list[0].timestamp,
        window_end=obs_list[-1].timestamp,
        is_isolated_brief=is_isolated_brief,
    )
