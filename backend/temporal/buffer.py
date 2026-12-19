"""
TemporalBuffer: rolling per-track observation window.

CRITICAL RULE (spec §15): time here is VIDEO TIME (frame_index / fps for
offline video, or stream-monotonic time for live), never wall-clock time.
The buffer never reads the system clock. Callers are responsible for
supplying the correct timestamp basis.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional

from backend.inference.schemas import Observation


@dataclass
class ObservationWindow:
    """A contiguous run of observations sharing the same track_id."""

    track_id: str
    observations: Deque[Observation] = field(default_factory=deque)

    def add(self, obs: Observation) -> None:
        self.observations.append(obs)

    def prune_older_than(self, cutoff_timestamp: float) -> None:
        while self.observations and self.observations[0].timestamp < cutoff_timestamp:
            self.observations.popleft()

    def latest_timestamp(self) -> Optional[float]:
        return self.observations[-1].timestamp if self.observations else None

    def as_list(self) -> List[Observation]:
        return list(self.observations)


class TemporalBuffer:
    """
    Maintains one ObservationWindow per track_id.

    Handles: new tracks, continuing tracks, lost tracks (window simply stops
    receiving observations and ages out via prune), reappearing tracks
    (treated as a NEW track_id by the tracker layer — this buffer does not
    attempt identity re-linking), buffer size limits, and cleanup.
    """

    def __init__(self, window_seconds: float):
        self.window_seconds = window_seconds
        self._windows: dict[str, ObservationWindow] = {}

    def ingest(self, obs: Observation) -> None:
        if obs.track_id is None:
            return  # no track assigned yet — nothing to buffer
        window = self._windows.setdefault(obs.track_id, ObservationWindow(track_id=obs.track_id))
        window.add(obs)
        cutoff = obs.timestamp - self.window_seconds
        window.prune_older_than(cutoff)

    def get_window(self, track_id: str) -> Optional[ObservationWindow]:
        return self._windows.get(track_id)

    def active_track_ids(self) -> List[str]:
        return [tid for tid, w in self._windows.items() if len(w.observations) > 0]

    def cleanup_stale(self, current_timestamp: float, stale_after_seconds: float) -> List[str]:
        """Remove tracks whose most recent observation is older than stale_after_seconds.
        Returns the list of removed track_ids (useful for closing out attendance/state)."""
        removed = []
        for tid in list(self._windows.keys()):
            latest = self._windows[tid].latest_timestamp()
            if latest is None or (current_timestamp - latest) > stale_after_seconds:
                del self._windows[tid]
                removed.append(tid)
        return removed
