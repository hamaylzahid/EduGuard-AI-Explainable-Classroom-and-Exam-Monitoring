"""
Temporal stabilization: candidate behavior -> stable behavior.

Never flips the reported label on a single frame. Supports asymmetric
hysteresis (a label can require more persistence to ENTER than to remain),
per architecture-direction §15. Each track gets its own independent
stabilizer state — never shared across track_ids (architecture-direction
§12).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Optional

from backend.behavior.schema import PoseBehaviorLabel


@dataclass
class _StabilizerState:
    label_history: Deque[PoseBehaviorLabel] = field(default_factory=deque)
    stable_label: PoseBehaviorLabel = PoseBehaviorLabel.INSUFFICIENT_EVIDENCE
    pending_label: Optional[PoseBehaviorLabel] = None
    pending_count: int = 0


class TemporalStabilizer:
    def __init__(
        self,
        label_history_len: int = 7,
        default_persistence_frames: int = 3,
        enter_persistence_overrides: Optional[Dict[PoseBehaviorLabel, int]] = None,
        release_persistence_overrides: Optional[Dict[PoseBehaviorLabel, int]] = None,
    ):
        self.label_history_len = label_history_len
        self.default_persistence_frames = default_persistence_frames
        self.enter_persistence_overrides = enter_persistence_overrides or {}
        self.release_persistence_overrides = release_persistence_overrides or {}
        self._states: Dict[str, _StabilizerState] = {}

    def _enter_threshold(self, label: PoseBehaviorLabel) -> int:
        return self.enter_persistence_overrides.get(label, self.default_persistence_frames)

    def _release_threshold(self, current_stable: PoseBehaviorLabel) -> int:
        return self.release_persistence_overrides.get(current_stable, self.default_persistence_frames)

    def update(self, track_id: str, candidate_label: PoseBehaviorLabel) -> tuple[PoseBehaviorLabel, int]:
        """Feed one frame's candidate label for a track. Returns
        (stable_label, persistence_count_toward_current_pending_change)."""
        state = self._states.setdefault(track_id, _StabilizerState())

        state.label_history.append(candidate_label)
        if len(state.label_history) > self.label_history_len:
            state.label_history.popleft()

        if candidate_label == state.stable_label:
            # already stable at this label — reset any pending change attempt
            state.pending_label = None
            state.pending_count = 0
            return state.stable_label, 0

        if candidate_label == state.pending_label:
            state.pending_count += 1
        else:
            state.pending_label = candidate_label
            state.pending_count = 1

        # entering a NEW label uses the target label's enter threshold;
        # leaving the CURRENT stable label uses that label's release threshold
        # — the change only takes effect once both are effectively satisfied,
        # modeled here as: need pending_count >= max(enter, release) so a
        # label that is both "hard to enter" and "the current label is hard
        # to release" gets the stricter of the two.
        enter_needed = self._enter_threshold(candidate_label)
        release_needed = self._release_threshold(state.stable_label)
        needed = max(enter_needed, release_needed)

        if state.pending_count >= needed:
            state.stable_label = candidate_label
            state.pending_label = None
            state.pending_count = 0

        return state.stable_label, state.pending_count

    def reset(self, track_id: Optional[str] = None) -> None:
        if track_id is None:
            self._states.clear()
        else:
            self._states.pop(track_id, None)
