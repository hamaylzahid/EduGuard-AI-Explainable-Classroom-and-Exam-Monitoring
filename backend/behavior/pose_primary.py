"""
PosePrimaryBehaviorEngine — the Pose-primary behavioral decision layer.

Pose is PRIMARY here (architecture-direction §28). CBA, if supplied, is
recorded as SUPPLEMENTARY evidence alongside the pose-primary decision —
it never overrides it, and disagreement is preserved, never forced into
consensus (architecture-direction §19-20).

Only FOCUSED / WRITING / LOOKING_AWAY are pose-primary decisions here,
matching the actually-validated baseline. See schema.py docstring for why
Sleeping/Raising_Hand/etc. are intentionally not implemented as
pose-primary labels yet.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

from backend.behavior.geometry import (
    compute_head_vertical_position,
    compute_head_yaw,
    compute_turn_yaw,
    compute_wrist_positions,
    compute_wrist_raised,
    compute_yaw,
    wrist_displacement,
)
from backend.behavior.schema import FrameEvidence, PoseBehaviorLabel, PosePrimaryConfig
from backend.behavior.temporal import TemporalStabilizer

Point = Tuple[float, float]


@dataclass
class _TrackState:
    sideways_history: Deque[bool] = field(default_factory=deque)
    left_wrist_history: Deque[Optional[Point]] = field(default_factory=deque)
    right_wrist_history: Deque[Optional[Point]] = field(default_factory=deque)
    left_displacement_history: Deque[Optional[float]] = field(default_factory=deque)
    right_displacement_history: Deque[Optional[float]] = field(default_factory=deque)
    upright_reference: Optional[float] = None
    upright_samples: List[float] = field(default_factory=list)  # only used if percentile mode enabled
    warmup_frame_count: int = 0


class PosePrimaryBehaviorEngine:
    """Owns all per-track state. One instance per session/video — never
    share an instance across sessions, and never let one track's history
    leak into another's (architecture-direction §12)."""

    def __init__(self, config: Optional[PosePrimaryConfig] = None):
        self.config = config or PosePrimaryConfig()
        self._tracks: Dict[str, _TrackState] = {}
        self.stabilizer = TemporalStabilizer(
            label_history_len=self.config.label_history_len,
            default_persistence_frames=self.config.min_behavior_persistence_frames,
        )

    def _track_state(self, track_id: str) -> _TrackState:
        return self._tracks.setdefault(track_id, _TrackState())

    def _update_upright_reference(self, state: _TrackState, head_height: Optional[float]) -> None:
        if head_height is None:
            return
        cfg = self.config
        if not cfg.upright_reference_use_percentile:
            # baseline behavior: running max (most upright observed)
            if state.upright_reference is None or head_height > state.upright_reference:
                state.upright_reference = head_height
            return

        # optional, off-by-default percentile mode
        state.upright_samples.append(head_height)
        state.warmup_frame_count += 1
        if state.warmup_frame_count < cfg.upright_reference_min_warmup_frames:
            # during warm-up, fall back to running max so we have SOME
            # reference rather than none
            if state.upright_reference is None or head_height > state.upright_reference:
                state.upright_reference = head_height
            return
        sorted_samples = sorted(state.upright_samples)
        idx = min(len(sorted_samples) - 1, int(len(sorted_samples) * cfg.upright_reference_percentile / 100.0))
        state.upright_reference = sorted_samples[idx]

    def process(
        self,
        track_id: str,
        keypoints_xy: Optional[List[Point]],
        keypoints_confidence: Optional[List[float]],
        frame_index: int,
        timestamp: float,
        detection_confidence: Optional[float] = None,
        cba_behavior: Optional[str] = None,
        cba_confidence: Optional[float] = None,
    ) -> FrameEvidence:
        cfg = self.config
        state = self._track_state(track_id)
        evidence = FrameEvidence(
            frame_index=frame_index, timestamp=timestamp, track_id=track_id,
            detection_confidence=detection_confidence,
            cba_behavior=cba_behavior, cba_confidence=cba_confidence,
        )

        yaw = compute_yaw(keypoints_xy, keypoints_confidence, cfg.keypoint_confidence)
        head_height = compute_head_vertical_position(keypoints_xy, keypoints_confidence, cfg.keypoint_confidence)
        left_wrist, right_wrist = compute_wrist_positions(keypoints_xy, keypoints_confidence, cfg.keypoint_confidence)

        if cfg.head_yaw_assist:
            face_yaw = compute_head_yaw(keypoints_xy, keypoints_confidence, cfg.keypoint_confidence)
            if face_yaw is None:
                face_yaw = compute_turn_yaw(keypoints_xy, keypoints_confidence)
            if face_yaw is not None and (yaw is None or abs(face_yaw) > abs(yaw)):
                yaw = face_yaw

        evidence.raw_yaw_deg = yaw
        evidence.head_height = head_height
        evidence.left_wrist_norm = left_wrist
        evidence.right_wrist_norm = right_wrist

        if yaw is None:
            state.sideways_history.clear()
        if yaw is None and head_height is None:
            state.left_wrist_history.clear()
            state.right_wrist_history.clear()
            state.left_displacement_history.clear()
            state.right_displacement_history.clear()
            evidence.candidate_label = PoseBehaviorLabel.INSUFFICIENT_EVIDENCE
            evidence.insufficient_evidence_reason = "required keypoints (nose/shoulders) not usable this frame"
            stable, persistence = self.stabilizer.update(track_id, evidence.candidate_label)
            evidence.stable_label = stable
            evidence.persistence_count = persistence
            return evidence

        # --- Looking Away (yaw-based, short-window smoothed) ---
        if yaw is not None:
            sideways = abs(yaw) >= cfg.yaw_threshold_deg
            state.sideways_history.append(sideways)
            if len(state.sideways_history) > cfg.yaw_persistence_frames:
                state.sideways_history.popleft()
        looking_away_evidence = (
            len(state.sideways_history) >= cfg.yaw_persistence_frames
            and all(state.sideways_history)
        ) if yaw is not None else None
        evidence.sideways_confirmed = looking_away_evidence
        evidence.looking_away_evidence = looking_away_evidence

        # --- Head-down (relative to per-track upright reference) ---
        self._update_upright_reference(state, head_height)
        evidence.upright_reference = state.upright_reference
        head_down = None
        head_down_amount = None
        if head_height is not None and state.upright_reference is not None:
            head_down_amount = state.upright_reference - head_height
            head_down = head_down_amount >= cfg.head_down_delta
        evidence.head_down_amount = head_down_amount
        evidence.head_down = head_down

        # --- Wrist activity (independent per-hand, per architecture-direction §10) ---
        state.left_wrist_history.append(left_wrist)
        state.right_wrist_history.append(right_wrist)
        for hist in (state.left_wrist_history, state.right_wrist_history):
            if len(hist) > cfg.wrist_history_len:
                hist.popleft()

        prev_left = state.left_wrist_history[-2] if len(state.left_wrist_history) >= 2 else None
        prev_right = state.right_wrist_history[-2] if len(state.right_wrist_history) >= 2 else None
        left_disp = wrist_displacement(prev_left, left_wrist)
        right_disp = wrist_displacement(prev_right, right_wrist)
        state.left_displacement_history.append(left_disp)
        state.right_displacement_history.append(right_disp)
        for hist in (state.left_displacement_history, state.right_displacement_history):
            if len(hist) > cfg.wrist_history_len:
                hist.popleft()

        # Old visible-wrist motion is not evidence about an occluded wrist.
        if left_wrist is None:
            state.left_displacement_history.clear()
        if right_wrist is None:
            state.right_displacement_history.clear()

        def _activity_ratio(history: Deque[Optional[float]]) -> Optional[float]:
            known = [d for d in history if d is not None]
            if not known:
                return None
            active = sum(1 for d in known if d >= cfg.wrist_movement_threshold)
            return active / len(known)

        def _mean_movement(history: Deque[Optional[float]]) -> Optional[float]:
            known = [d for d in history if d is not None]
            return (sum(known) / len(known)) if known else None

        left_active_ratio = _activity_ratio(state.left_displacement_history)
        right_active_ratio = _activity_ratio(state.right_displacement_history)
        evidence.left_wrist_movement = _mean_movement(state.left_displacement_history)
        evidence.right_wrist_movement = _mean_movement(state.right_displacement_history)
        evidence.left_wrist_active_ratio = left_active_ratio
        evidence.right_wrist_active_ratio = right_active_ratio

        left_raised, right_raised = compute_wrist_raised(keypoints_xy, keypoints_confidence, cfg.keypoint_confidence)

        writing_evidence = None
        if head_down is not None:
            if head_down:
                candidates = []
                # A wrist elevated in the air is raising hand / gesturing, not writing on a desk
                if left_active_ratio is not None and evidence.left_wrist_movement is not None and left_raised is not True:
                    candidates.append(left_active_ratio >= cfg.wrist_active_ratio_threshold and evidence.left_wrist_movement >= cfg.wrist_movement_threshold)
                if right_active_ratio is not None and evidence.right_wrist_movement is not None and right_raised is not True:
                    candidates.append(right_active_ratio >= cfg.wrist_active_ratio_threshold and evidence.right_wrist_movement >= cfg.wrist_movement_threshold)
                if candidates:
                    writing_evidence = (any(candidates) if cfg.wrist_activity_combination == "max" else all(candidates))
                else:
                    writing_evidence = False  # head down but no desk wrist evidence at all -> can't confirm writing
            else:
                writing_evidence = False  # writing requires head_down per architecture-direction §3E — never true without it
        evidence.writing_evidence = writing_evidence

        # --- Candidate label (per-frame, before temporal stabilization) ---
        if writing_evidence:
            candidate = PoseBehaviorLabel.WRITING
        elif looking_away_evidence:
            candidate = PoseBehaviorLabel.LOOKING_AWAY
        elif yaw is not None or head_height is not None:
            candidate = PoseBehaviorLabel.FOCUSED
        else:
            candidate = PoseBehaviorLabel.INSUFFICIENT_EVIDENCE
        evidence.candidate_label = candidate

        stable, persistence = self.stabilizer.update(track_id, candidate)
        evidence.stable_label = stable
        evidence.persistence_count = persistence

        # --- Supplementary CBA agreement (never overrides stable_label) ---
        if cba_behavior is not None:
            evidence.agreement = _semantic_agrees(stable, cba_behavior)

        return evidence

    def reset(self, track_id: Optional[str] = None) -> None:
        if track_id is None:
            self._tracks.clear()
        else:
            self._tracks.pop(track_id, None)
        self.stabilizer.reset(track_id)


def _semantic_agrees(pose_label: PoseBehaviorLabel, cba_label: str) -> bool:
    """Loose semantic mapping for diagnostic 'agreement' reporting only —
    this NEVER changes stable_label. PROPOSED mapping, not a formal
    equivalence between the two label sets."""
    mapping = {
        PoseBehaviorLabel.FOCUSED: {"Looking_Forward", "Reading", "Standing", "Raising_Hand"},
        PoseBehaviorLabel.WRITING: {"Writing"},
        PoseBehaviorLabel.LOOKING_AWAY: {"Turning_Around", "Sleeping"},
    }
    return cba_label in mapping.get(pose_label, set())
