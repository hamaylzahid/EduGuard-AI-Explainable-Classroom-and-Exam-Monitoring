"""
Pose-derived behavior evidence — geometric/temporal signals from YOLO11-Pose
keypoints that CORROBORATE (or contradict) CBA's learned classification.
This is deliberately separate from CBA: Pose contributes person detection,
17 keypoints, posture, head orientation, arm/hand position, and movement.
CBA contributes the learned behavior label. Neither is trusted blindly —
see backend/inference/fusion.py for how they're combined.

All thresholds here are PROPOSED engineering defaults, not validated
against ground truth. They are configurable via settings.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from backend.inference.features import compute_pose_features

# COCO-17 keypoint indices (ultralytics convention)
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12


def _valid(pt: Optional[Tuple[float, float]]) -> bool:
    return pt is not None and not (pt[0] == 0.0 and pt[1] == 0.0)


@dataclass
class PoseBehaviorEvidence:
    """One frame's pose-derived evidence for one track. Every field is
    Optional and stays None when there isn't enough visible keypoint data
    to compute it — never fabricated (spec: never fabricate a label/value
    from insufficient data)."""

    # Hand/arm position
    wrist_above_shoulder: Optional[bool] = None

    # Head/posture
    head_down_score: Optional[float] = None  # higher = more head-down; PROPOSED proxy, see features.py pitch heuristic
    yaw_deg: Optional[float] = None
    pitch_deg: Optional[float] = None

    # Movement (requires a previous frame for this same track_id)
    movement_px_per_sec: Optional[float] = None
    low_movement: Optional[bool] = None

    # Data quality — always populated so callers can judge trust
    visible_keypoint_count: int = 0
    keypoints_confidence: Optional[float] = None


class PoseBehaviorTracker:
    """Maintains per-track_id keypoint/timestamp history so movement can be
    computed across frames. Stateful by design — one instance per session/
    video, reset (or a fresh instance) between sessions."""

    def __init__(
        self,
        wrist_shoulder_margin_px: float = 10.0,
        head_down_pitch_threshold_deg: float = 12.0,
        low_movement_px_per_sec_threshold: float = 15.0,
    ):
        self.wrist_shoulder_margin_px = wrist_shoulder_margin_px
        self.head_down_pitch_threshold_deg = head_down_pitch_threshold_deg
        self.low_movement_px_per_sec_threshold = low_movement_px_per_sec_threshold
        self._history: Dict[str, Tuple[List[Tuple[float, float]], float]] = {}  # track_id -> (keypoints, timestamp)

    def compute(
        self,
        track_id: str,
        keypoints_xy: Optional[List[Tuple[float, float]]],
        keypoints_confidence: Optional[List[float]],
        timestamp: float,
    ) -> PoseBehaviorEvidence:
        evidence = PoseBehaviorEvidence()

        if not keypoints_xy or len(keypoints_xy) < 13:
            # not enough keypoints for hand/shoulder geometry — record
            # nothing fabricated, but still update history if we have SOME
            # points, so movement tracking isn't broken by one bad frame.
            if keypoints_xy:
                self._history[track_id] = (keypoints_xy, timestamp)
            return evidence

        evidence.visible_keypoint_count = sum(1 for p in keypoints_xy if _valid(p))
        if keypoints_confidence:
            vals = [c for c in keypoints_confidence if c is not None]
            evidence.keypoints_confidence = sum(vals) / len(vals) if vals else None

        # --- Hand/arm position: wrist above shoulder ---
        l_wrist, r_wrist = keypoints_xy[L_WRIST], keypoints_xy[R_WRIST]
        l_shoulder, r_shoulder = keypoints_xy[L_SHOULDER], keypoints_xy[R_SHOULDER]
        raised = []
        if _valid(l_wrist) and _valid(l_shoulder):
            raised.append(l_wrist[1] < l_shoulder[1] - self.wrist_shoulder_margin_px)
        if _valid(r_wrist) and _valid(r_shoulder):
            raised.append(r_wrist[1] < r_shoulder[1] - self.wrist_shoulder_margin_px)
        if raised:
            evidence.wrist_above_shoulder = any(raised)

        # --- Head orientation / posture (reuse features.py heuristic) ---
        pose_features = compute_pose_features(keypoints_xy, keypoints_confidence)
        evidence.yaw_deg = pose_features.yaw_deg
        evidence.pitch_deg = pose_features.pitch_deg
        if pose_features.pitch_deg is not None:
            evidence.head_down_score = pose_features.pitch_deg

        # --- Movement (needs previous frame for this track) ---
        prev = self._history.get(track_id)
        if prev is not None:
            prev_keypoints, prev_ts = prev
            dt = timestamp - prev_ts
            if dt > 0 and len(prev_keypoints) == len(keypoints_xy):
                displacements = []
                for cur, old in zip(keypoints_xy, prev_keypoints):
                    if _valid(cur) and _valid(old):
                        displacements.append(math.hypot(cur[0] - old[0], cur[1] - old[1]))
                if displacements:
                    avg_displacement = sum(displacements) / len(displacements)
                    evidence.movement_px_per_sec = avg_displacement / dt
                    evidence.low_movement = evidence.movement_px_per_sec < self.low_movement_px_per_sec_threshold

        self._history[track_id] = (keypoints_xy, timestamp)
        return evidence

    def reset(self, track_id: Optional[str] = None) -> None:
        if track_id is None:
            self._history.clear()
        else:
            self._history.pop(track_id, None)
